#![forbid(unsafe_code)]
//! Manifest-driven ONNX Runtime backend implementing canonical `sovrouter_decision::DecisionModel`.
//! Eliminates hardcoded window constants: reads `head_len`/`tail_len`/`temperature_t`/`crc_lambda`
//! from the signed `ModelArtifactManifest` JSON verified by SHA-256.

use sha2::{Digest, Sha256};
use sovrouter_decision::DecisionModel;
use sovrouter_types::{DecisionHeads, ModelArtifactManifest, RouteRequest, RouterError};
use std::path::Path;

pub const DEFAULT_TIMEOUT_MS: u64 = 50;

pub struct OrtSession {
    pub manifest: ModelArtifactManifest,
    pub model_path: String,
    pub intra_threads: usize,
    pub timeout_ms: u64,
    #[cfg(feature = "ort-backend")]
    session: std::sync::Mutex<ort::session::Session>,
}

impl OrtSession {
    pub fn load_manifest(manifest_path: &Path) -> Result<ModelArtifactManifest, RouterError> {
        let raw = std::fs::read_to_string(manifest_path)
            .map_err(|e| RouterError::ModelLoadFailed(format!("read manifest {}: {e}", manifest_path.display())))?;
        let m: ModelArtifactManifest = serde_json::from_str(&raw)
            .map_err(|e| RouterError::ModelLoadFailed(format!("parse manifest {}: {e}", manifest_path.display())))?;
        if m.head_len == 0 || m.max_seq_len == 0 || m.head_len + m.tail_len > m.max_seq_len {
            return Err(RouterError::ModelLoadFailed(
                "invalid window bounds in model manifest".into(),
            ));
        }
        Ok(m)
    }

    pub fn verify_artifact_sha(model_path: &Path, expected_hex: &str) -> Result<Vec<u8>, RouterError> {
        let data = std::fs::read(model_path)
            .map_err(|e| RouterError::ModelLoadFailed(format!("read model {}: {e}", model_path.display())))?;
        let actual = hex::encode(Sha256::digest(&data));
        if actual != expected_hex.trim().to_ascii_lowercase() {
            return Err(RouterError::ModelLoadFailed(format!(
                "ONNX sha256 mismatch: expected {}, got {}",
                expected_hex.trim(),
                actual
            )));
        }
        Ok(data)
    }

    pub fn truncate_window(&self, input: &[i64]) -> Vec<i64> {
        let head = self.manifest.head_len;
        let tail = self.manifest.tail_len;
        if input.len() <= head + tail {
            return input.to_vec();
        }
        let mut out = Vec::with_capacity(head + tail);
        out.extend_from_slice(&input[..head]);
        out.extend_from_slice(&input[input.len() - tail..]);
        out
    }

    #[cfg(feature = "ort-backend")]
    pub fn load_verified(
        manifest_path: &Path,
        model_path: &Path,
        intra_threads: usize,
    ) -> Result<Self, RouterError> {
        let manifest = Self::load_manifest(manifest_path)?;
        let bytes = Self::verify_artifact_sha(model_path, &manifest.artifact_sha256)?;
        let session = ort::session::Session::builder()
            .map_err(|e| RouterError::ModelLoadFailed(e.to_string()))?
            .with_intra_threads(intra_threads.max(1))
            .map_err(|e| RouterError::ModelLoadFailed(e.to_string()))?
            .commit_from_memory(&bytes)
            .map_err(|e| RouterError::ModelLoadFailed(e.to_string()))?;
        Ok(Self {
            manifest,
            model_path: model_path.display().to_string(),
            intra_threads: intra_threads.max(1),
            timeout_ms: DEFAULT_TIMEOUT_MS,
            session: std::sync::Mutex::new(session),
        })
    }

    #[cfg(not(feature = "ort-backend"))]
    pub fn load_verified(
        manifest_path: &Path,
        model_path: &Path,
        _intra_threads: usize,
    ) -> Result<Self, RouterError> {
        let manifest = Self::load_manifest(manifest_path)?;
        let _ = Self::verify_artifact_sha(model_path, &manifest.artifact_sha256)?;
        Err(RouterError::ModelLoadFailed(
            "ort-backend feature not enabled at compile time; enable --features ort-backend".into(),
        ))
    }

    #[cfg(feature = "ort-backend")]
    pub fn run_ids(&self, input_ids: &[i64], attention_mask: &[i64]) -> Result<f32, RouterError> {
        let ids = self.truncate_window(input_ids);
        let mask = self.truncate_window(attention_mask);
        let seq_len = ids.len();
        let ids_tensor = ort::value::Tensor::from_array(([1usize, seq_len], ids))
            .map_err(|e| RouterError::ModelLoadFailed(e.to_string()))?;
        let mask_tensor = ort::value::Tensor::from_array(([1usize, seq_len], mask))
            .map_err(|e| RouterError::ModelLoadFailed(e.to_string()))?;
        let mut sess = self
            .session
            .lock()
            .map_err(|_| RouterError::ModelLoadFailed("session lock poisoned".into()))?;
        let outputs = sess
            .run(ort::inputs![ids_tensor, mask_tensor])
            .map_err(|e| RouterError::ModelLoadFailed(e.to_string()))?;
        let (_shape, logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| RouterError::ModelLoadFailed(e.to_string()))?;
        let raw_logit = *logits.first().ok_or_else(|| RouterError::ModelLoadFailed("empty output".into()))?;
        let t = self.manifest.temperature_t.max(1e-6);
        Ok(1.0 / (1.0 + (-(raw_logit / t)).exp()))
    }
}

impl DecisionModel for OrtSession {
    fn predict(&self, _req: &RouteRequest) -> Result<DecisionHeads, RouterError> {
        Err(RouterError::ModelLoadFailed(
            "use run_ids() with tokenized inputs matching manifest".into(),
        ))
    }

    fn predict_p_hard(&self, _text: &str) -> Result<f32, RouterError> {
        Err(RouterError::ModelLoadFailed(
            "use run_ids() with tokenized inputs matching manifest".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_driven_window_matches_128_plus_64() {
        let dir = std::env::temp_dir();
        let mp = dir.join("sovrouter_ort_test_manifest.json");
        let ap = dir.join("sovrouter_ort_test_model.bin");
        let bytes = b"dummy-onnx-payload";
        std::fs::write(&ap, bytes).unwrap();
        let sha = hex::encode(Sha256::digest(bytes));
        let manifest = ModelArtifactManifest {
            schema: "sovrouter.manifest.v2".into(),
            model_id: "ettin-32m".into(),
            artifact_file: "model.onnx".into(),
            artifact_sha256: sha,
            head_len: 128,
            tail_len: 64,
            max_seq_len: 192,
            temperature_t: 1.45,
            crc_lambda: 0.23,
            fp32_protected_heads: vec!["severity_risk".into()],
        };
        std::fs::write(&mp, serde_json::to_string(&manifest).unwrap()).unwrap();
        let loaded = OrtSession::load_manifest(&mp).unwrap();
        assert_eq!(loaded.head_len, 128);
        assert_eq!(loaded.tail_len, 64);
        assert!(OrtSession::verify_artifact_sha(&ap, &loaded.artifact_sha256).is_ok());
        assert!(OrtSession::verify_artifact_sha(&ap, &"0".repeat(64)).is_err());
        let _ = std::fs::remove_file(mp);
        let _ = std::fs::remove_file(ap);
    }
}
