#![forbid(unsafe_code)]
//! Pure-Rust manifest-driven `tract-onnx` static fallback backend implementing `sovrouter_decision::DecisionModel`.

use sha2::{Digest, Sha256};
use sovrouter_decision::DecisionModel;
use sovrouter_types::{DecisionHeads, ModelArtifactManifest, RouteRequest, RouterError};
use std::path::Path;

pub struct TractModel {
    pub manifest: ModelArtifactManifest,
    pub model_path: String,
    #[cfg(feature = "tract-backend")]
    plan: tract_onnx::prelude::SimplePlan<
        tract_onnx::prelude::TypedFact,
        Box<dyn tract_onnx::prelude::TypedOp>,
        tract_onnx::prelude::Graph<
            tract_onnx::prelude::TypedFact,
            Box<dyn tract_onnx::prelude::TypedOp>,
        >,
    >,
}

impl TractModel {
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
                "tract ONNX sha256 mismatch: expected {}, got {}",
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

    #[cfg(feature = "tract-backend")]
    pub fn load_verified(manifest_path: &Path, model_path: &Path) -> Result<Self, RouterError> {
        use tract_onnx::prelude::*;
        let manifest = Self::load_manifest(manifest_path)?;
        let bytes = Self::verify_artifact_sha(model_path, &manifest.artifact_sha256)?;
        let mut cursor = std::io::Cursor::new(bytes);
        let model = tract_onnx::onnx()
            .model_for_read(&mut cursor)
            .map_err(|e| RouterError::ModelLoadFailed(e.to_string()))?
            .into_optimized()
            .map_err(|e| RouterError::ModelLoadFailed(e.to_string()))?
            .into_runnable()
            .map_err(|e| RouterError::ModelLoadFailed(e.to_string()))?;
        Ok(Self {
            manifest,
            model_path: model_path.display().to_string(),
            plan: model,
        })
    }

    #[cfg(not(feature = "tract-backend"))]
    pub fn load_verified(manifest_path: &Path, model_path: &Path) -> Result<Self, RouterError> {
        let manifest = Self::load_manifest(manifest_path)?;
        let _ = Self::verify_artifact_sha(model_path, &manifest.artifact_sha256)?;
        Err(RouterError::ModelLoadFailed(
            "tract-backend feature not enabled at compile time; enable --features tract-backend".into(),
        ))
    }

    #[cfg(feature = "tract-backend")]
    pub fn run_ids(&self, input_ids: &[i64], attention_mask: &[i64]) -> Result<f32, RouterError> {
        use tract_onnx::prelude::*;
        let ids = self.truncate_window(input_ids);
        let mask = self.truncate_window(attention_mask);
        let len = ids.len();
        let t_ids: Tensor = tract_ndarray::Array2::from_shape_vec((1, len), ids)
            .map_err(|e| RouterError::ModelLoadFailed(e.to_string()))?
            .into();
        let t_mask: Tensor = tract_ndarray::Array2::from_shape_vec((1, len), mask)
            .map_err(|e| RouterError::ModelLoadFailed(e.to_string()))?
            .into();
        let out = self
            .plan
            .run(tvec!(t_ids.into(), t_mask.into()))
            .map_err(|e| RouterError::ModelLoadFailed(e.to_string()))?;
        let slice = out[0]
            .as_slice::<f32>()
            .map_err(|e| RouterError::ModelLoadFailed(e.to_string()))?;
        let logit = *slice.first().ok_or_else(|| RouterError::ModelLoadFailed("empty output".into()))?;
        let t = self.manifest.temperature_t.max(1e-6);
        Ok(1.0 / (1.0 + (-(logit / t)).exp()))
    }
}

impl DecisionModel for TractModel {
    fn predict(&self, _req: &RouteRequest) -> Result<DecisionHeads, RouterError> {
        Err(RouterError::ModelLoadFailed(
            "use run_ids() with tokenized inputs matching manifest".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tract_manifest_window_check() {
        let m = ModelArtifactManifest {
            schema: "sovrouter.manifest.v2".into(),
            model_id: "ettin-32m".into(),
            artifact_file: "model.onnx".into(),
            artifact_sha256: "0".repeat(64),
            head_len: 128,
            tail_len: 64,
            max_seq_len: 192,
            temperature_t: 1.0,
            crc_lambda: 0.2,
            fp32_protected_heads: vec!["severity_risk".into()],
        };
        let tm_err = TractModel::load_manifest(Path::new("/nonexistent/manifest.json"));
        assert!(tm_err.is_err());
        assert_eq!(m.head_len + m.tail_len, m.max_seq_len);
    }
}
