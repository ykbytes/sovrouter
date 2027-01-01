#![forbid(unsafe_code)]

use crate::encoder::EncoderError;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DomainParityRow {
    pub prompt: String,
    pub expected_probs: Vec<f64>,
    pub expected_domain: String,
}

/// Rust-executable 6-domain task classifier (`synapsegate.domain_6class_onnx.v5`).
/// Permanently replaces the broken `non_ascii_bytes > 8 => science_math` heuristic.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Domain6Classifier {
    pub schema: String,
    pub encoder_repo: String,
    pub encoder_onnx: String,
    #[serde(default)]
    pub encoder_prefix: String,
    #[serde(default = "default_max_len")]
    pub encoder_max_len: usize,
    pub domains: Vec<String>,
    pub struct_mean: Vec<f64>,
    pub struct_scale: Vec<f64>,
    pub weights: Vec<Vec<f64>>,
    pub bias: Vec<f64>,
    #[serde(default)]
    pub parity_fixture: Vec<DomainParityRow>,
}

fn default_max_len() -> usize {
    512
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DomainPrediction {
    pub domain: String,
    pub confidence: f64,
    pub probs: Vec<f64>,
}

impl Domain6Classifier {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, EncoderError> {
        let raw = std::fs::read_to_string(path.as_ref())?;
        let art: Self =
            serde_json::from_str(&raw).map_err(|e| EncoderError::Artifact(e.to_string()))?;
        let k = art.domains.len();
        let row_w = art.weights.first().map(|r| r.len()).unwrap_or(0);
        if k == 0
            || row_w <= 8
            || art.weights.len() != k
            || art.bias.len() != k
            || art.struct_mean.len() != 8
            || art.struct_scale.len() != 8
            || art.weights.iter().any(|r| r.len() != row_w)
        {
            return Err(EncoderError::Artifact(
                "Domain6Classifier domains/weights/bias dimension mismatch".into(),
            ));
        }
        Ok(art)
    }

    pub fn expected_emb_dim(&self) -> usize {
        self.weights.first().map(|r| r.len().saturating_sub(8)).unwrap_or(0)
    }

    pub fn predict(&self, emb: &[f32], struct8: &[f32; 8]) -> DomainPrediction {
        let mut x = Vec::with_capacity(emb.len() + 8);
        for &v in emb {
            x.push(v as f64);
        }
        for (i, &sv) in struct8.iter().enumerate() {
            let mu = self.struct_mean.get(i).copied().unwrap_or(0.0);
            let sc = self.struct_scale.get(i).copied().unwrap_or(1.0).max(1e-12);
            x.push((sv as f64 - mu) / sc);
        }

        let k = self.domains.len();
        let mut logits = vec![0.0f64; k];
        let mut max_l = f64::NEG_INFINITY;
        for c in 0..k {
            let mut z = self.bias[c];
            for (wv, xv) in self.weights[c].iter().zip(x.iter()) {
                z += wv * xv;
            }
            logits[c] = z;
            if z > max_l {
                max_l = z;
            }
        }
        let mut probs = vec![0.0f64; k];
        let mut sum_exp = 0.0f64;
        for c in 0..k {
            let e = (logits[c] - max_l).exp();
            probs[c] = e;
            sum_exp += e;
        }
        let mut best_c = 0usize;
        let mut best_p = -1.0f64;
        for (c, p) in probs.iter_mut().enumerate() {
            *p /= sum_exp.max(1e-12);
            if *p > best_p {
                best_p = *p;
                best_c = c;
            }
        }

        DomainPrediction {
            domain: self.domains[best_c].clone(),
            confidence: best_p,
            probs,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_probs_sum_to_one_and_handles_large_logits() {
        let clf = Domain6Classifier {
            schema: "synapsegate.domain_6class_onnx.v8".into(),
            encoder_repo: "test".into(),
            encoder_onnx: "model.onnx".into(),
            encoder_prefix: String::new(),
            encoder_max_len: 512,
            domains: vec!["coding".into(), "cli_itops".into()],
            struct_mean: vec![0.0; 8],
            struct_scale: vec![1.0; 8],
            weights: vec![vec![0.0; 10], vec![0.0; 10]],
            bias: vec![1000.0, 999.0],
            parity_fixture: vec![],
        };
        let pred = clf.predict(&[0.0, 0.0], &[0.0; 8]);
        assert_eq!(pred.domain, "coding");
        let sum: f64 = pred.probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9);
        assert!(pred.confidence.is_finite());
    }

    #[test]
    fn load_rejects_domain_dimension_mismatch() {
        let tmp = std::env::temp_dir().join(format!("ks_bad_domain_{}.json", std::process::id()));
        std::fs::write(
            &tmp,
            r#"{"schema":"x","encoder_repo":"t","encoder_onnx":"m","domains":["a","b"],"struct_mean":[0,0,0,0,0,0,0,0],"struct_scale":[1,1,1,1,1,1,1,1],"weights":[[0,0,0,0,0,0,0,0,0]],"bias":[0,0]}"#,
        )
        .unwrap();
        let err = Domain6Classifier::load(&tmp);
        let _ = std::fs::remove_file(&tmp);
        assert!(err.is_err());
    }
}
