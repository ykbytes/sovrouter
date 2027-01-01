#![forbid(unsafe_code)]
//! SynapseGate v7 — Universal IRT (Item Response Theory) Cold-Start Capability Router.
//!
//! Trained jointly across all 4 clean routing pools on frozen Granite-107M FP32 embeddings,
//! this lightweight zero-extra-ONNX-pass head predicts:
//!   - `difficulty` `b(q)` (universal query difficulty in logit space)
//!   - `discrimination` `a(q) > 0` (how sharply stronger models separate from weaker ones on `q`)
//!   - `pred_out_tokens` (expected completion length with Duan smearing)
//!   - `needs_reasoning` (probability that hard multi-step reasoning meaningfully improves accuracy)
//!
//! For ANY brand-new unseen model `m` with domain-weighted prior quality `q_prior(q, m)`,
//! zero-shot prompt-adaptive correctness probability is:
//!   `P(correct | q, m) = sigmoid(a(q) * (logit(q_prior) - b(q)))`

use crate::encoder::EncoderError;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IrtParityRow {
    pub prompt: String,
    pub expected_difficulty: f64,
    pub expected_discrimination: f64,
    pub expected_out_tokens: f64,
    pub expected_needs_reasoning: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IrtColdStartRouter {
    pub schema: String,
    pub encoder_repo: String,
    pub encoder_onnx: String,
    #[serde(default)]
    pub encoder_sha256: Option<String>,
    #[serde(default)]
    pub tokenizer_sha256: Option<String>,
    #[serde(default)]
    pub encoder_prefix: String,
    #[serde(default = "default_max_len")]
    pub encoder_max_len: usize,
    pub emb_dim: usize,
    pub struct_dim: usize,
    pub struct_mean: Vec<f64>,
    pub struct_scale: Vec<f64>,
    pub w_diff: Vec<f64>,
    pub b_diff: f64,
    pub w_disc: Vec<f64>,
    pub b_disc: f64,
    pub w_log_tok: Vec<f64>,
    pub b_log_tok: f64,
    #[serde(default = "default_one")]
    pub token_smear: f64,
    pub w_reason: Vec<f64>,
    pub b_reason: f64,
    #[serde(default)]
    pub parity_fixture: Vec<IrtParityRow>,
}

fn default_max_len() -> usize {
    512
}
fn default_one() -> f64 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IrtPrediction {
    pub difficulty: f64,
    pub discrimination: f64,
    pub pred_out_tokens: f64,
    pub needs_reasoning: f64,
}

fn dot(w: &[f64], x: &[f64], bias: f64) -> f64 {
    let mut acc = bias;
    for (&wv, &xv) in w.iter().zip(x.iter()) {
        acc += wv * xv;
    }
    acc
}

fn sigmoid(z: f64) -> f64 {
    let c = z.clamp(-40.0, 40.0);
    1.0 / (1.0 + (-c).exp())
}

fn logit(p: f64) -> f64 {
    let q = p.clamp(0.03, 0.97);
    (q / (1.0 - q)).ln()
}

impl IrtColdStartRouter {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, EncoderError> {
        let raw = std::fs::read_to_string(path.as_ref())?;
        let art: Self =
            serde_json::from_str(&raw).map_err(|e| EncoderError::Artifact(e.to_string()))?;
        let expected_w = art.emb_dim + art.struct_dim;
        if art.struct_dim != 8
            || art.struct_mean.len() != 8
            || art.struct_scale.len() != 8
            || art.w_diff.len() != expected_w
            || art.w_disc.len() != expected_w
            || art.w_log_tok.len() != expected_w
            || art.w_reason.len() != expected_w
        {
            return Err(EncoderError::Artifact(
                "IRT cold-start artifact dimension mismatch".into(),
            ));
        }
        Ok(art)
    }

    pub fn predict(&self, emb: &[f32], struct8: &[f32; 8]) -> IrtPrediction {
        let mut x = Vec::with_capacity(emb.len() + 8);
        for &v in emb {
            x.push(v as f64);
        }
        for (i, &sv) in struct8.iter().enumerate() {
            let mu = self.struct_mean.get(i).copied().unwrap_or(0.0);
            let sc = self.struct_scale.get(i).copied().unwrap_or(1.0).max(1e-12);
            x.push((sv as f64 - mu) / sc);
        }
        let difficulty = dot(&self.w_diff, &x, self.b_diff).clamp(-4.0, 4.0);
        let discrimination = dot(&self.w_disc, &x, self.b_disc).exp().clamp(0.35, 3.5);
        let log_tok = dot(&self.w_log_tok, &x, self.b_log_tok).clamp(0.5, 9.0);
        let pred_out_tokens = (log_tok.exp_m1() * self.token_smear.max(0.5)).clamp(16.0, 8192.0);
        let needs_reasoning = sigmoid(dot(&self.w_reason, &x, self.b_reason));
        IrtPrediction {
            difficulty,
            discrimination,
            pred_out_tokens,
            needs_reasoning,
        }
    }

    /// Computes prompt-adaptive success probability for ANY unseen model from its domain-weighted
    /// prior capability `prior_quality` (in `[0.03, 0.97]`) and this query's IRT parameters.
    pub fn predict_model_quality(&self, pred: &IrtPrediction, prior_quality: f64) -> f64 {
        let theta = logit(prior_quality);
        sigmoid(pred.discrimination * (theta - pred.difficulty)).clamp(0.02, 0.99)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn irt_clamps_outputs_and_ranks_stronger_prior_higher() {
        let irt = IrtColdStartRouter {
            schema: "synapsegate.irt_coldstart_onnx.v7".into(),
            encoder_repo: "test".into(),
            encoder_onnx: "model.onnx".into(),
            encoder_sha256: None,
            tokenizer_sha256: None,
            encoder_prefix: String::new(),
            encoder_max_len: 512,
            emb_dim: 2,
            struct_dim: 8,
            struct_mean: vec![0.0; 8],
            struct_scale: vec![1.0; 8],
            w_diff: vec![0.0; 10],
            b_diff: 99.0, // clamped to 4.0
            w_disc: vec![0.0; 10],
            b_disc: -99.0, // exp clamped to 0.35
            w_log_tok: vec![0.0; 10],
            b_log_tok: 99.0, // clamped to 9.0 -> max 8192
            token_smear: 1.0,
            w_reason: vec![0.0; 10],
            b_reason: 0.0,
            parity_fixture: vec![],
        };
        let pred = irt.predict(&[0.0, 0.0], &[0.0; 8]);
        assert!((pred.difficulty - 4.0).abs() < 1e-9);
        assert!((pred.discrimination - 0.35).abs() < 1e-9);
        assert!((pred.pred_out_tokens - (9.0f64).exp_m1()).abs() < 1e-6);
        assert!((pred.needs_reasoning - 0.5).abs() < 1e-9);
        let q_low = irt.predict_model_quality(&pred, 0.2);
        let q_high = irt.predict_model_quality(&pred, 0.9);
        assert!(q_high > q_low);
    }
}
