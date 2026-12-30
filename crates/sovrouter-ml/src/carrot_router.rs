#![forbid(unsafe_code)]

use crate::encoder::EncoderError;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouterParityRow {
    pub prompt: String,
    pub expected_emb_first8: Vec<f32>,
    pub expected_struct8: [f32; 8],
    pub expected_pred_q: Vec<f32>,
    pub expected_pred_cost: Vec<f64>,
    pub expected_choice_idx: usize,
}

/// Rust-executable CARROT-Ridge multi-model quality + USD cost predictor
/// (`sovrouter.carrot_ridge_onnx.v5`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CarrotRidgeRouter {
    pub schema: String,
    pub pool: String,
    pub encoder_repo: String,
    pub encoder_onnx: String,
    #[serde(default)]
    pub encoder_prefix: String,
    #[serde(default = "default_max_len")]
    pub encoder_max_len: usize,
    pub emb_dim: usize,
    pub struct_dim: usize,
    pub models: Vec<String>,
    pub struct_mean: Vec<f64>,
    pub struct_scale: Vec<f64>,
    pub w_q: Vec<Vec<f64>>,
    pub b_q: Vec<f64>,
    pub w_log_cost: Vec<Vec<f64>>,
    pub b_log_cost: Vec<f64>,
    pub cost_scale: f64,
    pub default_lambda: f64,
    #[serde(default)]
    pub val_mean_perf: Vec<f64>,
    #[serde(default)]
    pub val_mean_cost: Vec<f64>,
    #[serde(default)]
    pub parity_fixture: Vec<RouterParityRow>,
}

fn default_max_len() -> usize {
    512
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CarrotPrediction {
    pub pred_quality: Vec<f64>,
    pub pred_cost_usd: Vec<f64>,
    pub utilities: Vec<f64>,
    pub best_idx: usize,
}

impl CarrotRidgeRouter {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, EncoderError> {
        let raw = std::fs::read_to_string(path.as_ref())?;
        let art: Self =
            serde_json::from_str(&raw).map_err(|e| EncoderError::Artifact(e.to_string()))?;
        let m = art.models.len();
        let expected_w = art.emb_dim + art.struct_dim;
        if m == 0
            || art.struct_dim != 8
            || art.struct_mean.len() != 8
            || art.struct_scale.len() != 8
            || art.w_q.len() != m
            || art.b_q.len() != m
            || art.w_log_cost.len() != m
            || art.b_log_cost.len() != m
            || art.w_q.iter().any(|r| r.len() != expected_w)
            || art.w_log_cost.iter().any(|r| r.len() != expected_w)
        {
            return Err(EncoderError::Artifact(
                "CARROT artifact models/weights/bias dimension mismatch".into(),
            ));
        }
        Ok(art)
    }

    pub fn predict(&self, emb: &[f32], struct8: &[f32; 8], lambda_opt: Option<f64>) -> CarrotPrediction {
        let lam = lambda_opt.unwrap_or(self.default_lambda);
        let mut x = Vec::with_capacity(emb.len() + 8);
        for &v in emb {
            x.push(v as f64);
        }
        for (i, &sv) in struct8.iter().enumerate() {
            let mu = self.struct_mean.get(i).copied().unwrap_or(0.0);
            let sc = self.struct_scale.get(i).copied().unwrap_or(1.0).max(1e-12);
            x.push((sv as f64 - mu) / sc);
        }

        let m = self.models.len();
        let mut pred_quality = Vec::with_capacity(m);
        let mut pred_cost_usd = Vec::with_capacity(m);
        let mut utilities = Vec::with_capacity(m);
        let c_scale = self.cost_scale.max(1e-9);

        let mut best_idx = 0usize;
        let mut best_u = f64::NEG_INFINITY;
        for j in 0..m {
            let mut q = self.b_q[j];
            for (wv, xv) in self.w_q[j].iter().zip(x.iter()) {
                q += wv * xv;
            }
            let q = q.clamp(0.0, 1.0);

            let mut lc = self.b_log_cost[j];
            for (wv, xv) in self.w_log_cost[j].iter().zip(x.iter()) {
                lc += wv * xv;
            }
            let cost = (lc.clamp(0.0, 12.0).exp_m1()) / 1e4;
            let u = q - lam * (cost / c_scale);
            if u > best_u {
                best_u = u;
                best_idx = j;
            }
            pred_quality.push(q);
            pred_cost_usd.push(cost);
            utilities.push(u);
        }

        CarrotPrediction {
            pred_quality,
            pred_cost_usd,
            utilities,
            best_idx,
        }
    }
}
