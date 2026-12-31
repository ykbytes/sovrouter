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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouterMlpWeights {
    pub w1: Vec<Vec<f64>>,
    pub b1: Vec<f64>,
    pub ln1_w: Vec<f64>,
    pub ln1_b: Vec<f64>,
    pub w2: Vec<Vec<f64>>,
    pub b2: Vec<f64>,
    pub ln2_w: Vec<f64>,
    pub ln2_b: Vec<f64>,
    pub w_q: Vec<Vec<f64>>,
    pub b_q: Vec<f64>,
    pub w_t: Vec<Vec<f64>>,
    pub b_t: Vec<f64>,
}

fn erf_approx_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

fn gelu_f64(x: f64) -> f64 {
    0.5 * x * (1.0 + erf_approx_f64(x * std::f64::consts::FRAC_1_SQRT_2))
}

fn layer_norm_f64(x: &[f64], w: &[f64], b: &[f64]) -> Vec<f64> {
    let n = x.len().max(1) as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n;
    let inv = 1.0 / (var + 1e-5).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, &v)| (v - mean) * inv * w[i] + b[i])
        .collect()
}

fn linear_f64(x: &[f64], w: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    w.iter()
        .zip(b.iter())
        .map(|(row, &bias)| {
            let mut acc = bias;
            for (&wv, &xv) in row.iter().zip(x.iter()) {
                acc += wv * xv;
            }
            acc
        })
        .collect()
}

/// Rust-executable CARROT-Ridge / SynapseGate v6 tariff-decoupled residual quality + cost predictor
/// (`synapsegate.carrot_ridge_onnx.v5` and `synapsegate.residual_tariff_onnx.v6`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CarrotRidgeRouter {
    pub schema: String,
    pub pool: String,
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
    pub models: Vec<String>,
    pub struct_mean: Vec<f64>,
    pub struct_scale: Vec<f64>,
    pub w_q: Vec<Vec<f64>>,
    pub b_q: Vec<f64>,
    pub w_log_cost: Vec<Vec<f64>>,
    pub b_log_cost: Vec<f64>,
    pub cost_scale: f64,
    pub default_lambda: f64,
    /// Optional v6 live-editable per-token tariffs `[$/prompt_tok, $/completion_tok]` per model.
    /// When present, `w_log_cost`/`b_log_cost` (and optional `mlp.w_t`) predict `log1p(completion_tokens)`
    /// and USD cost is computed dynamically as `prompt_tok * p_in + expm1(log_t) * smear * p_out`.
    #[serde(default)]
    pub tariffs: Option<Vec<[f64; 2]>>,
    /// Optional Duan smearing retransformation factor per model for `expm1(log1p(completion_tokens))`.
    #[serde(default)]
    pub token_smear: Option<Vec<f64>>,
    /// Optional v6 2-layer Pairwise-Weighted Residual MLP blended with Ridge (`mlp_blend` in `[0, 1]`).
    #[serde(default)]
    pub mlp_blend: f64,
    #[serde(default)]
    pub mlp: Option<RouterMlpWeights>,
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
    pub pred_out_tokens: Vec<f64>,
    pub pred_prompt_tokens: f64,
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
        if let Some(ref t) = art.tariffs
            && t.len() != m
        {
            return Err(EncoderError::Artifact(
                "CARROT v6 tariffs length mismatch".into(),
            ));
        }
        if let Some(ref sm) = art.token_smear
            && sm.len() != m
        {
            return Err(EncoderError::Artifact(
                "CARROT v6 token_smear length mismatch".into(),
            ));
        }
        if let Some(ref mlp) = art.mlp {
            let h1 = mlp.w1.len();
            let h2 = mlp.w2.len();
            if h1 == 0
                || h2 == 0
                || mlp.w1.iter().any(|r| r.len() != expected_w)
                || mlp.b1.len() != h1
                || mlp.ln1_w.len() != h1
                || mlp.ln1_b.len() != h1
                || mlp.w2.iter().any(|r| r.len() != h1)
                || mlp.b2.len() != h2
                || mlp.ln2_w.len() != h2
                || mlp.ln2_b.len() != h2
                || mlp.w_q.len() != m
                || mlp.w_q.iter().any(|r| r.len() != h2)
                || mlp.b_q.len() != m
                || mlp.w_t.len() != m
                || mlp.w_t.iter().any(|r| r.len() != h2)
                || mlp.b_t.len() != m
            {
                return Err(EncoderError::Artifact(
                    "CARROT v6 MLP tensor dimension mismatch".into(),
                ));
            }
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
        let mut pred_out_tokens = Vec::with_capacity(m);
        let mut utilities = Vec::with_capacity(m);
        let c_scale = self.cost_scale.max(1e-9);

        // Optional v6 Pairwise-Weighted Residual MLP forward pass
        let (mlp_q, mlp_t): (Option<Vec<f64>>, Option<Vec<f64>>) = if let Some(ref mlp) = self.mlp {
            let h1_lin = linear_f64(&x, &mlp.w1, &mlp.b1);
            let h1_ln = layer_norm_f64(&h1_lin, &mlp.ln1_w, &mlp.ln1_b);
            let h1: Vec<f64> = h1_ln.into_iter().map(gelu_f64).collect();
            let h2_lin = linear_f64(&h1, &mlp.w2, &mlp.b2);
            let h2_ln = layer_norm_f64(&h2_lin, &mlp.ln2_w, &mlp.ln2_b);
            let h2: Vec<f64> = h2_ln.into_iter().map(gelu_f64).collect();
            (
                Some(linear_f64(&h2, &mlp.w_q, &mlp.b_q)),
                Some(linear_f64(&h2, &mlp.w_t, &mlp.b_t)),
            )
        } else {
            (None, None)
        };
        let mb = if self.mlp.is_some() {
            self.mlp_blend.clamp(0.0, 1.0)
        } else {
            0.0
        };
        // struct8[0] = log1p(raw_tok_count) -> exact prompt token count estimate
        let prompt_tok = (struct8[0] as f64).exp_m1().max(1.0);

        let mut best_idx = 0usize;
        let mut best_u = f64::NEG_INFINITY;
        for j in 0..m {
            let mut q_ridge = self.b_q[j];
            for (wv, xv) in self.w_q[j].iter().zip(x.iter()) {
                q_ridge += wv * xv;
            }
            let q_r = q_ridge.clamp(0.0, 1.0);
            let q = if let Some(ref mq) = mlp_q {
                ((1.0 - mb) * q_r + mb * mq[j].clamp(0.0, 1.0)).clamp(0.0, 1.0)
            } else {
                q_r
            };

            let mut lc_ridge = self.b_log_cost[j];
            for (wv, xv) in self.w_log_cost[j].iter().zip(x.iter()) {
                lc_ridge += wv * xv;
            }
            let lc = if let Some(ref mt) = mlp_t {
                (1.0 - mb) * lc_ridge + mb * mt[j]
            } else {
                lc_ridge
            };

            let (cost, out_tok) = if let Some(ref tariffs) = self.tariffs {
                let smear = self
                    .token_smear
                    .as_ref()
                    .and_then(|s| s.get(j).copied())
                    .unwrap_or(1.0);
                let est_comp_tok = lc.clamp(0.0, 12.0).exp_m1() * smear;
                (
                    (prompt_tok * tariffs[j][0] + est_comp_tok * tariffs[j][1]).max(1e-9),
                    est_comp_tok.max(1.0),
                )
            } else {
                ((lc.clamp(0.0, 12.0).exp_m1()) / 1e4, 256.0)
            };

            let u = q - lam * (cost / c_scale);
            if u > best_u {
                best_u = u;
                best_idx = j;
            }
            pred_quality.push(q);
            pred_cost_usd.push(cost);
            pred_out_tokens.push(out_tok);
            utilities.push(u);
        }

        CarrotPrediction {
            pred_quality,
            pred_cost_usd,
            pred_out_tokens,
            pred_prompt_tokens: prompt_tok,
            utilities,
            best_idx,
        }
    }
}
