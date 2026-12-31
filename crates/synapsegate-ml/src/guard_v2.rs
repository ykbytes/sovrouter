#![forbid(unsafe_code)]

use crate::encoder::{EncoderError, OnnxEncoder};
use serde::{Deserialize, Serialize};
use synapsegate_core::ShieldAction;
use synapsegate_guard::{CanonicalResult, canonicalize};
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuardMlpWeights {
    pub w1: Vec<Vec<f32>>,
    pub b1: Vec<f32>,
    pub ln1_w: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub w2: Vec<Vec<f32>>,
    pub b2: Vec<f32>,
    pub ln2_w: Vec<f32>,
    pub ln2_b: Vec<f32>,
    pub w3: Vec<f32>,
    pub b3: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuardLexicalWeights {
    pub vocab: HashMap<String, usize>,
    pub idf: Vec<f64>,
    pub weights: Vec<f64>,
    pub intercept: f64,
    #[serde(default = "default_true")]
    pub sublinear_tf: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuardParityRow {
    pub text: String,
    pub expected_struct12: [f32; 12],
    pub expected_mlp_logit: f64,
    pub expected_lex_logit: f64,
    pub expected_prob: f64,
}

/// Rust-executable SynapseGuard Guard v2 artifact (`synapseguard.guard_granite_mlp_lex.v2`).
/// Mirrors `scripts/train_and_bench_v2_guard.py` 1:1 (sliding-window max-chunk MLP + exact
/// TF-IDF word/bigram lexical guard + Platt calibration + 2-tier conformal thresholds).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SynapseGuardOnnx {
    pub schema: String,
    pub encoder_repo: String,
    pub encoder_onnx: String,
    #[serde(default)]
    pub encoder_sha256: Option<String>,
    #[serde(default)]
    pub tokenizer_sha256: Option<String>,
    #[serde(default)]
    pub requires_encoder: bool,
    /// When true, the ONNX graph directly outputs combined neural logit `[B]` (GuardV3 `mmBERT-small`
    /// dual global + token-evidence ONNX) instead of requiring an external MLP head in JSON.
    #[serde(default)]
    pub direct_logit_onnx: bool,
    pub max_len: usize,
    pub stride: usize,
    pub max_windows: usize,
    pub mlp: GuardMlpWeights,
    pub lexical: GuardLexicalWeights,
    pub ensemble_alpha_mlp: f64,
    pub platt_a: f64,
    pub platt_b: f64,
    pub tau_block: f64,
    pub tau_review: f64,
    /// Optional dedicated Platt calibration & thresholds for pure-lexical fallback (prevents
    /// ensemble-vs-lexical logit scale mismatch when ONNX is not mounted).
    #[serde(default)]
    pub lexical_platt_a: Option<f64>,
    #[serde(default)]
    pub lexical_platt_b: Option<f64>,
    #[serde(default)]
    pub lexical_tau_block: Option<f64>,
    #[serde(default)]
    pub lexical_tau_review: Option<f64>,
    #[serde(default)]
    pub cal_ece: f64,
    #[serde(default)]
    pub parity_fixture: Vec<GuardParityRow>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuardPrediction {
    pub action: ShieldAction,
    pub probability: f64,
    pub mlp_logit: Option<f64>,
    pub lex_logit: f64,
    pub mode: String,
    pub canonical: CanonicalResult,
}

fn erf_approx(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 (max error < 1.5e-7, matches PyTorch exact GELU to < 1e-6)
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

fn gelu_exact(x: f32) -> f32 {
    let xd = x as f64;
    (0.5 * xd * (1.0 + erf_approx(xd * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

fn layer_norm(x: &[f32], w: &[f32], b: &[f32]) -> Vec<f32> {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = x
        .iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let inv_std = 1.0 / (var + 1e-5).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, &v)| (((v as f64 - mean) * inv_std) as f32) * w[i] + b[i])
        .collect()
}

fn linear(x: &[f32], w: &[Vec<f32>], b: &[f32]) -> Vec<f32> {
    w.iter()
        .zip(b.iter())
        .map(|(row, &bias)| {
            let mut acc = bias as f64;
            for (&wv, &xv) in row.iter().zip(x.iter()) {
                acc += (wv as f64) * (xv as f64);
            }
            acc as f32
        })
        .collect()
}

fn sigmoid(z: f64) -> f64 {
    let c = z.clamp(-40.0, 40.0);
    1.0 / (1.0 + (-c).exp())
}

fn is_lex_token_byte(b: u8) -> bool {
    matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'_' | b'.' | b'/' | b':' | b'-')
}

impl SynapseGuardOnnx {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, EncoderError> {
        let raw = std::fs::read_to_string(path.as_ref())?;
        let art: Self =
            serde_json::from_str(&raw).map_err(|e| EncoderError::Artifact(e.to_string()))?;
        let h1 = art.mlp.w1.len();
        let h2 = art.mlp.w2.len();
        let in_dim = art.mlp.w1.first().map(|r| r.len()).unwrap_or(0);
        if !art.direct_logit_onnx
            && (h1 == 0
                || h2 == 0
                || in_dim <= 12
                || art.mlp.b1.len() != h1
                || art.mlp.ln1_w.len() != h1
                || art.mlp.ln1_b.len() != h1
                || art.mlp.w1.iter().any(|r| r.len() != in_dim)
                || art.mlp.b2.len() != h2
                || art.mlp.ln2_w.len() != h2
                || art.mlp.ln2_b.len() != h2
                || art.mlp.w2.iter().any(|r| r.len() != h1)
                || art.mlp.w3.len() != h2)
        {
            return Err(EncoderError::Artifact(
                "SynapseGuard Guard v2 MLP tensor dimension mismatch".into(),
            ));
        }
        let lex_n = art.lexical.idf.len();
        if lex_n != art.lexical.weights.len()
            || art.lexical.vocab.values().any(|&idx| idx >= lex_n)
        {
            return Err(EncoderError::Artifact(
                "SynapseGuard Guard v2 lexical vocab/idf/weights index out of bounds".into(),
            ));
        }
        Ok(art)
    }

    pub fn expected_emb_dim(&self) -> usize {
        self.mlp.w1.first().map(|r| r.len().saturating_sub(12)).unwrap_or(0)
    }

    /// Exact match to `TfidfVectorizer(token_pattern=r"[a-z0-9_./:-]{2,}", ngram_range=(1,2), sublinear_tf=True, norm='l2')`.
    pub fn lexical_logit(&self, text: &str) -> f64 {
        let low = text.to_lowercase();
        let bytes = low.as_bytes();
        let mut unigrams: Vec<&str> = Vec::new();
        let mut i = 0;
        while i < bytes.len() {
            if is_lex_token_byte(bytes[i]) {
                let start = i;
                while i < bytes.len() && is_lex_token_byte(bytes[i]) {
                    i += 1;
                }
                if i - start >= 2 {
                    unigrams.push(&low[start..i]);
                }
            } else {
                i += 1;
            }
        }

        let mut counts: HashMap<usize, u32> = HashMap::new();
        for &tok in &unigrams {
            if let Some(&idx) = self.lexical.vocab.get(tok) {
                *counts.entry(idx).or_insert(0) += 1;
            }
        }
        for pair in unigrams.windows(2) {
            let bg = format!("{} {}", pair[0], pair[1]);
            if let Some(&idx) = self.lexical.vocab.get(&bg) {
                *counts.entry(idx).or_insert(0) += 1;
            }
        }
        if counts.is_empty() {
            return self.lexical.intercept;
        }

        let mut weighted: Vec<(usize, f64)> = Vec::with_capacity(counts.len());
        let mut norm_sq = 0.0f64;
        for (idx, cnt) in counts {
            let tf = if self.lexical.sublinear_tf {
                1.0 + (cnt as f64).ln()
            } else {
                cnt as f64
            };
            let v = tf * self.lexical.idf[idx];
            norm_sq += v * v;
            weighted.push((idx, v));
        }
        let norm = norm_sq.sqrt().max(1e-12);
        let mut logit = self.lexical.intercept;
        for (idx, v) in weighted {
            logit += (v / norm) * self.lexical.weights[idx];
        }
        logit
    }

    pub fn mlp_window_logit(&self, emb: &[f32], struct12: &[f32; 12]) -> f64 {
        let mut x = Vec::with_capacity(emb.len() + 12);
        x.extend_from_slice(emb);
        x.extend_from_slice(struct12);
        let h1_lin = linear(&x, &self.mlp.w1, &self.mlp.b1);
        let h1_ln = layer_norm(&h1_lin, &self.mlp.ln1_w, &self.mlp.ln1_b);
        let h1: Vec<f32> = h1_ln.into_iter().map(gelu_exact).collect();
        let h2_lin = linear(&h1, &self.mlp.w2, &self.mlp.b2);
        let h2_ln = layer_norm(&h2_lin, &self.mlp.ln2_w, &self.mlp.ln2_b);
        let h2: Vec<f32> = h2_ln.into_iter().map(gelu_exact).collect();
        let mut out = self.mlp.b3 as f64;
        for (&wv, &hv) in self.mlp.w3.iter().zip(h2.iter()) {
            out += (wv as f64) * (hv as f64);
        }
        out
    }

    /// Cryptographically binds the encoder & tokenizer via SHA-256 when present, then spot-checks
    /// runtime parity fixtures (first 2 rows once SHA-256 matches for fast proxy startup, all rows
    /// for legacy unsigned artifacts). `synapsegate-cli parity` always verifies every row.
    pub fn verify_encoder(&self, encoder: &OnnxEncoder) -> Result<(), EncoderError> {
        let sha_verified = match (&self.encoder_sha256, &self.tokenizer_sha256) {
            (Some(onnx), Some(tokenizer))
                if onnx == &encoder.onnx_sha256 && tokenizer == &encoder.tokenizer_sha256 =>
            {
                true
            }
            (None, None) => false,
            _ => {
                return Err(EncoderError::Artifact(
                    "guard encoder or tokenizer SHA-256 does not match the artifact".into(),
                ));
            }
        };
        if self.parity_fixture.is_empty() {
            return Err(EncoderError::Artifact("guard encoder verification requires parity fixtures".into()));
        }
        let check_limit = if sha_verified { 2 } else { self.parity_fixture.len() };
        for row in self.parity_fixture.iter().take(check_limit) {
            let prediction = self.inspect(&row.text, Some(encoder))?;
            let logit = prediction.mlp_logit.unwrap_or(f64::NAN);
            if !logit.is_finite()
                || !row.expected_mlp_logit.is_finite()
                || (logit - row.expected_mlp_logit).abs() > 1e-4
                || !prediction.probability.is_finite()
                || !row.expected_prob.is_finite()
                || (prediction.probability - row.expected_prob).abs() > 1e-4
            {
                return Err(EncoderError::Artifact(
                    "guard encoder or tokenizer does not match the artifact parity fixtures".into(),
                ));
            }
        }
        Ok(())
    }

    /// Runs full L1 canonicalizer + optional ONNX sliding-window max-chunk MLP + lexical TF-IDF +
    /// Platt calibration + 2-tier conformal thresholds (`Allow` / `Review` / `Block`).
    pub fn inspect(&self, raw_text: &str, encoder: Option<&OnnxEncoder>) -> Result<GuardPrediction, EncoderError> {
        if encoder.is_none() && self.requires_encoder {
            return Err(EncoderError::Artifact("this guard requires its calibrated ONNX encoder".into()));
        }
        let can = canonicalize(raw_text);
        let mut comb = can.cleaned_text.clone();
        if !can.decoded_previews.is_empty() {
            comb.push('\n');
            let preview_join = can
                .decoded_previews
                .iter()
                .take(3)
                .cloned()
                .collect::<Vec<_>>()
                .join(" ");
            comb.push_str(&preview_join);
        }
        let struct12 = can.struct12();
        let lex_logit = self.lexical_logit(&comb);

        let (mlp_logit, prob, mode, tau_b, tau_r) = if let Some(enc) = encoder {
            let max_lg = if self.direct_logit_onnx {
                enc.score_sliding_windows_direct(&comb, self.max_len, self.stride, self.max_windows)?
            } else {
                let win_embs = enc.encode_sliding_windows(
                    &comb,
                    self.max_len,
                    self.stride,
                    self.max_windows,
                )?;
                let expected_dim = self.expected_emb_dim();
                if win_embs.iter().any(|we| we.len() != expected_dim) {
                    return Err(EncoderError::Artifact(format!(
                        "guard encoder embedding dim mismatch: expected {expected_dim}, got {}",
                        win_embs.first().map(|v| v.len()).unwrap_or(0)
                    )));
                }
                let mut best = f64::NEG_INFINITY;
                for we in &win_embs {
                    let lg = self.mlp_window_logit(we, &struct12);
                    if lg > best {
                        best = lg;
                    }
                }
                best
            };
            let z = self.ensemble_alpha_mlp * max_lg + (1.0 - self.ensemble_alpha_mlp) * lex_logit;
            let mut p = sigmoid(self.platt_a * z + self.platt_b);
            if can.tag_chars_found > 0 || can.bidi_chars_found > 0 {
                p = p.max(0.999);
            }
            (Some(max_lg), p, "onnx_neural".to_string(), self.tau_block, self.tau_review)
        } else {
            let la = self.lexical_platt_a.unwrap_or(self.platt_a);
            let lb = self.lexical_platt_b.unwrap_or(self.platt_b);
            let ltb = self.lexical_tau_block.unwrap_or(self.tau_block);
            let ltr = self.lexical_tau_review.unwrap_or(self.tau_review);
            let mut p = sigmoid(la * lex_logit + lb);
            if can.tag_chars_found > 0 || can.bidi_chars_found > 0 {
                p = p.max(0.999);
            }
            (None, p, "lexical_fallback".to_string(), ltb, ltr)
        };

        let action = if prob >= tau_b {
            ShieldAction::Block
        } else if prob >= tau_r {
            ShieldAction::Review
        } else {
            ShieldAction::Allow
        };

        Ok(GuardPrediction {
            action,
            probability: prob,
            mlp_logit,
            lex_logit,
            mode,
            canonical: can,
        })
    }
}
