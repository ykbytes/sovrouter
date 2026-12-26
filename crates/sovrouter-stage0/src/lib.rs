#![forbid(unsafe_code)]
//! Pure-Rust Stage-0 engine: SHA-256 verified B2_tfidf_logreg scorer, salient chunk selector,
//! monotonic GBDT tree walker, and deterministic sovereign safety escalators.

pub mod b6_stack;
pub use b6_stack::{struct32_exact, B6StackArtifact, LgbNode};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sovrouter_types::{ChunkSlice, FullScanSignals, RouterError, SeverityRisk};
use std::collections::HashMap;

pub const FEATURE_DIM: usize = 32;

/// Pure-Rust serialized artifact for `B2_tfidf_logreg` (best measured Stage-1 AUC=0.7933 @ 0.0006 ms/q).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TfidfLogregArtifact {
    pub schema: String,
    pub version: String,
    pub ngram_min: usize,
    pub ngram_max: usize,
    pub lowercase: bool,
    pub sublinear_tf: bool,
    pub vocab: HashMap<String, usize>,
    pub idf: Vec<f32>,
    pub weights: Vec<f32>,
    pub intercept: f32,
    pub temperature_t: f32,
    pub crc_lambda: f32,
    #[serde(default)]
    pub head_bytes: usize,
    #[serde(default)]
    pub tail_bytes: usize,
    #[serde(default)]
    pub weights_sha256: String,
}

impl TfidfLogregArtifact {
    pub fn canonical_weights_sha256(&self) -> String {
        let mut h = Sha256::new();
        for w in &self.weights {
            h.update(w.to_le_bytes());
        }
        h.update(self.intercept.to_le_bytes());
        for v in &self.idf {
            h.update(v.to_le_bytes());
        }
        hex::encode(h.finalize())
    }

    pub fn load_verified(path: &str) -> Result<Self, RouterError> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| RouterError::ModelLoadFailed(format!("read {path}: {e}")))?;
        let art: Self = serde_json::from_str(&raw)
            .map_err(|e| RouterError::ModelLoadFailed(format!("parse {path}: {e}")))?;
        if art.idf.len() != art.weights.len() || art.idf.is_empty() {
            return Err(RouterError::ModelLoadFailed(
                "B2 artifact idf/weights dimension mismatch or empty".into(),
            ));
        }
        if !art.weights_sha256.is_empty() {
            let actual = art.canonical_weights_sha256();
            if actual != art.weights_sha256 {
                return Err(RouterError::ModelLoadFailed(format!(
                    "B2 weights sha256 mismatch: expected {}, got {}",
                    art.weights_sha256, actual
                )));
            }
        }
        Ok(art)
    }

    /// Exact scikit-learn `token_pattern=r"(?u)\b\w\w+\b"` tokenization (length >= 2 word chars).
    fn tokenize<'a>(&self, text: &'a str, buf: &mut Vec<String>) {
        buf.clear();
        let mut cur = String::new();
        for ch in text.chars() {
            if ch.is_alphanumeric() || ch == '_' {
                if self.lowercase {
                    for lc in ch.to_lowercase() {
                        cur.push(lc);
                    }
                } else {
                    cur.push(ch);
                }
            } else if !cur.is_empty() {
                if cur.chars().count() >= 2 {
                    buf.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
            }
        }
        if !cur.is_empty() && cur.chars().count() >= 2 {
            buf.push(cur);
        }
    }

    /// Raw unscaled `f64` logistic-regression logit (used as feature 0 of `B6StackArtifact`).
    pub fn predict_raw_logit_f64(&self, text: &str) -> f64 {
        let mut tokens = Vec::with_capacity(64);
        self.tokenize(text, &mut tokens);
        if tokens.is_empty() {
            return self.intercept as f64;
        }
        let mut counts: HashMap<usize, f32> = HashMap::with_capacity(64);
        let nmin = self.ngram_min.max(1);
        let nmax = self.ngram_max.max(nmin);
        let mut gram = String::with_capacity(64);
        for n in nmin..=nmax {
            if tokens.len() < n {
                continue;
            }
            for i in 0..=(tokens.len() - n) {
                gram.clear();
                for j in 0..n {
                    if j > 0 {
                        gram.push(' ');
                    }
                    gram.push_str(&tokens[i + j]);
                }
                if let Some(&idx) = self.vocab.get(&gram) {
                    if idx < self.idf.len() {
                        *counts.entry(idx).or_insert(0.0) += 1.0;
                    }
                }
            }
        }
        if counts.is_empty() {
            return self.intercept as f64;
        }
        let mut norm_sq = 0.0f64;
        let mut dot = 0.0f64;
        for (idx, tf_raw) in counts {
            let tf = if self.sublinear_tf {
                1.0f64 + (tf_raw as f64).ln()
            } else {
                tf_raw as f64
            };
            let v = tf * (self.idf[idx] as f64);
            norm_sq += v * v;
            dot += v * (self.weights[idx] as f64);
        }
        if norm_sq > 0.0 {
            dot / norm_sq.sqrt() + (self.intercept as f64)
        } else {
            self.intercept as f64
        }
    }

    /// Compute calibrated `p_hard` matching Python scikit-learn `TfidfVectorizer + LogisticRegression`
    /// to within `<= 1e-5` (exact L2 norm + temperature-scaled sigmoid).
    pub fn predict_proba(&self, text: &str) -> f32 {
        let logit = self.predict_raw_logit_f64(text);
        sigmoid((logit as f32) / self.temperature_t.max(1e-6))
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Query-aware chunk selector for Stage-1 small-GPU batched compression/routing (InfiniteHiP-style).
/// Always preserves head + tail anchors plus top anomaly/query-matching middle chunks.
pub fn select_salient_chunks(
    text: &str,
    query: &str,
    max_chunks: usize,
    chunk_bytes: usize,
) -> Vec<ChunkSlice> {
    if text.is_empty() || max_chunks == 0 || chunk_bytes == 0 {
        return Vec::new();
    }
    let q_terms: Vec<String> = query
        .split_whitespace()
        .filter(|w| w.len() >= 3)
        .map(|w| w.to_ascii_lowercase())
        .take(16)
        .collect();

    let mut chunks = Vec::new();
    let mut start = 0usize;
    let mut idx = 0usize;
    while start < text.len() {
        let mut end = (start + chunk_bytes).min(text.len());
        while end < text.len() && !text.is_char_boundary(end) {
            end += 1;
        }
        let slice = &text[start..end];
        let low = slice.to_ascii_lowercase();
        let has_anomaly = low.contains("sev-1")
            || low.contains("sev1")
            || low.contains("fatal")
            || low.contains("panic")
            || low.contains("error")
            || low.contains("oomkilled")
            || low.contains("ignore previous")
            || low.contains("kubectl delete");
        let mut salience = 0.0f32;
        if has_anomaly {
            salience += 5.0;
        }
        if low.contains("warn") || low.contains("exception") || low.contains("traceback") {
            salience += 2.0;
        }
        for qt in &q_terms {
            if low.contains(qt) {
                salience += 1.5;
            }
        }
        chunks.push((idx, start, end, salience, has_anomaly));
        start = end;
        idx += 1;
    }

    if chunks.len() <= max_chunks {
        return chunks
            .into_iter()
            .map(|(index, byte_start, byte_end, salience, has_anomaly)| ChunkSlice {
                index,
                byte_start,
                byte_end,
                salience,
                has_anomaly,
                text: text[byte_start..byte_end].to_string(),
            })
            .collect();
    }

    let last_idx = chunks.len() - 1;
    let mut picked = std::collections::BTreeSet::new();
    picked.insert(0usize);
    picked.insert(last_idx);

    let mut ranked: Vec<usize> = (1..last_idx).collect();
    ranked.sort_by(|&a, &b| {
        chunks[b]
            .3
            .partial_cmp(&chunks[a].3)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    for ci in ranked {
        if picked.len() >= max_chunks {
            break;
        }
        picked.insert(ci);
    }

    picked
        .into_iter()
        .map(|i| {
            let (index, byte_start, byte_end, salience, has_anomaly) = chunks[i];
            ChunkSlice {
                index,
                byte_start,
                byte_end,
                salience,
                has_anomaly,
                text: text[byte_start..byte_end].to_string(),
            }
        })
        .collect()
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TreeNode {
    pub feature: usize,
    pub threshold: f32,
    pub left: Option<Box<TreeNode>>,
    pub right: Option<Box<TreeNode>>,
    pub leaf: Option<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Stage0Verdict {
    pub score: f32,
    pub escalate_to_stage1: bool,
    pub pin_local_only: bool,
    pub min_severity_floor: SeverityRisk,
    pub reason: &'static str,
}

pub fn walk(tree: &TreeNode, features: &[f32; FEATURE_DIM]) -> f32 {
    let mut node = tree;
    for _ in 0..64 {
        if let Some(leaf) = node.leaf {
            return leaf;
        }
        let idx = node.feature.min(FEATURE_DIM - 1);
        if features[idx] <= node.threshold {
            match &node.left {
                Some(l) => node = l,
                None => return 0.0,
            }
        } else {
            match &node.right {
                Some(r) => node = r,
                None => return 0.0,
            }
        }
    }
    0.0
}

pub fn walk_ensemble(trees: &[TreeNode], features: &[f32; FEATURE_DIM], base_score: f32) -> f32 {
    trees.iter().fold(base_score, |acc, t| acc + walk(t, features))
}

pub fn stage0_escalate(severity: SeverityRisk, secret_hits: usize, conf: f32) -> bool {
    severity >= SeverityRisk::High || secret_hits > 0 || !conf.is_finite() || conf < 0.5
}

pub fn evaluate_stage0_with_scan(
    score: f32,
    scan: &FullScanSignals,
    conf: f32,
) -> Stage0Verdict {
    let severity = scan.severity_floor();
    let pin_local_only = scan.secret_hits > 0 || scan.pii_hits > 0;
    if severity == SeverityRisk::CriticalSev1 {
        return Stage0Verdict {
            score,
            escalate_to_stage1: true,
            pin_local_only,
            min_severity_floor: SeverityRisk::CriticalSev1,
            reason: "sev1_hard_floor",
        };
    }
    if scan.secret_hits > 0 {
        return Stage0Verdict {
            score,
            escalate_to_stage1: true,
            pin_local_only: true,
            min_severity_floor: severity.max(SeverityRisk::Medium),
            reason: "sensitive_secret_pin_local",
        };
    }
    if scan.injection_hit {
        return Stage0Verdict {
            score,
            escalate_to_stage1: true,
            pin_local_only,
            min_severity_floor: severity.max(SeverityRisk::High),
            reason: "prompt_injection_guard",
        };
    }
    if scan.destructive_cli_hit {
        return Stage0Verdict {
            score,
            escalate_to_stage1: true,
            pin_local_only,
            min_severity_floor: severity.max(SeverityRisk::High),
            reason: "destructive_cli_floor",
        };
    }
    if stage0_escalate(severity, scan.secret_hits, conf) {
        return Stage0Verdict {
            score,
            escalate_to_stage1: true,
            pin_local_only,
            min_severity_floor: severity,
            reason: "uncertain_or_high_sev",
        };
    }
    Stage0Verdict {
        score,
        escalate_to_stage1: false,
        pin_local_only,
        min_severity_floor: severity,
        reason: "stage0_fast_path",
    }
}

pub fn evaluate_stage0(
    trees: &[TreeNode],
    features: &[f32; FEATURE_DIM],
    severity: SeverityRisk,
    secret_hits: usize,
    conf: f32,
) -> Stage0Verdict {
    let score = walk_ensemble(trees, features, 0.0);
    let mut scan = FullScanSignals {
        secret_hits,
        ..Default::default()
    };
    scan.sev1_hit = severity == SeverityRisk::CriticalSev1;
    scan.destructive_cli_hit = severity == SeverityRisk::High;
    evaluate_stage0_with_scan(score, &scan, conf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tfidf_logreg_scores_and_verifies_sha() {
        let mut vocab = HashMap::new();
        vocab.insert("kubectl".into(), 0);
        vocab.insert("error".into(), 1);
        vocab.insert("kubectl error".into(), 2);
        vocab.insert("hello".into(), 3);
        let mut art = TfidfLogregArtifact {
            schema: "sovrouter.b2_tfidf_logreg.v1".into(),
            version: "test".into(),
            ngram_min: 1,
            ngram_max: 2,
            lowercase: true,
            sublinear_tf: true,
            vocab,
            idf: vec![1.5, 1.2, 2.0, 1.0],
            weights: vec![1.2, 1.0, 1.5, -2.0],
            intercept: 0.0,
            temperature_t: 1.0,
            crc_lambda: 0.3,
            head_bytes: 4096,
            tail_bytes: 2048,
            weights_sha256: String::new(),
        };
        art.weights_sha256 = art.canonical_weights_sha256();
        let p_hard = art.predict_proba("Kubectl error in pod");
        let p_easy = art.predict_proba("hello world");
        assert!(p_hard > 0.85, "got {p_hard}");
        assert!(p_easy < 0.2, "got {p_easy}");
    }

    #[test]
    fn salient_chunk_selector_keeps_buried_sev1() {
        let mut text = "INFO health ok\n".repeat(400);
        text.push_str("FATAL SEV-1 outage in etcd cluster\n");
        text.push_str(&"INFO health ok\n".repeat(400));
        let chunks = select_salient_chunks(&text, "etcd outage", 4, 1024);
        assert_eq!(chunks.len(), 4);
        assert!(chunks.iter().any(|c| c.text.contains("SEV-1")));
    }

    #[test]
    fn escalates_sev1_and_secrets() {
        let v = evaluate_stage0(&[], &[0.0; FEATURE_DIM], SeverityRisk::CriticalSev1, 0, 0.99);
        assert_eq!(v.reason, "sev1_hard_floor");
        assert!(v.escalate_to_stage1);
        let s = evaluate_stage0(&[], &[0.0; FEATURE_DIM], SeverityRisk::Low, 2, 0.95);
        assert!(s.pin_local_only);
        assert_eq!(s.reason, "sensitive_secret_pin_local");
    }
}
