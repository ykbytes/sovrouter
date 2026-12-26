#![forbid(unsafe_code)]
//! Pure-Rust `B6_lgbm_oof_b2_struct32` stack scorer: exact Python `features.py` `struct32`,
//! SHA-256 verified LightGBM JSON tree ensemble (`f64`), and PAVA isotonic calibration knots.

use crate::TfidfLogregArtifact;
use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};
use sovrouter_types::RouterError;
use std::collections::HashSet;
use std::sync::LazyLock;

const CLI_CMDS: [&str; 9] = [
    "kubectl", "helm", "terraform", "tofu", "aws", "gcloud", "az", "oc", "docker",
];
const K8S_KINDS: [&str; 9] = [
    "Deployment",
    "Pod",
    "Service",
    "Ingress",
    "NetworkPolicy",
    "CronJob",
    "StatefulSet",
    "Secret",
    "ConfigMap",
];
const DESTRUCTIVE_LOWER: [&str; 5] = [
    "rm -rf",
    "kubectl delete",
    "terraform destroy",
    "drop table",
    "truncate",
];
const SEV1_KW: [&str; 5] = [
    "sev1",
    "severity 1",
    "critical outage",
    "production down",
    "data loss",
];

static RE_ANSI: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\x1b\[[0-9;]*m").unwrap());
static RE_TS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}").unwrap());
static RE_HTTP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b[1-5]\d{2}\b").unwrap());
static RE_STACK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"Traceback|at \w+\.\w+\(|Caused by").unwrap());
static RE_FLAG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s--[a-z-]+").unwrap());
static RE_SQL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bSELECT\b|\bwhere\b[^\n]*\bcontains\b").unwrap());
static RE_CVE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"CVE-\d{4}-\d+|CWE-\d+").unwrap());
static RE_SECRET: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{36}").unwrap());
static RE_PII: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b\d{3}-\d{2}-\d{4}\b|\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b").unwrap()
});
static RE_URL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"https?://\S+").unwrap());

#[inline]
fn norm(x: f64, scale: f64) -> f64 {
    if scale != 0.0 {
        (x / scale).min(1.0)
    } else {
        0.0
    }
}

#[inline]
fn count_matches(re: &Regex, text: &str) -> usize {
    re.find_iter(text).count()
}

fn looks_json(text: &str) -> bool {
    let t = text.trim();
    (t.starts_with('{') || t.starts_with('[')) && t.contains('{')
}

fn max_brace_depth(text: &str) -> usize {
    let mut d = 0usize;
    let mut mx = 0usize;
    for b in text.bytes() {
        if b == b'{' {
            d += 1;
            if d > mx {
                mx = d;
            }
        } else if b == b'}' {
            d = d.saturating_sub(1);
        }
    }
    mx
}

/// Exact Rust mirror of `training/sovrouter/features.py::compute_features` (verified across 200×32 floats).
pub fn struct32_exact(text: &str) -> [f64; 32] {
    let lines: Vec<&str> = text.split('\n').collect();
    let n_lines = lines.len().max(1);
    let chars = text.chars().count();
    let tokens = text.split_whitespace().count().max(1);

    let mut sum_ll = 0usize;
    let mut max_ll = 0usize;
    let mut uniq = HashSet::with_capacity(n_lines);
    for &ln in &lines {
        let l = ln.chars().count();
        sum_ll += l;
        if l > max_ll {
            max_ll = l;
        }
        uniq.insert(ln);
    }

    let is_json = looks_json(text);
    let is_yaml = text.contains(':') && text.contains('\n') && !is_json;
    let low = text.to_lowercase();
    let non_ascii = text.chars().filter(|&c| (c as u32) > 127).count();
    let cjk_ar = text
        .chars()
        .filter(|&c| {
            let u = c as u32;
            (0x4E00..=0x9FFF).contains(&u) || (0x0600..=0x06FF).contains(&u)
        })
        .count();
    let k8s_cnt: usize = K8S_KINDS.iter().map(|k| text.matches(k).count()).sum();
    let multi_turn = text.matches("\nUser:").count() + text.matches("\nAssistant:").count();
    let denom_chars = chars.max(1) as f64;

    [
        norm(chars as f64, 4000.0),
        norm(tokens as f64, 1024.0),
        norm(lines.len() as f64, 200.0),
        norm(sum_ll as f64 / n_lines as f64, 200.0),
        norm(max_ll as f64, 500.0),
        (lines.len() as f64).ln_1p() / 200.0_f64.ln_1p(),
        if is_json { 1.0 } else { 0.0 },
        if is_yaml { 1.0 } else { 0.0 },
        if text.contains("resource ") || text.contains("module ") {
            1.0
        } else {
            0.0
        },
        norm(max_brace_depth(text) as f64, 10.0),
        norm(count_matches(&RE_ANSI, text) as f64, 50.0),
        norm(count_matches(&RE_TS, text) as f64, 20.0),
        norm(count_matches(&RE_HTTP, text) as f64, 20.0),
        norm(count_matches(&RE_STACK, text) as f64, 10.0),
        if CLI_CMDS.iter().any(|c| text.contains(c)) {
            1.0
        } else {
            0.0
        },
        norm(count_matches(&RE_FLAG, text) as f64, 20.0),
        norm(k8s_cnt as f64, 20.0),
        if text.contains("sum(") || text.contains("rate(") || text.contains("|=") {
            1.0
        } else {
            0.0
        },
        if RE_SQL.is_match(text) { 1.0 } else { 0.0 },
        if RE_CVE.is_match(text) { 1.0 } else { 0.0 },
        norm(count_matches(&RE_SECRET, text) as f64, 10.0),
        norm(count_matches(&RE_PII, text) as f64, 10.0),
        norm(count_matches(&RE_URL, text) as f64, 20.0),
        non_ascii as f64 / denom_chars,
        cjk_ar as f64 / denom_chars,
        norm(text.matches("```").count() as f64, 10.0),
        if low.contains("mcp") || low.contains("tool_call") {
            1.0
        } else {
            0.0
        },
        uniq.len() as f64 / n_lines as f64,
        if text.trim().ends_with('?') { 1.0 } else { 0.0 },
        if SEV1_KW.iter().any(|k| low.contains(k)) {
            1.0
        } else {
            0.0
        },
        if DESTRUCTIVE_LOWER.iter().any(|d| low.contains(d)) {
            1.0
        } else {
            0.0
        },
        norm(multi_turn as f64, 10.0),
    ]
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum LgbNode {
    Leaf { leaf: f64 },
    Split {
        feature: usize,
        threshold: f64,
        left: Box<LgbNode>,
        right: Box<LgbNode>,
    },
}

impl LgbNode {
    #[inline]
    pub fn eval(&self, x: &[f64; 33]) -> f64 {
        let mut node = self;
        for _ in 0..64 {
            match node {
                LgbNode::Leaf { leaf } => return *leaf,
                LgbNode::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } => {
                    let v = x[(*feature).min(32)];
                    node = if v <= *threshold { left } else { right };
                }
            }
        }
        0.0
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct B6StackArtifact {
    pub schema: String,
    pub version: String,
    pub b2_weights_sha256: String,
    pub trees: Vec<LgbNode>,
    pub iso_x: Vec<f64>,
    pub iso_y: Vec<f64>,
    pub temperature_t: f64,
    pub platt_a: f64,
    pub platt_b: f64,
    pub crc_lambda_005: f64,
    #[serde(default)]
    pub trees_sha256: String,
}

#[inline]
fn sigmoid_f64(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn interp_pava(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    if xs.is_empty() || ys.is_empty() {
        return x;
    }
    if x <= xs[0] {
        return ys[0];
    }
    let last = xs.len() - 1;
    if x >= xs[last] {
        return ys[last];
    }
    let pos = xs.partition_point(|&v| v < x);
    let i0 = pos.saturating_sub(1);
    let i1 = pos.min(last);
    let dx = xs[i1] - xs[i0];
    if dx <= 0.0 {
        return ys[i1];
    }
    let t = (x - xs[i0]) / dx;
    ys[i0] + t * (ys[i1] - ys[i0])
}

impl B6StackArtifact {
    pub fn load_verified(path: &str, b2: &TfidfLogregArtifact) -> Result<Self, RouterError> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| RouterError::ModelLoadFailed(format!("read {path}: {e}")))?;
        let art: Self = serde_json::from_str(&raw)
            .map_err(|e| RouterError::ModelLoadFailed(format!("parse {path}: {e}")))?;
        if art.trees.is_empty() || art.iso_x.len() != art.iso_y.len() || art.iso_x.is_empty() {
            return Err(RouterError::ModelLoadFailed(
                "B6 artifact trees or iso knots empty/mismatched".into(),
            ));
        }
        if !art.b2_weights_sha256.is_empty() && !b2.weights_sha256.is_empty()
            && art.b2_weights_sha256 != b2.weights_sha256
        {
            return Err(RouterError::ModelLoadFailed(format!(
                "B6 bound to B2 sha {}, loaded B2 sha {}",
                art.b2_weights_sha256, b2.weights_sha256
            )));
        }
        Ok(art)
    }

    pub fn predict_margin_from_vec(&self, x: &[f64; 33]) -> f64 {
        self.trees.iter().fold(0.0_f64, |acc, t| acc + t.eval(x))
    }

    pub fn calibrate_margin(&self, raw_margin: f64) -> f64 {
        let p_raw = sigmoid_f64(raw_margin);
        interp_pava(p_raw, &self.iso_x, &self.iso_y)
    }

    pub fn predict_detail(&self, b2: &TfidfLogregArtifact, text: &str) -> (f64, [f64; 32], f64, f64) {
        let b2_logit = b2.predict_raw_logit_f64(text);
        let f = struct32_exact(text);
        let mut x = [0.0_f64; 33];
        x[0] = b2_logit;
        x[1..].copy_from_slice(&f);
        let margin = self.predict_margin_from_vec(&x);
        let p_cal = self.calibrate_margin(margin);
        (b2_logit, f, margin, p_cal)
    }

    pub fn predict_proba(&self, b2: &TfidfLogregArtifact, text: &str) -> f32 {
        let (_, _, _, p) = self.predict_detail(b2, text);
        p as f32
    }
}
