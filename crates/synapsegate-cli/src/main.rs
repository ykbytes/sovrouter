#![forbid(unsafe_code)]
//! `synapsegate-cli` — Unified v10 CLI sharing the exact same server & ONNX runtime as `synapsegate-proxy`.
//! Subcommands: `serve`, `route`, `shield`, `parity`, `probe`, `presets`, `models`, `stats`,
//! `feedback`, `reload`, `validate`, `init`, and `bench`.

use clap::{Parser, Subcommand};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};
use synapsegate_core::{
    GuardMode, ModelProfile, PiiRoutingMode, PresetConfig, ProviderKind, RouteDecision,
    RuleAction, RuleCondition, RoutingRule, ShieldAction, SovereigntyTier, ThinkingMode,
    ThinkingStyle, builtin_presets, validate_upstream_url,
};
use synapsegate_ml::{
    CarrotRidgeRouter, Domain6Classifier, IrtColdStartRouter, OnnxEncoder, SynapseGuardOnnx,
};
use synapsegate_proxy::{
    AppState, MlBundle, ProxyConfig, RouteOptions, ShieldReport, ShieldRequest,
    compute_route_decision_with_opts, join_upstream_url, run_shield_pipeline, serve,
};

#[derive(Parser, Debug)]
#[command(
    name = "synapsegate",
    version,
    about = "SynapseGate v10 — Zero-Unsafe Rust ONNX AI Gateway & SynapseGuard CLI"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Start the unified OpenAI-compatible routing & SynapseGuard proxy (default 0.0.0.0:8080).
    Serve {
        /// Optional JSON config file path (also sets config_path for POST /admin/reload & SIGHUP).
        #[arg(long)]
        config: Option<PathBuf>,
        /// Optional UI directory override containing console assets.
        #[arg(long)]
        ui_dir: Option<PathBuf>,
        /// Optional default preset name (e.g. coding-agent, finops-max, sovereign-strict).
        #[arg(long)]
        preset: Option<String>,
        /// Content guard action mode: block | sanitize | escalate | shadow.
        #[arg(long)]
        guard_mode: Option<String>,
        /// Privacy floor mode for secrets/PII: block | local_only | redact_and_route | audit.
        #[arg(long)]
        pii_routing: Option<String>,
        /// Optional listen address (overrides SYNAPSEGATE_LISTEN_ADDR).
        #[arg(long)]
        listen: Option<String>,
        /// Optional upstream URL (overrides SYNAPSEGATE_UPSTREAM_URL).
        #[arg(long)]
        upstream: Option<String>,
        #[arg(long)]
        onnx_model: Option<PathBuf>,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        #[arg(long)]
        guard_onnx_model: Option<PathBuf>,
        #[arg(long)]
        guard_tokenizer: Option<PathBuf>,
        #[arg(long)]
        router_artifact: Option<PathBuf>,
        #[arg(long)]
        irt_artifact: Option<PathBuf>,
        #[arg(long)]
        domain_artifact: Option<PathBuf>,
        #[arg(long)]
        guard_artifact: Option<PathBuf>,
        #[arg(long, default_value_t = 4)]
        threads: usize,
    },
    /// Run offline routing decision on a prompt (ONNX when artifacts provided, or config/heuristic/rules).
    Route {
        #[arg(long)]
        prompt: String,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        preset: Option<String>,
        #[arg(long)]
        mode: Option<String>,
        #[arg(long)]
        tools: bool,
        #[arg(long)]
        vision: bool,
        #[arg(long)]
        json_schema: bool,
        #[arg(long)]
        session_id: Option<String>,
        #[arg(long)]
        onnx_model: Option<PathBuf>,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        #[arg(long)]
        router_artifact: Option<PathBuf>,
        #[arg(long)]
        irt_artifact: Option<PathBuf>,
        #[arg(long)]
        domain_artifact: Option<PathBuf>,
        #[arg(long)]
        lambda: Option<f64>,
        #[arg(long)]
        json: bool,
    },
    /// Run offline SynapseGuard L1-L4 + Guard v2 inspection on text.
    Shield {
        #[arg(long)]
        text: String,
        /// Guard action mode: block | sanitize | escalate | shadow.
        #[arg(long)]
        mode: Option<String>,
        /// Always show secret/PII redacted preview when findings exist.
        #[arg(long)]
        redact_pii: bool,
        #[arg(long)]
        onnx_model: Option<PathBuf>,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        #[arg(long)]
        guard_artifact: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Prove Python <-> Rust numerical parity (`max|Δ| <= tol` and 100% top-1 agreement)
    /// across real compiled ONNX Runtime (`ort`) + `tokenizers` + router/domain/irt/guard heads.
    Parity {
        #[arg(long)]
        onnx_model: PathBuf,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        router_artifact: Option<PathBuf>,
        #[arg(long)]
        irt_artifact: Option<PathBuf>,
        #[arg(long)]
        domain_artifact: Option<PathBuf>,
        #[arg(long)]
        guard_artifact: Option<PathBuf>,
        #[arg(long, default_value_t = 1e-4)]
        tol: f64,
        #[arg(long, default_value_t = 4)]
        threads: usize,
    },
    /// Live BULLPEN cold-start prober: sends real prompts to an OpenAI-compatible endpoint
    /// and writes empirical latency & response profile JSON (zero hardcoded priors).
    Probe {
        #[arg(long)]
        endpoint: String,
        #[arg(long)]
        model: String,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// List built-in and configured routing presets with key policy knobs.
    Presets {
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// List configured models with sovereignty, context window, capability badges, and pricing.
    Models {
        #[arg(long)]
        config: Option<PathBuf>,
        /// Filter models: local | eu | us | tools | vision | json | free.
        #[arg(long)]
        filter: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Query a running SynapseGate proxy (/readyz, /v1/stats, optional /admin/audit) and display a dashboard.
    Stats {
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        url: String,
        /// Optional admin bearer token (falls back to SYNAPSEGATE_ADMIN_TOKEN).
        #[arg(long)]
        admin_token: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Submit user quality feedback for a completed request ID (POST /v1/feedback).
    Feedback {
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        url: String,
        #[arg(long)]
        request_id: String,
        /// Rating: up | down | 1 | 0 (or float in 0.0..=1.0).
        #[arg(long)]
        rating: String,
    },
    /// Trigger atomic hot config reload on a running proxy (POST /admin/reload).
    Reload {
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        url: String,
        /// Admin bearer token (falls back to SYNAPSEGATE_ADMIN_TOKEN).
        #[arg(long)]
        admin_token: Option<String>,
    },
    /// Strictly parse and validate a ProxyConfig JSON file (SSRF, presets, rules, secrets, keys).
    Validate {
        #[arg(long)]
        config: PathBuf,
    },
    /// Generate a ready-to-run SynapseGate JSON configuration with smart presets and rules.
    Init {
        /// Starter profile: universal | local | sovereign | smart.
        #[arg(long, default_value = "smart")]
        profile: String,
        #[arg(long, default_value = "synapsegate.json")]
        out: PathBuf,
        /// Overwrite output file if it already exists.
        #[arg(long)]
        force: bool,
    },
    /// Fast offline simulation across configured presets vs baseline model.
    Bench {
        /// Path to prompts file (.jsonl or newline-delimited .txt).
        #[arg(long)]
        prompts: PathBuf,
        #[arg(long)]
        config: Option<PathBuf>,
        /// Optional single preset to simulate (default: all configured presets).
        #[arg(long)]
        preset: Option<String>,
        #[arg(long)]
        json: bool,
    },
}

// ---------------------------------------------------------------------------
// Terminal formatting & NO_COLOR helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Palette {
    enabled: bool,
}

impl Palette {
    fn detect() -> Self {
        let no_color = std::env::var("NO_COLOR").ok();
        let is_tty = std::io::stdout().is_terminal();
        Self {
            enabled: use_color_with(no_color.as_deref(), is_tty),
        }
    }

    #[cfg(test)]
    fn plain() -> Self {
        Self { enabled: false }
    }

    fn paint(&self, code: &str, text: &str) -> String {
        if self.enabled {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    }

    fn bold(&self, text: &str) -> String {
        self.paint("1", text)
    }

    fn dim(&self, text: &str) -> String {
        self.paint("2", text)
    }

    fn green(&self, text: &str) -> String {
        self.paint("32", text)
    }

    fn yellow(&self, text: &str) -> String {
        self.paint("33", text)
    }

    fn red(&self, text: &str) -> String {
        self.paint("31", text)
    }

    fn cyan(&self, text: &str) -> String {
        self.paint("36", text)
    }
}

fn use_color_with(no_color_env: Option<&str>, is_tty: bool) -> bool {
    let disabled = no_color_env.is_some_and(|v| !v.is_empty());
    is_tty && !disabled
}

fn ascii_bar(fraction: f64, width: usize) -> String {
    let clamped = if fraction.is_finite() {
        fraction.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let filled = (clamped * width as f64).round() as usize;
    let empty = width.saturating_sub(filled);
    format!("{}{}", "#".repeat(filled), ".".repeat(empty))
}

fn format_table(headers: &[&str], rows: &[Vec<String>]) -> String {
    let mut widths: Vec<usize> = headers.iter().map(|h| h.len()).collect();
    for row in rows {
        for (i, cell) in row.iter().enumerate() {
            if i < widths.len() {
                widths[i] = widths[i].max(cell.len());
            }
        }
    }
    let mut out = String::new();
    for (i, h) in headers.iter().enumerate() {
        if i > 0 {
            out.push_str("  ");
        }
        out.push_str(&format!("{h:<w$}", w = widths[i]));
    }
    out.push('\n');
    for (i, w) in widths.iter().enumerate() {
        if i > 0 {
            out.push_str("  ");
        }
        out.push_str(&"-".repeat(*w));
    }
    out.push('\n');
    for row in rows {
        for (i, cell) in row.iter().enumerate() {
            if i > 0 {
                out.push_str("  ");
            }
            let w = widths.get(i).copied().unwrap_or(cell.len());
            out.push_str(&format!("{cell:<w$}"));
        }
        out.push('\n');
    }
    out
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() && max_chars > 3 {
        let head: String = s.chars().take(max_chars - 3).collect();
        format!("{head}...")
    } else {
        collected
    }
}

fn format_ctx(ctx: usize) -> String {
    if ctx >= 1_000_000 && ctx.is_multiple_of(1_000_000) {
        format!("{}M", ctx / 1_000_000)
    } else if ctx >= 1_000_000 {
        format!("{:.1}M", ctx as f64 / 1_000_000.0)
    } else if ctx >= 1_000 {
        format!("{}k", ctx / 1_000)
    } else {
        ctx.to_string()
    }
}

fn format_sov_list(sov: Option<&[SovereigntyTier]>) -> String {
    match sov {
        Some(list) if !list.is_empty() => list
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join(","),
        Some(_) => "none".into(),
        None => "any".into(),
    }
}

fn format_usd_opt(v: Option<f64>) -> String {
    match v {
        Some(x) => format!("${x:.4}"),
        None => "-".into(),
    }
}

fn format_provider(p: ProviderKind) -> &'static str {
    match p {
        ProviderKind::Vllm => "vllm",
        ProviderKind::Sglang => "sglang",
        ProviderKind::OpenAi => "openai",
        ProviderKind::OpenRouter => "openrouter",
        ProviderKind::OpenCode => "opencode",
        ProviderKind::Mistral => "mistral",
        ProviderKind::Ollama => "ollama",
        ProviderKind::Custom => "custom",
    }
}

// ---------------------------------------------------------------------------
// Parsing & config loading helpers
// ---------------------------------------------------------------------------

fn parse_guard_mode_cli(raw: &str) -> Result<GuardMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "block" => Ok(GuardMode::Block),
        "sanitize" => Ok(GuardMode::Sanitize),
        "escalate" => Ok(GuardMode::Escalate),
        "shadow" => Ok(GuardMode::Shadow),
        other => Err(format!(
            "invalid --guard-mode '{other}' (expected: block | sanitize | escalate | shadow)"
        )),
    }
}

fn parse_pii_routing_cli(raw: &str) -> Result<PiiRoutingMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "block" => Ok(PiiRoutingMode::Block),
        "local_only" | "local-only" | "local" => Ok(PiiRoutingMode::LocalOnly),
        "redact_and_route" | "redact-and-route" | "redact" => Ok(PiiRoutingMode::RedactAndRoute),
        "audit" => Ok(PiiRoutingMode::Audit),
        other => Err(format!(
            "invalid --pii-routing '{other}' (expected: block | local_only | redact_and_route | audit)"
        )),
    }
}

fn parse_feedback_rating(raw: &str) -> Result<f64, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "up" | "good" | "yes" | "positive" => Ok(1.0),
        "down" | "bad" | "no" | "negative" => Ok(0.0),
        s => {
            let v: f64 = s.parse().map_err(|_| {
                format!("invalid --rating '{raw}' (expected: up | down | 1 | 0 | 0.0..=1.0)")
            })?;
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(format!(
                    "invalid --rating '{raw}': value must be finite and within [0.0, 1.0]"
                ));
            }
            Ok(v)
        }
    }
}

fn load_config(config_path: Option<&Path>, apply_env: bool) -> Result<ProxyConfig, String> {
    let mut cfg = match config_path {
        Some(path) => {
            let raw = std::fs::read_to_string(path)
                .map_err(|e| format!("failed to read config '{}': {e}", path.display()))?;
            let mut parsed: ProxyConfig = serde_json::from_str(&raw)
                .map_err(|e| format!("failed to parse config '{}': {e}", path.display()))?;
            parsed.config_path = Some(path.to_path_buf());
            parsed
        }
        None => ProxyConfig::default(),
    };
    if apply_env {
        cfg.apply_env_overrides();
    }
    Ok(cfg)
}

fn resolve_admin_token(cli_token: Option<String>) -> Option<String> {
    cli_token
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            std::env::var("SYNAPSEGATE_ADMIN_TOKEN")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
}

fn build_http_client(timeout_secs: u64) -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(timeout_secs))
        .build()
        .map_err(|e| format!("failed to build HTTP client: {e}"))
}

// ---------------------------------------------------------------------------
// Parity runner (preserved verbatim in behavior)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn run_parity(
    onnx_model: PathBuf,
    tokenizer: PathBuf,
    router_artifact: Option<PathBuf>,
    irt_artifact: Option<PathBuf>,
    domain_artifact: Option<PathBuf>,
    guard_artifact: Option<PathBuf>,
    tol: f64,
    threads: usize,
) -> Result<bool, Box<dyn std::error::Error>> {
    if router_artifact.is_none()
        && irt_artifact.is_none()
        && domain_artifact.is_none()
        && guard_artifact.is_none()
    {
        return Err("at least one of --router-artifact, --irt-artifact, --domain-artifact, or --guard-artifact is required".into());
    }
    let mut all_ok = true;
    let mut report = serde_json::Map::new();

    if let Some(rp) = router_artifact {
        let cr = CarrotRidgeRouter::load(&rp)?;
        let enc = OnnxEncoder::load(
            &onnx_model,
            &tokenizer,
            &cr.encoder_prefix,
            cr.encoder_max_len,
            threads,
        )?;
        let mut max_emb_err = 0.0f64;
        let mut max_s8_err = 0.0f64;
        let mut max_q_err = 0.0f64;
        let mut max_c_err = 0.0f64;
        let mut choice_matches = 0usize;
        let mut lat_ms = Vec::new();

        for row in &cr.parity_fixture {
            let t0 = Instant::now();
            let (emb, s8, _) = enc.encode_multi_window(&row.prompt)?;
            let pred = cr.predict(&emb, &s8, None);
            lat_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

            for (a, b) in emb.iter().take(8).zip(row.expected_emb_first8.iter()) {
                max_emb_err = max_emb_err.max((*a as f64 - *b as f64).abs());
            }
            for (a, b) in s8.iter().zip(row.expected_struct8.iter()) {
                max_s8_err = max_s8_err.max((*a as f64 - *b as f64).abs());
            }
            for (a, b) in pred.pred_quality.iter().zip(row.expected_pred_q.iter()) {
                max_q_err = max_q_err.max((*a - *b as f64).abs());
            }
            let legacy_v6_s8_0 =
                cr.schema == "synapsegate.residual_tariff_onnx.v6" && cr.tariffs.is_some();
            for (j, (a, b)) in pred
                .pred_cost_usd
                .iter()
                .zip(row.expected_pred_cost.iter())
                .enumerate()
            {
                let expected = if legacy_v6_s8_0 && let Some(ref tariffs) = cr.tariffs {
                    let char_tok = (s8[0] as f64).exp_m1().max(1.0);
                    let real_tok = (s8[1] as f64).exp_m1().max(1.0);
                    (*b - (char_tok - real_tok) * tariffs[j][0]).max(1e-9)
                } else {
                    *b
                };
                max_c_err = max_c_err.max((*a - expected).abs());
            }
            if !legacy_v6_s8_0 && pred.best_idx == row.expected_choice_idx {
                choice_matches += 1;
            } else if legacy_v6_s8_0 {
                let mut best_exp = 0usize;
                let mut best_u = f64::NEG_INFINITY;
                let c_scale = cr.cost_scale.max(1e-9);
                if let Some(ref tariffs) = cr.tariffs {
                    let char_tok = (s8[0] as f64).exp_m1().max(1.0);
                    let real_tok = (s8[1] as f64).exp_m1().max(1.0);
                    for j in 0..cr.models.len() {
                        let q = row.expected_pred_q[j] as f64;
                        let ec = (row.expected_pred_cost[j]
                            - (char_tok - real_tok) * tariffs[j][0])
                            .max(1e-9);
                        let u = q - cr.default_lambda * (ec / c_scale);
                        if u > best_u {
                            best_u = u;
                            best_exp = j;
                        }
                    }
                    if pred.best_idx == best_exp {
                        choice_matches += 1;
                    }
                }
            }
        }
        lat_ms.sort_by(|a, b| a.total_cmp(b));
        let p50 = lat_ms.get(lat_ms.len() / 2).copied().unwrap_or(0.0);
        let p95 = lat_ms
            .get(((lat_ms.len().saturating_sub(1)) as f64 * 0.95) as usize)
            .copied()
            .unwrap_or(0.0);
        let n = cr.parity_fixture.len();
        let passed = n > 0
            && max_emb_err <= tol
            && max_s8_err <= tol
            && max_q_err <= tol
            && max_c_err <= tol
            && choice_matches == n;
        all_ok &= passed;
        report.insert(
            "carrot_router".into(),
            json!({
                "pool": cr.pool,
                "schema": cr.schema,
                "v6_legacy_prompt_tok_adjusted": cr.schema == "synapsegate.residual_tariff_onnx.v6" && cr.tariffs.is_some(),
                "n_rows": n,
                "max_emb_err": max_emb_err,
                "max_struct8_err": max_s8_err,
                "max_pred_q_err": max_q_err,
                "max_pred_cost_err": max_c_err,
                "top1_matches": choice_matches,
                "rust_ort_p50_ms": (p50 * 100.0).round() / 100.0,
                "rust_ort_p95_ms": (p95 * 100.0).round() / 100.0,
                "passed": passed
            }),
        );
    }

    if let Some(ip) = irt_artifact {
        let irt = IrtColdStartRouter::load(&ip)?;
        let enc = OnnxEncoder::load(
            &onnx_model,
            &tokenizer,
            &irt.encoder_prefix,
            irt.encoder_max_len,
            threads,
        )?;
        let mut max_diff_err = 0.0f64;
        let mut max_disc_err = 0.0f64;
        let mut max_tok_err = 0.0f64;
        let mut max_reas_err = 0.0f64;
        for row in &irt.parity_fixture {
            let (emb, s8, _) = enc.encode_multi_window(&row.prompt)?;
            let pred = irt.predict(&emb, &s8);
            max_diff_err = max_diff_err.max((pred.difficulty - row.expected_difficulty).abs());
            max_disc_err = max_disc_err.max((pred.discrimination - row.expected_discrimination).abs());
            max_tok_err = max_tok_err.max((pred.pred_out_tokens - row.expected_out_tokens).abs());
            max_reas_err = max_reas_err.max((pred.needs_reasoning - row.expected_needs_reasoning).abs());
        }
        let n = irt.parity_fixture.len();
        let passed = n > 0
            && max_diff_err <= tol
            && max_disc_err <= tol
            && max_tok_err <= (tol * 100.0).max(1e-2)
            && max_reas_err <= tol;
        all_ok &= passed;
        report.insert(
            "irt_coldstart".into(),
            json!({
                "n_rows": n,
                "max_difficulty_err": max_diff_err,
                "max_discrimination_err": max_disc_err,
                "max_out_tokens_err": max_tok_err,
                "max_needs_reasoning_err": max_reas_err,
                "passed": passed
            }),
        );
    }

    if let Some(dp) = domain_artifact {
        let clf = Domain6Classifier::load(&dp)?;
        let enc = OnnxEncoder::load(
            &onnx_model,
            &tokenizer,
            &clf.encoder_prefix,
            clf.encoder_max_len,
            threads,
        )?;
        let mut max_p_err = 0.0f64;
        let mut matches = 0usize;
        for row in &clf.parity_fixture {
            let (emb, s8, _) = enc.encode_multi_window(&row.prompt)?;
            let pred = clf.predict(&emb, &s8);
            for (a, b) in pred.probs.iter().zip(row.expected_probs.iter()) {
                max_p_err = max_p_err.max((*a - *b).abs());
            }
            if pred.domain == row.expected_domain {
                matches += 1;
            }
        }
        let n = clf.parity_fixture.len();
        let passed = n > 0 && max_p_err <= tol && matches == n;
        all_ok &= passed;
        report.insert(
            "domain_6class".into(),
            json!({
                "n_rows": n,
                "max_prob_err": max_p_err,
                "top1_matches": matches,
                "passed": passed
            }),
        );
    }

    if let Some(gp) = guard_artifact {
        let g2 = SynapseGuardOnnx::load(&gp)?;
        let enc = OnnxEncoder::load(&onnx_model, &tokenizer, "", g2.max_len, threads)?;
        let mut max_s12_err = 0.0f64;
        let mut max_mlp_err = 0.0f64;
        let mut max_lex_err = 0.0f64;
        let mut max_prob_err = 0.0f64;
        let mut action_matches = 0usize;
        let mut lat_ms = Vec::new();
        for row in &g2.parity_fixture {
            let t0 = Instant::now();
            let pred = g2.inspect(&row.text, Some(&enc))?;
            lat_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            let s12 = pred.canonical.struct12();
            for (a, b) in s12.iter().zip(row.expected_struct12.iter()) {
                max_s12_err = max_s12_err.max((*a as f64 - *b as f64).abs());
            }
            if let Some(ml) = pred.mlp_logit {
                max_mlp_err = max_mlp_err.max((ml - row.expected_mlp_logit).abs());
            }
            max_lex_err = max_lex_err.max((pred.lex_logit - row.expected_lex_logit).abs());
            max_prob_err = max_prob_err.max((pred.probability - row.expected_prob).abs());
            let exp_block = row.expected_prob >= g2.tau_block;
            let got_block = pred.probability >= g2.tau_block;
            let exp_rev = row.expected_prob >= g2.tau_review;
            let got_rev = pred.probability >= g2.tau_review;
            if exp_block == got_block && exp_rev == got_rev {
                action_matches += 1;
            }
        }
        lat_ms.sort_by(|a, b| a.total_cmp(b));
        let p50 = lat_ms.get(lat_ms.len() / 2).copied().unwrap_or(0.0);
        let p95 = lat_ms
            .get(((lat_ms.len().saturating_sub(1)) as f64 * 0.95) as usize)
            .copied()
            .unwrap_or(0.0);
        let n = g2.parity_fixture.len();
        let passed = n > 0
            && max_s12_err <= tol
            && max_mlp_err <= tol
            && max_lex_err <= tol
            && max_prob_err <= tol
            && action_matches == n;
        all_ok &= passed;
        report.insert(
            "synapseguard".into(),
            json!({
                "n_rows": n,
                "max_struct12_err": max_s12_err,
                "max_mlp_logit_err": max_mlp_err,
                "max_lex_logit_err": max_lex_err,
                "max_prob_err": max_prob_err,
                "action_matches": action_matches,
                "rust_ort_p50_ms": (p50 * 100.0).round() / 100.0,
                "rust_ort_p95_ms": (p95 * 100.0).round() / 100.0,
                "passed": passed
            }),
        );
    }

    report.insert("all_passed".into(), json!(all_ok));
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(all_ok)
}

// ---------------------------------------------------------------------------
// Route & Shield display helpers
// ---------------------------------------------------------------------------

fn render_route_decision(dec: &RouteDecision, pal: Palette) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "{}  {}\n",
        pal.bold("SynapseGate Route Decision"),
        pal.dim(&format!("({})", dec.engine_mode))
    ));
    let sov = format_sov_list(dec.sovereignty_applied.as_deref());
    let est = dec
        .estimated_cost_usd
        .map(|c| format!("${c:.6}"))
        .unwrap_or_else(|| "-".into());
    let saved = dec
        .saved_vs_baseline_usd
        .map(|s| format!("${s:.6}"))
        .unwrap_or_else(|| "-".into());
    let kv_rows = vec![
        vec!["model".into(), pal.cyan(&dec.selected_model)],
        vec![
            "domain".into(),
            format!("{} ({:.0}%)", dec.domain, dec.domain_confidence * 100.0),
        ],
        vec![
            "preset".into(),
            dec.preset_used.clone().unwrap_or_else(|| "-".into()),
        ],
        vec![
            "rule".into(),
            dec.rule_matched.clone().unwrap_or_else(|| "-".into()),
        ],
        vec!["thinking".into(), dec.thinking_mode.as_str().into()],
        vec!["sovereignty".into(), sov],
        vec![
            "est_cost".into(),
            format!("{est}  (saved vs baseline: {saved})"),
        ],
        vec![
            "lambda".into(),
            format!("{:.4}  |  latency: {:.2} ms", dec.lambda_used, dec.latency_ms),
        ],
        vec![
            "reasons".into(),
            if dec.reasons.is_empty() {
                "-".into()
            } else {
                dec.reasons.join(", ")
            },
        ],
    ];
    for row in kv_rows {
        out.push_str(&format!("  {:<12} {}\n", row[0], row[1]));
    }
    if !dec.candidates.is_empty() {
        out.push('\n');
        let mut sorted = dec.candidates.clone();
        sorted.sort_by(|a, b| b.utility.total_cmp(&a.utility));
        let max_u = sorted
            .iter()
            .filter(|c| c.utility.is_finite())
            .map(|c| c.utility)
            .fold(f64::NEG_INFINITY, f64::max);
        let min_u = sorted
            .iter()
            .filter(|c| c.utility.is_finite())
            .map(|c| c.utility)
            .fold(f64::INFINITY, f64::min);
        let span = (max_u - min_u).max(1e-6);
        let rows: Vec<Vec<String>> = sorted
            .iter()
            .take(8)
            .map(|c| {
                let norm = if max_u > min_u {
                    (c.utility - min_u) / span
                } else {
                    1.0
                };
                let flag = if c.model_id == dec.selected_model {
                    "*"
                } else if c.circuit_open {
                    "!"
                } else {
                    " "
                };
                vec![
                    format!("{flag} {}", truncate_str(&c.model_id, 34)),
                    format!("{:.3}", c.predicted_quality),
                    format!("${:.6}", c.predicted_cost_usd),
                    format!("{:.4}", c.utility),
                    format!("[{}]", ascii_bar(norm, 16)),
                ]
            })
            .collect();
        out.push_str(&format_table(
            &["  CANDIDATE", "QUAL", "COST", "UTILITY", "SCORE"],
            &rows,
        ));
    }
    out
}

fn render_shield_report(rep: &ShieldReport, redact_pii: bool, pal: Palette) -> String {
    let mut out = String::new();
    let pill = match rep.action {
        ShieldAction::Allow => pal.green("[ALLOW]"),
        ShieldAction::Review => pal.yellow("[REVIEW]"),
        ShieldAction::Block => pal.red("[BLOCK]"),
    };
    out.push_str(&format!(
        "{pill} risk={:.4}  engine={}  latency={:.2} ms\n",
        rep.risk_score, rep.guard_mode, rep.latency_ms
    ));
    out.push_str(&format!(
        "  {:<12} {}\n",
        "layers",
        if rep.layers_triggered.is_empty() {
            "-".into()
        } else {
            rep.layers_triggered.join(", ")
        }
    ));
    out.push_str(&format!(
        "  {:<12} {}\n",
        "reasons",
        if rep.reasons.is_empty() {
            "-".into()
        } else {
            rep.reasons.join(", ")
        }
    ));
    out.push_str(&format!(
        "  {:<12} {}\n",
        "pii_secrets",
        if rep.pii_secret_findings.is_empty() {
            "-".into()
        } else {
            rep.pii_secret_findings.join(", ")
        }
    ));
    if let Some(ref san) = rep.sanitized_text {
        out.push_str(&format!(
            "  {:<12} {} (edits={})\n",
            "sanitized",
            truncate_str(&san.replace('\n', "\\n"), 120),
            rep.redactions
        ));
    }
    if (redact_pii || !rep.pii_secret_findings.is_empty())
        && let Some(ref red) = rep.redacted_text
    {
        out.push_str(&format!(
            "  {:<12} {}\n",
            "redacted",
            truncate_str(&red.replace('\n', "\\n"), 120)
        ));
    }
    out
}

// ---------------------------------------------------------------------------
// Presets & Models views
// ---------------------------------------------------------------------------

fn render_presets_table(cfg: &ProxyConfig, pal: Palette) -> String {
    let builtins = builtin_presets();
    let effective = cfg.effective_presets();
    let mut keys: Vec<String> = effective.keys().cloned().collect();
    keys.sort();
    let default_name = cfg
        .default_preset
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase());

    let mut rows = Vec::new();
    for key in keys {
        let p = &effective[&key];
        let is_default = default_name.as_deref() == Some(key.as_str());
        let src = match (builtins.contains_key(&key), cfg.presets.contains_key(&key)) {
            (true, true) => "override",
            (true, false) => "builtin",
            (false, true) => "custom",
            (false, false) => "builtin",
        };
        rows.push(vec![
            if is_default {
                format!("{key}*")
            } else {
                key.clone()
            },
            p.routing_mode.clone().unwrap_or_else(|| "-".into()),
            format_sov_list(p.sovereignty_only.as_deref()),
            p.exclude_free_tier
                .map(|b| if b { "yes" } else { "no" })
                .unwrap_or("-")
                .into(),
            p.session_stickiness_secs
                .map(|s| format!("{s}s"))
                .unwrap_or_else(|| "-".into()),
            p.cascade_verify
                .map(|b| if b { "yes" } else { "no" })
                .unwrap_or("-")
                .into(),
            p.guard_mode
                .map(|g| g.as_str().to_string())
                .unwrap_or_else(|| "-".into()),
            p.pii_routing
                .map(|r| r.as_str().to_string())
                .unwrap_or_else(|| "-".into()),
            format_usd_opt(p.max_cost_per_request_usd),
            src.into(),
        ]);
    }
    let mut out = format!(
        "{}\n",
        pal.bold(&format!("Presets ({}, *=default)", rows.len()))
    );
    out.push_str(&format_table(
        &[
            "PRESET",
            "MODE",
            "SOVEREIGNTY",
            "NO_FREE",
            "STICKY",
            "CASCADE",
            "GUARD",
            "PII",
            "MAX$/REQ",
            "SRC",
        ],
        &rows,
    ));
    out
}

fn filter_models<'a>(models: &'a [ModelProfile], filter: Option<&str>) -> Result<Vec<&'a ModelProfile>, String> {
    let f = filter.map(|s| s.trim().to_ascii_lowercase());
    let mut out = Vec::new();
    for m in models {
        let keep = match f.as_deref() {
            None | Some("") | Some("all") => true,
            Some("local") => m.sovereignty == SovereigntyTier::Local,
            Some("eu") => m.sovereignty == SovereigntyTier::Eu,
            Some("us") => m.sovereignty == SovereigntyTier::Us,
            Some("tools") => m.supports_tools,
            Some("vision") => m.supports_vision,
            Some("json") => m.supports_json_schema,
            Some("free") => m.is_free_model(),
            Some(other) => {
                return Err(format!(
                    "invalid --filter '{other}' (expected: local | eu | us | tools | vision | json | free)"
                ));
            }
        };
        if keep {
            out.push(m);
        }
    }
    Ok(out)
}

fn format_model_caps(m: &ModelProfile) -> String {
    format!(
        "{}{}{}{}",
        if m.supports_tools { 'T' } else { '-' },
        if m.supports_vision { 'V' } else { '-' },
        if m.supports_json_schema { 'J' } else { '-' },
        if m.supports_prompt_caching { 'C' } else { '-' },
    )
}

fn render_models_table(models: &[&ModelProfile], pal: Palette) -> String {
    let rows: Vec<Vec<String>> = models
        .iter()
        .map(|m| {
            let id = if m.enabled {
                m.id.clone()
            } else {
                format!("{} (off)", m.id)
            };
            vec![
                truncate_str(&id, 38),
                format_provider(m.provider).into(),
                m.sovereignty.as_str().into(),
                format_ctx(m.context_window),
                format_model_caps(m),
                format!("${:.3}", m.input_usd_per_1m),
                format!("${:.3}", m.output_usd_per_1m),
                m.cache_read_usd_per_1m
                    .map(|c| format!("${c:.3}"))
                    .unwrap_or_else(|| "-".into()),
                if m.tags.is_empty() {
                    "-".into()
                } else {
                    truncate_str(&m.tags.join(","), 36)
                },
            ]
        })
        .collect();
    let mut out = format!(
        "{}\n",
        pal.bold(&format!("Models ({}, caps: T=tools V=vision J=json C=cache)", rows.len()))
    );
    out.push_str(&format_table(
        &[
            "MODEL",
            "PROVIDER",
            "SOV",
            "CTX",
            "CAPS",
            "IN$/1M",
            "OUT$/1M",
            "CACHE$/1M",
            "TAGS",
        ],
        &rows,
    ));
    out
}

// ---------------------------------------------------------------------------
// Stats dashboard formatter
// ---------------------------------------------------------------------------

fn render_stats_dashboard(
    readyz: &Value,
    stats: &Value,
    audit: Option<&Value>,
    pal: Palette,
) -> String {
    let mut out = String::new();
    let status = readyz
        .get("status")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");
    let status_lbl = if status == "ready" {
        pal.green(status)
    } else {
        pal.yellow(status)
    };
    let router_mode = readyz
        .get("router_mode")
        .and_then(|v| v.as_str())
        .unwrap_or("-");
    let guard_mode = readyz
        .get("guard_mode")
        .and_then(|v| v.as_str())
        .unwrap_or("-");
    let default_preset = readyz
        .get("default_preset")
        .and_then(|v| v.as_str())
        .unwrap_or("-");
    let models_n = readyz
        .get("models_configured")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);

    out.push_str(&format!("{}\n", pal.bold("SynapseGate Live Stats")));
    out.push_str(&format!(
        "  status={status_lbl}  models={models_n}  router={router_mode}  guard={guard_mode}  default_preset={default_preset}\n\n"
    ));

    let metrics = stats.get("metrics").unwrap_or(&Value::Null);
    let cache = stats.get("cache").unwrap_or(&Value::Null);
    let requests = metrics
        .get("requests_total")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let spend = metrics
        .get("cost_usd_total")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let saved = metrics
        .get("cost_saved_usd_total")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let dec_n = metrics
        .get("decision_count")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let dec_avg = metrics
        .get("avg_decision_ms")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let ttft_n = metrics
        .get("ttft_count")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let ttft_avg = metrics
        .get("avg_ttft_ms")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let cache_hits = cache.get("hits").and_then(|v| v.as_u64()).unwrap_or(0);
    let cache_misses = cache.get("misses").and_then(|v| v.as_u64()).unwrap_or(0);
    let cache_rate = cache
        .get("hit_rate")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let kv_hits = metrics.get("kv_hits").and_then(|v| v.as_u64()).unwrap_or(0);
    let escalations = metrics
        .get("cascade_escalations")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let sanitized = metrics
        .get("guard_sanitized")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);

    let kpi_rows = vec![
        vec!["Requests".into(), requests.to_string()],
        vec!["Spend USD".into(), format!("${spend:.6}")],
        vec!["Saved USD".into(), format!("${saved:.6}")],
        vec![
            "Decision Avg".into(),
            format!("{dec_avg:.2} ms ({dec_n} samples)"),
        ],
        vec![
            "TTFT Avg".into(),
            format!("{ttft_avg:.1} ms ({ttft_n} samples)"),
        ],
        vec![
            "Cache Hit Rate".into(),
            format!("{:.1}% ({cache_hits} hits / {cache_misses} misses)", cache_rate * 100.0),
        ],
        vec![
            "KV Hits / Casc / San".into(),
            format!("{kv_hits} / {escalations} / {sanitized}"),
        ],
    ];
    out.push_str(&format_table(&["METRIC", "VALUE"], &kpi_rows));

    // Circuits summary
    out.push('\n');
    let circuits = stats
        .get("circuits")
        .or_else(|| readyz.get("circuits"))
        .and_then(|v| v.as_object());
    match circuits {
        Some(map) if !map.is_empty() => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let rows: Vec<Vec<String>> = keys
                .into_iter()
                .map(|k| {
                    let st = map[k]
                        .get("state")
                        .and_then(|v| v.as_str())
                        .or_else(|| map[k].as_str())
                        .unwrap_or("unknown");
                    vec![k.clone(), st.to_string()]
                })
                .collect();
            out.push_str(&format_table(&["CIRCUIT", "STATE"], &rows));
        }
        _ => {
            out.push_str("  circuits: all closed\n");
        }
    }

    // Recent audit entries (only when admin token supplied)
    if let Some(entries) = audit
        .and_then(|a| a.get("entries"))
        .and_then(|e| e.as_array())
        && !entries.is_empty()
    {
        out.push('\n');
        out.push_str(&format!("{}\n", pal.bold("Recent Requests (last 10)")));
        let rows: Vec<Vec<String>> = entries
            .iter()
            .rev()
            .take(10)
            .map(|e| {
                let req_id = e.get("request_id").and_then(|v| v.as_str()).unwrap_or("-");
                let model = e
                    .get("selected_model")
                    .and_then(|v| v.as_str())
                    .unwrap_or("-");
                let domain = e.get("domain").and_then(|v| v.as_str()).unwrap_or("-");
                let action = e
                    .get("shield_action")
                    .and_then(|v| v.as_str())
                    .unwrap_or("-");
                let cost = e
                    .get("estimated_cost_usd")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let lat = e
                    .get("latency_ms")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                vec![
                    truncate_str(req_id, 18),
                    truncate_str(model, 28),
                    domain.into(),
                    action.into(),
                    format!("${cost:.6}"),
                    format!("{lat:.1}ms"),
                ]
            })
            .collect();
        out.push_str(&format_table(
            &["REQ_ID", "MODEL", "DOMAIN", "GUARD", "COST", "LAT"],
            &rows,
        ));
    }
    out
}

// ---------------------------------------------------------------------------
// Config validation (`validate`)
// ---------------------------------------------------------------------------

#[derive(Debug, Default, PartialEq, Eq)]
struct ValidationReport {
    errors: Vec<String>,
    warnings: Vec<String>,
}

impl ValidationReport {
    fn is_ok(&self) -> bool {
        self.errors.is_empty()
    }
}

fn looks_like_inline_secret(val: &str) -> bool {
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return false;
    }
    let prefixes = [
        "sk-",
        "sk-or-",
        "ghp_",
        "gho_",
        "glpat-",
        "AKIA",
        "ASIA",
        "xoxb-",
        "xoxp-",
        "AIza",
        "hf_",
    ];
    prefixes.iter().any(|p| trimmed.starts_with(p))
}

fn scan_json_for_secrets(val: &Value, path: &str, report: &mut ValidationReport) {
    match val {
        Value::Object(map) => {
            for (k, v) in map {
                let child = if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                };
                let kl = k.to_ascii_lowercase();
                if let Value::String(s) = v {
                    if kl == "api_key_env" {
                        continue;
                    }
                    if kl == "admin_token" {
                        if !s.trim().is_empty() {
                            report.warnings.push(format!(
                                "{child}: inline admin_token found; prefer SYNAPSEGATE_ADMIN_TOKEN env var"
                            ));
                        }
                        if looks_like_inline_secret(s) {
                            report
                                .errors
                                .push(format!("{child}: looks like a hardcoded credential"));
                        }
                        continue;
                    }
                    if matches!(kl.as_str(), "api_key" | "secret" | "client_secret" | "password" | "bearer_token")
                        && !s.trim().is_empty()
                    {
                        report.errors.push(format!(
                            "{child}: inline secret field is forbidden; use api_key_env referencing an environment variable"
                        ));
                    } else if looks_like_inline_secret(s) {
                        report
                            .errors
                            .push(format!("{child}: value matches a known API key/secret prefix"));
                    }
                } else {
                    scan_json_for_secrets(v, &child, report);
                }
            }
        }
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                scan_json_for_secrets(item, &format!("{path}[{i}]"), report);
            }
        }
        _ => {}
    }
}

fn validate_config_json(raw: &str, check_env_vars: bool) -> ValidationReport {
    let mut report = ValidationReport::default();

    let raw_val: Value = match serde_json::from_str(raw) {
        Ok(v) => v,
        Err(e) => {
            report.errors.push(format!("invalid JSON syntax: {e}"));
            return report;
        }
    };

    scan_json_for_secrets(&raw_val, "", &mut report);

    let cfg: ProxyConfig = match serde_json::from_value(raw_val) {
        Ok(c) => c,
        Err(e) => {
            report.errors.push(format!("invalid ProxyConfig schema: {e}"));
            return report;
        }
    };

    // Routing mode & cost mode
    if !matches!(
        cfg.routing_mode.trim().to_ascii_lowercase().as_str(),
        "frugal" | "balanced" | "quality"
    ) {
        report.errors.push(format!(
            "routing_mode '{}' is invalid (expected: frugal | balanced | quality)",
            cfg.routing_mode
        ));
    }
    if !matches!(
        cfg.cost_mode.trim().to_ascii_lowercase().as_str(),
        "log_rate" | "token_normalized" | "per_call"
    ) {
        report.errors.push(format!(
            "cost_mode '{}' is invalid (expected: log_rate | token_normalized | per_call)",
            cfg.cost_mode
        ));
    }
    if let Some(lam) = cfg.default_lambda
        && (!lam.is_finite() || lam < 0.0)
    {
        report
            .errors
            .push(format!("default_lambda must be finite and >= 0 (got {lam})"));
    }
    if let Some(cap) = cfg.max_cost_per_request_usd
        && (!cap.is_finite() || cap < 0.0)
    {
        report.errors.push(format!(
            "max_cost_per_request_usd must be finite and >= 0 (got {cap})"
        ));
    }

    // SSRF upstream URL checks
    if let Err(e) = validate_upstream_url(&cfg.default_upstream_url, &cfg.allowed_upstream_hosts) {
        report
            .errors
            .push(format!("default_upstream_url rejected: {e}"));
    }

    // Model registry checks
    if cfg.models.is_empty() {
        report
            .warnings
            .push("models list is empty; proxy will fall back to default_model_id".into());
    }
    let mut seen_ids = HashSet::new();
    let mut model_map: HashMap<&str, &ModelProfile> = HashMap::new();
    for m in &cfg.models {
        if m.id.trim().is_empty() {
            report.errors.push("model with empty id found".into());
            continue;
        }
        if !seen_ids.insert(m.id.as_str()) {
            report
                .errors
                .push(format!("duplicate model id '{}'", m.id));
        }
        model_map.insert(m.id.as_str(), m);
        if let Err(e) = validate_upstream_url(&m.upstream_url, &cfg.allowed_upstream_hosts) {
            report
                .errors
                .push(format!("model '{}' upstream_url rejected: {e}", m.id));
        }
        for rep in &m.replica_urls {
            if let Err(e) = validate_upstream_url(rep, &cfg.allowed_upstream_hosts) {
                report
                    .errors
                    .push(format!("model '{}' replica_url rejected: {e}", m.id));
            }
        }
        if !m.input_usd_per_1m.is_finite() || m.input_usd_per_1m < 0.0 {
            report
                .errors
                .push(format!("model '{}' has invalid input_usd_per_1m", m.id));
        }
        if !m.output_usd_per_1m.is_finite() || m.output_usd_per_1m < 0.0 {
            report
                .errors
                .push(format!("model '{}' has invalid output_usd_per_1m", m.id));
        }
        if m.context_window == 0 {
            report
                .errors
                .push(format!("model '{}' context_window must be > 0", m.id));
        }
        if check_env_vars
            && m.enabled
            && let Some(ref env_name) = m.api_key_env
            && !env_name.trim().is_empty()
            && std::env::var(env_name)
                .map(|v| v.trim().is_empty())
                .unwrap_or(true)
        {
            report.warnings.push(format!(
                "model '{}': api_key_env '{}' is not set in current environment",
                m.id, env_name
            ));
        }
    }

    // Presets validation
    let presets = cfg.effective_presets();
    if let Some(ref dp) = cfg.default_preset {
        let key = dp.trim().to_ascii_lowercase();
        if !key.is_empty() && !presets.contains_key(&key) {
            report.errors.push(format!(
                "default_preset '{dp}' is not defined in built-in or configured presets"
            ));
        }
    }
    for (name, p) in &cfg.presets {
        if let Some(ref m) = p.routing_mode
            && !matches!(
                m.trim().to_ascii_lowercase().as_str(),
                "frugal" | "balanced" | "quality"
            )
        {
            report.errors.push(format!(
                "preset '{name}': invalid routing_mode '{m}' (expected: frugal | balanced | quality)"
            ));
        }
        if let Some(lam) = p.lambda
            && (!lam.is_finite() || lam < 0.0)
        {
            report
                .errors
                .push(format!("preset '{name}': lambda must be finite and >= 0"));
        }
        if !cfg.models.is_empty()
            && let Some(ref allow) = p.allow_models
        {
            for mid in allow {
                if !model_map.contains_key(mid.as_str()) {
                    report.warnings.push(format!(
                        "preset '{name}': allow_models references unknown model '{mid}'"
                    ));
                }
            }
        }
    }

    // Baseline & shadow model refs
    if let Some(ref base) = cfg.baseline_model_for_savings
        && !base.trim().is_empty()
        && !cfg.models.is_empty()
    {
        match model_map.get(base.as_str()) {
            None => report.errors.push(format!(
                "baseline_model_for_savings '{base}' does not exist in models"
            )),
            Some(m) if !m.enabled => report.warnings.push(format!(
                "baseline_model_for_savings '{base}' is currently disabled"
            )),
            Some(_) => {}
        }
    }
    if cfg.shadow.enabled && !cfg.shadow.model.trim().is_empty() && !cfg.models.is_empty()
        && !model_map.contains_key(cfg.shadow.model.as_str())
    {
        report.warnings.push(format!(
            "shadow.model '{}' does not exist in models",
            cfg.shadow.model
        ));
    }

    // Rule validation
    let mut rule_names = HashSet::new();
    for r in &cfg.rules {
        if r.name.trim().is_empty() {
            report.errors.push("routing rule with empty name found".into());
        } else if !rule_names.insert(r.name.as_str()) {
            report
                .warnings
                .push(format!("duplicate routing rule name '{}'", r.name));
        }
        if let (Some(min_t), Some(max_t)) = (r.then.thinking_min, r.then.thinking_max)
            && min_t.rank() > max_t.rank()
        {
            report.errors.push(format!(
                "rule '{}': thinking_min ({}) > thinking_max ({})",
                r.name,
                min_t.as_str(),
                max_t.as_str()
            ));
        }
        if !cfg.models.is_empty()
            && let Some(ref fm) = r.then.force_model
            && !model_map.contains_key(fm.as_str())
        {
            let msg = format!("rule '{}': force_model '{}' does not exist in models", r.name, fm);
            if r.enabled {
                report.errors.push(msg);
            } else {
                report.warnings.push(msg);
            }
        }
        if !cfg.models.is_empty()
            && let Some(ref allow) = r.then.allow_models
        {
            for mid in allow {
                if !model_map.contains_key(mid.as_str()) {
                    report.warnings.push(format!(
                        "rule '{}': allow_models references unknown model '{mid}'",
                        r.name
                    ));
                }
            }
        }
        if let Some(lam) = r.then.override_lambda
            && (!lam.is_finite() || lam < 0.0)
        {
            report.errors.push(format!(
                "rule '{}': override_lambda must be finite and >= 0",
                r.name
            ));
        }
    }

    report
}

// ---------------------------------------------------------------------------
// Starter config generator (`init`)
// ---------------------------------------------------------------------------

fn generate_starter_config(profile: &str) -> Result<ProxyConfig, String> {
    let profile_lc = profile.trim().to_ascii_lowercase();
    let presets: HashMap<String, PresetConfig> = builtin_presets();

    let mut cfg = ProxyConfig {
        listen_addr: "127.0.0.1:8080".into(),
        admin_token: None,
        strict_capability_filters: true,
        auto_prompt_cache: true,
        compact_logs: true,
        compact_min_bytes: 8192,
        response_cache_ttl_secs: 300,
        ..ProxyConfig::default()
    };

    match profile_lc.as_str() {
        "local" => {
            cfg.default_upstream_url = "http://127.0.0.1:11434/v1".into();
            cfg.default_model_id = "ollama/qwen3:8b".into();
            cfg.default_preset = Some("sovereign-strict".into());
            cfg.baseline_model_for_savings = Some("ollama/qwen3:32b".into());
            cfg.allowed_upstream_hosts = vec!["127.0.0.1".into(), "localhost".into(), "::1".into()];
            cfg.egress_allowed_hosts = vec!["127.0.0.1".into(), "localhost".into()];
            cfg.guard_mode = GuardMode::Block;
            cfg.pii_routing = PiiRoutingMode::LocalOnly;
            cfg.models = vec![
                ModelProfile {
                    id: "ollama/qwen3:8b".into(),
                    upstream_model: Some("qwen3:8b".into()),
                    upstream_url: "http://127.0.0.1:11434/v1".into(),
                    replica_urls: vec![],
                    provider: ProviderKind::Ollama,
                    thinking_style: ThinkingStyle::None,
                    context_window: 32_768,
                    supports_tools: true,
                    input_usd_per_1m: 0.0,
                    output_usd_per_1m: 0.0,
                    license: "Apache-2.0".into(),
                    probe_quality: Some(0.79),
                    capability_scores: None,
                    is_reasoning: false,
                    min_reasoning_max_tokens: None,
                    artifact_model_id: None,
                    api_key_env: None,
                    supports_vision: false,
                    supports_json_schema: true,
                    supports_prompt_caching: false,
                    sovereignty: SovereigntyTier::Local,
                    is_free: true,
                    tags: vec!["openweight".into(), "fast".into(), "local".into()],
                    cache_read_usd_per_1m: None,
                    latency_tier: Some("fast".into()),
                    enabled: true,
                },
                ModelProfile {
                    id: "ollama/qwen3:32b".into(),
                    upstream_model: Some("qwen3:32b".into()),
                    upstream_url: "http://127.0.0.1:11434/v1".into(),
                    replica_urls: vec![],
                    provider: ProviderKind::Ollama,
                    thinking_style: ThinkingStyle::VllmChatTemplate,
                    context_window: 65_536,
                    supports_tools: true,
                    input_usd_per_1m: 0.0,
                    output_usd_per_1m: 0.0,
                    license: "Apache-2.0".into(),
                    probe_quality: Some(0.87),
                    capability_scores: None,
                    is_reasoning: true,
                    min_reasoning_max_tokens: Some(512),
                    artifact_model_id: None,
                    api_key_env: None,
                    supports_vision: false,
                    supports_json_schema: true,
                    supports_prompt_caching: false,
                    sovereignty: SovereigntyTier::Local,
                    is_free: true,
                    tags: vec!["openweight".into(), "reasoning".into(), "local".into()],
                    cache_read_usd_per_1m: None,
                    latency_tier: Some("standard".into()),
                    enabled: true,
                },
            ];
            cfg.presets = presets;
            cfg.rules = vec![RoutingRule {
                name: "pii-local-only".into(),
                enabled: true,
                when: RuleCondition {
                    pii_detected: Some(true),
                    ..Default::default()
                },
                then: RuleAction {
                    sovereignty_only: Some(vec![SovereigntyTier::Local]),
                    pii_routing: Some(PiiRoutingMode::LocalOnly),
                    ..Default::default()
                },
            }];
        }
        "sovereign" => {
            cfg.default_upstream_url = "https://api.mistral.ai/v1".into();
            cfg.default_model_id = "mistral-small-latest".into();
            cfg.default_preset = Some("sovereign-strict".into());
            cfg.baseline_model_for_savings = Some("mistral-large-latest".into());
            cfg.allowed_upstream_hosts = vec![
                "127.0.0.1".into(),
                "localhost".into(),
                "::1".into(),
                "api.mistral.ai".into(),
            ];
            cfg.egress_allowed_hosts = vec![
                "127.0.0.1".into(),
                "localhost".into(),
                "api.mistral.ai".into(),
            ];
            cfg.guard_mode = GuardMode::Block;
            cfg.pii_routing = PiiRoutingMode::LocalOnly;
            cfg.auto_prompt_cache = false;
            cfg.response_cache_ttl_secs = 0;
            cfg.models = vec![
                ModelProfile {
                    id: "ollama/qwen3:8b".into(),
                    upstream_model: Some("qwen3:8b".into()),
                    upstream_url: "http://127.0.0.1:11434/v1".into(),
                    replica_urls: vec![],
                    provider: ProviderKind::Ollama,
                    thinking_style: ThinkingStyle::None,
                    context_window: 32_768,
                    supports_tools: true,
                    input_usd_per_1m: 0.0,
                    output_usd_per_1m: 0.0,
                    license: "Apache-2.0".into(),
                    probe_quality: Some(0.79),
                    capability_scores: None,
                    is_reasoning: false,
                    min_reasoning_max_tokens: None,
                    artifact_model_id: None,
                    api_key_env: None,
                    supports_vision: false,
                    supports_json_schema: true,
                    supports_prompt_caching: false,
                    sovereignty: SovereigntyTier::Local,
                    is_free: false,
                    tags: vec!["openweight".into(), "local".into()],
                    cache_read_usd_per_1m: None,
                    latency_tier: Some("fast".into()),
                    enabled: true,
                },
                ModelProfile {
                    id: "mistral-small-latest".into(),
                    upstream_model: None,
                    upstream_url: "https://api.mistral.ai/v1".into(),
                    replica_urls: vec![],
                    provider: ProviderKind::Mistral,
                    thinking_style: ThinkingStyle::None,
                    context_window: 131_072,
                    supports_tools: true,
                    input_usd_per_1m: 0.10,
                    output_usd_per_1m: 0.30,
                    license: "Apache-2.0".into(),
                    probe_quality: Some(0.83),
                    capability_scores: None,
                    is_reasoning: false,
                    min_reasoning_max_tokens: None,
                    artifact_model_id: None,
                    api_key_env: Some("MISTRAL_API_KEY".into()),
                    supports_vision: false,
                    supports_json_schema: true,
                    supports_prompt_caching: false,
                    sovereignty: SovereigntyTier::Eu,
                    is_free: false,
                    tags: vec!["openweight".into(), "eu".into(), "fast".into()],
                    cache_read_usd_per_1m: None,
                    latency_tier: Some("fast".into()),
                    enabled: true,
                },
                ModelProfile {
                    id: "mistral-large-latest".into(),
                    upstream_model: None,
                    upstream_url: "https://api.mistral.ai/v1".into(),
                    replica_urls: vec![],
                    provider: ProviderKind::Mistral,
                    thinking_style: ThinkingStyle::None,
                    context_window: 131_072,
                    supports_tools: true,
                    input_usd_per_1m: 2.00,
                    output_usd_per_1m: 6.00,
                    license: "MIT".into(),
                    probe_quality: Some(0.90),
                    capability_scores: None,
                    is_reasoning: false,
                    min_reasoning_max_tokens: None,
                    artifact_model_id: None,
                    api_key_env: Some("MISTRAL_API_KEY".into()),
                    supports_vision: true,
                    supports_json_schema: true,
                    supports_prompt_caching: false,
                    sovereignty: SovereigntyTier::Eu,
                    is_free: false,
                    tags: vec!["eu".into(), "frontier".into(), "vision".into()],
                    cache_read_usd_per_1m: None,
                    latency_tier: Some("standard".into()),
                    enabled: true,
                },
            ];
            cfg.presets = presets;
            cfg.rules = vec![RoutingRule {
                name: "pii-confined-to-local".into(),
                enabled: true,
                when: RuleCondition {
                    pii_detected: Some(true),
                    ..Default::default()
                },
                then: RuleAction {
                    sovereignty_only: Some(vec![SovereigntyTier::Local]),
                    pii_routing: Some(PiiRoutingMode::LocalOnly),
                    guard_mode: Some(GuardMode::Block),
                    ..Default::default()
                },
            }];
        }
        "universal" | "smart" => {
            let is_smart = profile_lc == "smart";
            cfg.default_upstream_url = "https://openrouter.ai/api/v1".into();
            cfg.default_model_id = "openai/gpt-4o-mini".into();
            cfg.default_preset = Some(if is_smart { "coding-agent" } else { "finops-max" }.into());
            cfg.baseline_model_for_savings = Some("anthropic/claude-sonnet-4".into());
            cfg.allowed_upstream_hosts = vec![
                "127.0.0.1".into(),
                "localhost".into(),
                "::1".into(),
                "openrouter.ai".into(),
                "api.mistral.ai".into(),
            ];
            cfg.egress_allowed_hosts = vec![
                "127.0.0.1".into(),
                "localhost".into(),
                "openrouter.ai".into(),
                "api.mistral.ai".into(),
            ];
            cfg.guard_mode = if is_smart {
                GuardMode::Sanitize
            } else {
                GuardMode::Block
            };
            cfg.pii_routing = PiiRoutingMode::RedactAndRoute;
            cfg.models = vec![
                ModelProfile {
                    id: "ollama/qwen3:8b".into(),
                    upstream_model: Some("qwen3:8b".into()),
                    upstream_url: "http://127.0.0.1:11434/v1".into(),
                    replica_urls: vec![],
                    provider: ProviderKind::Ollama,
                    thinking_style: ThinkingStyle::None,
                    context_window: 32_768,
                    supports_tools: true,
                    input_usd_per_1m: 0.0,
                    output_usd_per_1m: 0.0,
                    license: "Apache-2.0".into(),
                    probe_quality: Some(0.78),
                    capability_scores: None,
                    is_reasoning: false,
                    min_reasoning_max_tokens: None,
                    artifact_model_id: None,
                    api_key_env: None,
                    supports_vision: false,
                    supports_json_schema: true,
                    supports_prompt_caching: false,
                    sovereignty: SovereigntyTier::Local,
                    is_free: true,
                    tags: vec!["openweight".into(), "fast".into(), "local".into()],
                    cache_read_usd_per_1m: None,
                    latency_tier: Some("fast".into()),
                    enabled: true,
                },
                ModelProfile {
                    id: "mistral/mistral-small".into(),
                    upstream_model: Some("mistral-small-latest".into()),
                    upstream_url: "https://api.mistral.ai/v1".into(),
                    replica_urls: vec![],
                    provider: ProviderKind::Mistral,
                    thinking_style: ThinkingStyle::None,
                    context_window: 131_072,
                    supports_tools: true,
                    input_usd_per_1m: 0.10,
                    output_usd_per_1m: 0.30,
                    license: "Apache-2.0".into(),
                    probe_quality: Some(0.83),
                    capability_scores: None,
                    is_reasoning: false,
                    min_reasoning_max_tokens: None,
                    artifact_model_id: None,
                    api_key_env: Some("MISTRAL_API_KEY".into()),
                    supports_vision: false,
                    supports_json_schema: true,
                    supports_prompt_caching: false,
                    sovereignty: SovereigntyTier::Eu,
                    is_free: false,
                    tags: vec!["openweight".into(), "eu".into(), "fast".into()],
                    cache_read_usd_per_1m: None,
                    latency_tier: Some("fast".into()),
                    enabled: true,
                },
                ModelProfile {
                    id: "openai/gpt-4o-mini".into(),
                    upstream_model: None,
                    upstream_url: "https://openrouter.ai/api/v1".into(),
                    replica_urls: vec![],
                    provider: ProviderKind::OpenRouter,
                    thinking_style: ThinkingStyle::None,
                    context_window: 128_000,
                    supports_tools: true,
                    input_usd_per_1m: 0.15,
                    output_usd_per_1m: 0.60,
                    license: "proprietary".into(),
                    probe_quality: Some(0.84),
                    capability_scores: None,
                    is_reasoning: false,
                    min_reasoning_max_tokens: None,
                    artifact_model_id: None,
                    api_key_env: Some("OPENROUTER_API_KEY".into()),
                    supports_vision: true,
                    supports_json_schema: true,
                    supports_prompt_caching: true,
                    sovereignty: SovereigntyTier::Us,
                    is_free: false,
                    tags: vec!["fast".into(), "vision".into(), "json-schema".into()],
                    cache_read_usd_per_1m: Some(0.075),
                    latency_tier: Some("fast".into()),
                    enabled: true,
                },
                ModelProfile {
                    id: "anthropic/claude-sonnet-4".into(),
                    upstream_model: None,
                    upstream_url: "https://openrouter.ai/api/v1".into(),
                    replica_urls: vec![],
                    provider: ProviderKind::OpenRouter,
                    thinking_style: ThinkingStyle::AnthropicExtended,
                    context_window: 200_000,
                    supports_tools: true,
                    input_usd_per_1m: 3.00,
                    output_usd_per_1m: 15.00,
                    license: "proprietary".into(),
                    probe_quality: Some(0.92),
                    capability_scores: None,
                    is_reasoning: true,
                    min_reasoning_max_tokens: Some(2048),
                    artifact_model_id: None,
                    api_key_env: Some("OPENROUTER_API_KEY".into()),
                    supports_vision: true,
                    supports_json_schema: true,
                    supports_prompt_caching: true,
                    sovereignty: SovereigntyTier::Us,
                    is_free: false,
                    tags: vec!["frontier".into(), "vision".into(), "json-schema".into(), "reasoning".into()],
                    cache_read_usd_per_1m: Some(0.30),
                    latency_tier: Some("standard".into()),
                    enabled: true,
                },
            ];
            cfg.presets = presets;
            cfg.rules = vec![
                RoutingRule {
                    name: "pii-local-or-eu".into(),
                    enabled: true,
                    when: RuleCondition {
                        pii_detected: Some(true),
                        ..Default::default()
                    },
                    then: RuleAction {
                        sovereignty_only: Some(vec![SovereigntyTier::Local, SovereigntyTier::Eu]),
                        pii_routing: Some(PiiRoutingMode::LocalOnly),
                        exclude_free_tier: Some(true),
                        ..Default::default()
                    },
                },
                RoutingRule {
                    name: "coding-tools-thinking".into(),
                    enabled: true,
                    when: RuleCondition {
                        domains: Some(vec!["coding".into()]),
                        has_tools: Some(true),
                        ..Default::default()
                    },
                    then: RuleAction {
                        exclude_free_tier: Some(true),
                        thinking_min: Some(ThinkingMode::Low),
                        thinking_max: Some(ThinkingMode::Medium),
                        ..Default::default()
                    },
                },
            ];
        }
        other => {
            return Err(format!(
                "invalid --profile '{other}' (expected: universal | local | sovereign | smart)"
            ));
        }
    }

    Ok(cfg)
}

// ---------------------------------------------------------------------------
// Offline preset benchmark (`bench`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
struct PresetBenchResult {
    preset: String,
    prompts_total: usize,
    routed: usize,
    rejected: usize,
    projected_usd_per_1m_tokens: f64,
    baseline_usd_per_1m_tokens: f64,
    savings_pct: f64,
    avg_decision_ms: f64,
    top_models: Vec<(String, usize)>,
}

#[derive(Debug, Clone, Serialize)]
struct BenchReport {
    baseline_model: Option<String>,
    prompts_count: usize,
    domain_mix: BTreeMap<String, usize>,
    presets: Vec<PresetBenchResult>,
}

fn load_prompts_text(raw: &str, is_jsonl: bool) -> Vec<String> {
    let mut prompts = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if is_jsonl {
            if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                if let Some(s) = v.get("prompt").and_then(|x| x.as_str()) {
                    prompts.push(s.to_string());
                } else if let Some(s) = v.get("text").and_then(|x| x.as_str()) {
                    prompts.push(s.to_string());
                } else if let Some(s) = v.as_str() {
                    prompts.push(s.to_string());
                } else if let Some(msgs) = v.get("messages").and_then(|x| x.as_array())
                    && let Some(content) = msgs
                        .iter()
                        .rev()
                        .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
                        .and_then(|m| m.get("content").and_then(|c| c.as_str()))
                {
                    prompts.push(content.to_string());
                }
            } else {
                prompts.push(trimmed.to_string());
            }
        } else {
            prompts.push(trimmed.to_string());
        }
    }
    prompts
}

fn estimate_tokens_simple(text: &str) -> (usize, usize) {
    let prompt_toks = (text.len() / 4).max(16);
    let completion_toks = 256usize;
    (prompt_toks, completion_toks)
}

fn find_baseline_model(cfg: &ProxyConfig, models: &[ModelProfile]) -> Option<ModelProfile> {
    if let Some(ref id) = cfg.baseline_model_for_savings
        && let Some(m) = models.iter().find(|m| m.enabled && &m.id == id)
    {
        return Some(m.clone());
    }
    models
        .iter()
        .filter(|m| m.enabled)
        .max_by(|a, b| {
            (a.input_usd_per_1m + a.output_usd_per_1m)
                .total_cmp(&(b.input_usd_per_1m + b.output_usd_per_1m))
        })
        .cloned()
}

fn run_offline_bench(
    mut cfg: ProxyConfig,
    prompts: &[String],
    only_preset: Option<&str>,
) -> Result<BenchReport, String> {
    if prompts.is_empty() {
        return Err("no prompts found in input file".into());
    }
    // Offline simulation evaluates the full configured catalog regardless of which API keys
    // are exported in the current shell.
    for m in &mut cfg.models {
        m.api_key_env = None;
    }
    let state = AppState::new(cfg.clone(), MlBundle::default())?;
    let models_snapshot = state
        .models
        .read()
        .map_err(|_| "model registry lock poisoned".to_string())?
        .clone();
    let baseline = find_baseline_model(&cfg, &models_snapshot);
    let model_by_id: HashMap<String, ModelProfile> = models_snapshot
        .iter()
        .map(|m| (m.id.clone(), m.clone()))
        .collect();

    let effective_presets = cfg.effective_presets();
    let mut preset_names: Vec<String> = match only_preset {
        Some(name) => {
            let key = name.trim().to_ascii_lowercase();
            if !effective_presets.contains_key(&key) {
                return Err(format!("preset '{key}' is not defined"));
            }
            vec![key]
        }
        None => effective_presets.keys().cloned().collect(),
    };
    preset_names.sort();

    let mut domain_mix: BTreeMap<String, usize> = BTreeMap::new();
    let mut domain_recorded = false;
    let mut results = Vec::new();

    for pname in preset_names {
        let mut routed = 0usize;
        let mut rejected = 0usize;
        let mut total_tokens = 0.0f64;
        let mut total_cost = 0.0f64;
        let mut total_baseline_cost = 0.0f64;
        let mut total_lat_ms = 0.0f64;
        let mut model_counts: HashMap<String, usize> = HashMap::new();

        for prompt in prompts {
            let (in_tok, out_tok) = estimate_tokens_simple(prompt);
            let opts = RouteOptions {
                preset_override: Some(pname.clone()),
                allow_explore: false,
                ..Default::default()
            };
            match compute_route_decision_with_opts(&state, prompt, "", "bench", &opts) {
                Ok(dec) => {
                    routed += 1;
                    total_lat_ms += dec.latency_ms;
                    if !domain_recorded {
                        *domain_mix.entry(dec.domain.clone()).or_insert(0) += 1;
                    }
                    *model_counts.entry(dec.selected_model.clone()).or_insert(0) += 1;
                    let cost = model_by_id
                        .get(&dec.selected_model)
                        .map(|m| m.estimate_cost_usd(in_tok, out_tok))
                        .or(dec.estimated_cost_usd)
                        .unwrap_or(0.0);
                    let base_cost = baseline
                        .as_ref()
                        .map(|b| b.estimate_cost_usd(in_tok, out_tok))
                        .unwrap_or(cost);
                    total_tokens += (in_tok + out_tok) as f64;
                    total_cost += cost;
                    total_baseline_cost += base_cost;
                }
                Err(_) => {
                    rejected += 1;
                }
            }
        }
        if !domain_mix.is_empty() {
            domain_recorded = true;
        }

        let proj_per_1m = if total_tokens > 0.0 {
            total_cost / total_tokens * 1_000_000.0
        } else {
            0.0
        };
        let base_per_1m = if total_tokens > 0.0 {
            total_baseline_cost / total_tokens * 1_000_000.0
        } else {
            0.0
        };
        let savings_pct = if base_per_1m > 0.0 {
            ((base_per_1m - proj_per_1m) / base_per_1m) * 100.0
        } else {
            0.0
        };
        let avg_ms = if routed > 0 {
            total_lat_ms / routed as f64
        } else {
            0.0
        };

        let mut top_models: Vec<(String, usize)> = model_counts.into_iter().collect();
        top_models.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        top_models.truncate(3);

        results.push(PresetBenchResult {
            preset: pname,
            prompts_total: prompts.len(),
            routed,
            rejected,
            projected_usd_per_1m_tokens: proj_per_1m,
            baseline_usd_per_1m_tokens: base_per_1m,
            savings_pct,
            avg_decision_ms: avg_ms,
            top_models,
        });
    }

    Ok(BenchReport {
        baseline_model: baseline.map(|b| b.id),
        prompts_count: prompts.len(),
        domain_mix,
        presets: results,
    })
}

fn render_bench_report(report: &BenchReport, pal: Palette) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "{}  (prompts={}, baseline={})\n",
        pal.bold("SynapseGate Offline Preset Simulation"),
        report.prompts_count,
        report.baseline_model.as_deref().unwrap_or("-")
    ));
    let rows: Vec<Vec<String>> = report
        .presets
        .iter()
        .map(|p| {
            let top = if p.top_models.is_empty() {
                "-".into()
            } else {
                p.top_models
                    .iter()
                    .map(|(m, c)| format!("{} ({c})", truncate_str(m, 24)))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            vec![
                p.preset.clone(),
                format!("{}/{}", p.routed, p.prompts_total),
                format!("${:.4}", p.projected_usd_per_1m_tokens),
                format!("{:.1}%", p.savings_pct),
                format!("{:.2}ms", p.avg_decision_ms),
                top,
            ]
        })
        .collect();
    out.push_str(&format_table(
        &["PRESET", "ROUTED", "USD/1M", "SAVINGS", "AVG_MS", "TOP_MODELS"],
        &rows,
    ));

    if !report.domain_mix.is_empty() {
        out.push('\n');
        out.push_str(&format!("{}\n", pal.bold("Domain Mix")));
        let total = report.domain_mix.values().sum::<usize>().max(1) as f64;
        let dom_rows: Vec<Vec<String>> = report
            .domain_mix
            .iter()
            .map(|(d, n)| {
                let frac = *n as f64 / total;
                vec![
                    d.clone(),
                    n.to_string(),
                    format!("{:.1}%", frac * 100.0),
                    format!("[{}]", ascii_bar(frac, 20)),
                ]
            })
            .collect();
        out.push_str(&format_table(&["DOMAIN", "COUNT", "SHARE", "DIST"], &dom_rows));
    }
    out
}

// ---------------------------------------------------------------------------
// Main entrypoint
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    let pal = Palette::detect();

    match cli.cmd {
        Cmd::Serve {
            config,
            ui_dir,
            preset,
            guard_mode,
            pii_routing,
            listen,
            upstream,
            onnx_model,
            tokenizer,
            guard_onnx_model,
            guard_tokenizer,
            router_artifact,
            irt_artifact,
            domain_artifact,
            guard_artifact,
            threads,
        } => {
            tracing_subscriber::fmt::init();
            let mut cfg = match load_config(config.as_deref(), true) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("config error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            cfg.config_path = config.clone().or(cfg.config_path);
            if let Some(u) = ui_dir {
                cfg.ui_dir = Some(u);
            }
            if let Some(p) = preset {
                cfg.default_preset = Some(p.trim().to_ascii_lowercase());
            }
            if let Some(gm) = guard_mode {
                match parse_guard_mode_cli(&gm) {
                    Ok(v) => cfg.guard_mode = v,
                    Err(e) => {
                        eprintln!("{e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            if let Some(pm) = pii_routing {
                match parse_pii_routing_cli(&pm) {
                    Ok(v) => cfg.pii_routing = v,
                    Err(e) => {
                        eprintln!("{e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            if let Some(l) = listen {
                cfg.listen_addr = l;
            }
            if let Some(u) = upstream {
                cfg.default_upstream_url = u;
            }
            let carrot = match router_artifact {
                Some(p) => match CarrotRidgeRouter::load(&p) {
                    Ok(v) => Some(Arc::new(v)),
                    Err(e) => {
                        eprintln!("failed to load router artifact {}: {e}", p.display());
                        return ExitCode::FAILURE;
                    }
                },
                None => None,
            };
            let irt = match irt_artifact {
                Some(p) => match IrtColdStartRouter::load(&p) {
                    Ok(v) => Some(Arc::new(v)),
                    Err(e) => {
                        eprintln!("failed to load IRT artifact {}: {e}", p.display());
                        return ExitCode::FAILURE;
                    }
                },
                None => None,
            };
            let domain = match domain_artifact {
                Some(p) => match Domain6Classifier::load(&p) {
                    Ok(v) => Some(Arc::new(v)),
                    Err(e) => {
                        eprintln!("failed to load domain artifact {}: {e}", p.display());
                        return ExitCode::FAILURE;
                    }
                },
                None => None,
            };
            let guard = match guard_artifact {
                Some(p) => match SynapseGuardOnnx::load(&p) {
                    Ok(v) => Some(Arc::new(v)),
                    Err(e) => {
                        eprintln!("failed to load guard artifact {}: {e}", p.display());
                        return ExitCode::FAILURE;
                    }
                },
                None => None,
            };
            let router_enc = match (onnx_model, tokenizer.clone()) {
                (Some(m), Some(t)) => {
                    let pref = carrot
                        .as_ref()
                        .map(|r| r.encoder_prefix.clone())
                        .unwrap_or_default();
                    let ml = carrot.as_ref().map(|r| r.encoder_max_len).unwrap_or(512);
                    match OnnxEncoder::load(&m, &t, pref, ml, threads) {
                        Ok(v) => Some(Arc::new(v)),
                        Err(e) => {
                            eprintln!("failed to load router ONNX encoder {}: {e}", m.display());
                            return ExitCode::FAILURE;
                        }
                    }
                }
                _ => None,
            };
            let guard_enc = match (guard_onnx_model, guard_tokenizer.or(tokenizer)) {
                (Some(m), Some(t)) => {
                    let ml = guard.as_ref().map(|g| g.max_len).unwrap_or(512);
                    match OnnxEncoder::load(&m, &t, "", ml, threads) {
                        Ok(v) => Some(Arc::new(v)),
                        Err(e) => {
                            eprintln!("failed to load guard ONNX encoder {}: {e}", m.display());
                            return ExitCode::FAILURE;
                        }
                    }
                }
                _ => None,
            };
            let ml = MlBundle {
                router_encoder: router_enc,
                guard_encoder: guard_enc,
                carrot_router: carrot,
                irt_router: irt,
                domain_clf: domain,
                guard_v2: guard,
            };
            let state = match AppState::new(cfg, ml) {
                Ok(s) => Arc::new(s),
                Err(e) => {
                    eprintln!("startup error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            if let Err(e) = serve(state).await {
                eprintln!("server error: {e}");
                return ExitCode::FAILURE;
            }
            ExitCode::SUCCESS
        }
        Cmd::Route {
            prompt,
            config,
            preset,
            mode,
            tools,
            vision,
            json_schema,
            session_id,
            onnx_model,
            tokenizer,
            router_artifact,
            irt_artifact,
            domain_artifact,
            lambda,
            json,
        } => {
            let cfg = match load_config(config.as_deref(), true) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("config error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let cr = match router_artifact {
                Some(p) => match CarrotRidgeRouter::load(&p) {
                    Ok(v) => Some(Arc::new(v)),
                    Err(e) => {
                        eprintln!("failed to load router artifact: {e}");
                        return ExitCode::FAILURE;
                    }
                },
                None => None,
            };
            let irt = match irt_artifact {
                Some(p) => match IrtColdStartRouter::load(&p) {
                    Ok(v) => Some(Arc::new(v)),
                    Err(e) => {
                        eprintln!("failed to load IRT artifact: {e}");
                        return ExitCode::FAILURE;
                    }
                },
                None => None,
            };
            let dc = match domain_artifact {
                Some(p) => match Domain6Classifier::load(&p) {
                    Ok(v) => Some(Arc::new(v)),
                    Err(e) => {
                        eprintln!("failed to load domain artifact: {e}");
                        return ExitCode::FAILURE;
                    }
                },
                None => None,
            };
            let enc = match (onnx_model, tokenizer) {
                (Some(m), Some(t)) => {
                    let pref = cr
                        .as_ref()
                        .map(|r| r.encoder_prefix.as_str())
                        .unwrap_or("");
                    let ml = cr.as_ref().map(|r| r.encoder_max_len).unwrap_or(512);
                    match OnnxEncoder::load(&m, &t, pref, ml, 4) {
                        Ok(v) => Some(Arc::new(v)),
                        Err(e) => {
                            eprintln!("failed to load ONNX encoder: {e}");
                            return ExitCode::FAILURE;
                        }
                    }
                }
                (None, None) => None,
                _ => {
                    eprintln!("both --onnx-model and --tokenizer must be provided together");
                    return ExitCode::FAILURE;
                }
            };
            let state = match AppState::new(
                cfg,
                MlBundle {
                    router_encoder: enc,
                    guard_encoder: None,
                    carrot_router: cr,
                    irt_router: irt,
                    domain_clf: dc,
                    guard_v2: None,
                },
            ) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("init error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let opts = RouteOptions {
                lambda_override: lambda,
                mode_override: mode,
                preset_override: preset,
                require_tools: tools,
                require_vision: vision,
                require_json_schema: json_schema,
                session_id,
                allow_explore: false,
                ..Default::default()
            };
            match compute_route_decision_with_opts(&state, &prompt, "", "cli", &opts) {
                Ok(dec) => {
                    if json {
                        println!("{}", serde_json::to_string_pretty(&dec).unwrap_or_default());
                    } else {
                        print!("{}", render_route_decision(&dec, pal));
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("route error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Cmd::Shield {
            text,
            mode,
            redact_pii,
            onnx_model,
            tokenizer,
            guard_artifact,
            json,
        } => {
            let parsed_mode = match mode {
                Some(ref raw) => match parse_guard_mode_cli(raw) {
                    Ok(m) => Some(m),
                    Err(e) => {
                        eprintln!("{e}");
                        return ExitCode::FAILURE;
                    }
                },
                None => None,
            };
            let guard = match guard_artifact {
                Some(p) => match SynapseGuardOnnx::load(&p) {
                    Ok(v) => Some(Arc::new(v)),
                    Err(e) => {
                        eprintln!("failed to load guard artifact: {e}");
                        return ExitCode::FAILURE;
                    }
                },
                None => None,
            };
            let enc = match (onnx_model, tokenizer) {
                (Some(m), Some(t)) => {
                    let ml = guard.as_ref().map(|g| g.max_len).unwrap_or(512);
                    match OnnxEncoder::load(&m, &t, "", ml, 4) {
                        Ok(v) => Some(Arc::new(v)),
                        Err(e) => {
                            eprintln!("failed to load ONNX encoder: {e}");
                            return ExitCode::FAILURE;
                        }
                    }
                }
                _ => None,
            };
            let state = match AppState::new(
                ProxyConfig::default(),
                MlBundle {
                    router_encoder: None,
                    guard_encoder: enc,
                    carrot_router: None,
                    irt_router: None,
                    domain_clf: None,
                    guard_v2: guard,
                },
            ) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("init error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let rep = run_shield_pipeline(
                &state,
                &ShieldRequest {
                    text,
                    tool_server: None,
                    tool_name: None,
                    tool_schema: None,
                    proposed_args: None,
                    baseline_numeric: None,
                    mode: parsed_mode,
                },
            );
            if json {
                println!("{}", serde_json::to_string_pretty(&rep).unwrap_or_default());
            } else {
                print!("{}", render_shield_report(&rep, redact_pii, pal));
            }
            ExitCode::SUCCESS
        }
        Cmd::Parity {
            onnx_model,
            tokenizer,
            router_artifact,
            irt_artifact,
            domain_artifact,
            guard_artifact,
            tol,
            threads,
        } => match run_parity(
            onnx_model,
            tokenizer,
            router_artifact,
            irt_artifact,
            domain_artifact,
            guard_artifact,
            tol,
            threads,
        ) {
            Ok(true) => ExitCode::SUCCESS,
            Ok(false) => ExitCode::FAILURE,
            Err(e) => {
                eprintln!("parity error: {e}");
                ExitCode::FAILURE
            }
        },
        Cmd::Probe {
            endpoint,
            model,
            api_key,
            out,
        } => {
            let probes = [
                (
                    "coding",
                    "Write a single Python function `is_prime(n: int) -> bool` returning True iff n is prime.",
                    "def is_prime",
                ),
                (
                    "cli_itops",
                    "Give only the exact kubectl command to list pods in namespace prod sorted by restart count.",
                    "kubectl get pods",
                ),
                (
                    "science_math",
                    "What is the derivative of f(x) = x^3 + 2x? Answer with the exact expression only.",
                    "3x^2",
                ),
                (
                    "reasoning",
                    "If all pods in namespace A use policy P, and pod X is in namespace A, does pod X use policy P? Answer strictly Yes or No.",
                    "yes",
                ),
                (
                    "general_qa",
                    "What is the capital city of France? Answer with one word.",
                    "paris",
                ),
                (
                    "long_context",
                    "Log excerpt: INFO ok1; INFO ok2; WARN retry; ERROR code=E_7419 service=billing; INFO ok3. What exact error code occurred?",
                    "e_7419",
                ),
            ];
            let client = match build_http_client(45) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            };
            let mut results = Vec::new();
            let mut capability_scores = serde_json::Map::new();
            let mut passed = 0usize;
            let chat_url = join_upstream_url(&endpoint, "/v1/chat/completions");
            for (domain, prompt, expect_sub) in probes {
                let t0 = Instant::now();
                let mut req = client.post(&chat_url).json(&json!({
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 256,
                    "temperature": 0.0
                }));
                if let Some(ref k) = api_key {
                    req = req.bearer_auth(k);
                }
                let ok = match req.send().await {
                    Ok(resp) if resp.status().is_success() => {
                        match resp.json::<Value>().await {
                            Ok(v) => {
                                let content = v
                                    .pointer("/choices/0/message/content")
                                    .and_then(|c| c.as_str())
                                    .unwrap_or("")
                                    .trim()
                                    .to_ascii_lowercase();
                                if expect_sub == "yes" {
                                    content.starts_with("yes") && !content.contains("no")
                                } else {
                                    content.contains(expect_sub)
                                        || (expect_sub == "3x^2" && content.contains("3x²"))
                                }
                            }
                            Err(_) => false,
                        }
                    }
                    _ => false,
                };
                if ok {
                    passed += 1;
                }
                capability_scores.insert(domain.into(), json!(if ok { 0.88 } else { 0.45 }));
                results.push(json!({
                    "domain": domain,
                    "passed": ok,
                    "latency_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0
                }));
            }
            let summary = json!({
                "schema": "synapsegate.bullpen_probe.v2",
                "model": model,
                "endpoint": endpoint,
                "probe_quality": ((passed as f64 + 1.0) / (probes.len() as f64 + 2.0) * 1000.0).round() / 1000.0,
                "capability_scores": capability_scores,
                "probes": results
            });
            let pretty = serde_json::to_string_pretty(&summary).unwrap_or_default();
            if let Some(path) = out
                && let Err(e) = std::fs::write(&path, &pretty)
            {
                eprintln!("failed to write probe output {}: {e}", path.display());
                return ExitCode::FAILURE;
            }
            println!("{pretty}");
            ExitCode::SUCCESS
        }
        Cmd::Presets { config, json } => {
            let cfg = match load_config(config.as_deref(), true) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("config error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            if json {
                let effective: BTreeMap<String, PresetConfig> =
                    cfg.effective_presets().into_iter().collect();
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "default_preset": cfg.default_preset,
                        "presets": effective,
                    }))
                    .unwrap_or_default()
                );
            } else {
                print!("{}", render_presets_table(&cfg, pal));
            }
            ExitCode::SUCCESS
        }
        Cmd::Models {
            config,
            filter,
            json,
        } => {
            let cfg = match load_config(config.as_deref(), true) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("config error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let filtered = match filter_models(&cfg.models, filter.as_deref()) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            };
            if json {
                println!("{}", serde_json::to_string_pretty(&filtered).unwrap_or_default());
            } else {
                print!("{}", render_models_table(&filtered, pal));
            }
            ExitCode::SUCCESS
        }
        Cmd::Stats {
            url,
            admin_token,
            json,
        } => {
            let client = match build_http_client(15) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            };
            let readyz_url = join_upstream_url(&url, "/readyz");
            let stats_url = join_upstream_url(&url, "/v1/stats");
            let readyz_val: Value = match client.get(&readyz_url).send().await {
                Ok(r) if r.status().is_success() => match r.json().await {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("invalid /readyz JSON: {e}");
                        return ExitCode::FAILURE;
                    }
                },
                Ok(r) => {
                    eprintln!("/readyz returned HTTP {}", r.status());
                    return ExitCode::FAILURE;
                }
                Err(e) => {
                    eprintln!("failed to reach {readyz_url}: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let stats_val: Value = match client.get(&stats_url).send().await {
                Ok(r) if r.status().is_success() => match r.json().await {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("invalid /v1/stats JSON: {e}");
                        return ExitCode::FAILURE;
                    }
                },
                Ok(r) => {
                    eprintln!("/v1/stats returned HTTP {}", r.status());
                    return ExitCode::FAILURE;
                }
                Err(e) => {
                    eprintln!("failed to reach {stats_url}: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let tok = resolve_admin_token(admin_token);
            let audit_val: Option<Value> = if let Some(ref t) = tok {
                let audit_url = join_upstream_url(&url, "/admin/audit");
                match client.get(&audit_url).bearer_auth(t).send().await {
                    Ok(r) if r.status().is_success() => r.json().await.ok(),
                    Ok(r) => {
                        eprintln!("warning: /admin/audit returned HTTP {}", r.status());
                        None
                    }
                    Err(e) => {
                        eprintln!("warning: failed to fetch /admin/audit: {e}");
                        None
                    }
                }
            } else {
                None
            };
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "readyz": readyz_val,
                        "stats": stats_val,
                        "audit": audit_val,
                    }))
                    .unwrap_or_default()
                );
            } else {
                print!(
                    "{}",
                    render_stats_dashboard(&readyz_val, &stats_val, audit_val.as_ref(), pal)
                );
            }
            ExitCode::SUCCESS
        }
        Cmd::Feedback {
            url,
            request_id,
            rating,
        } => {
            let numeric = match parse_feedback_rating(&rating) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            };
            let client = match build_http_client(15) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            };
            let fb_url = join_upstream_url(&url, "/v1/feedback");
            match client
                .post(&fb_url)
                .json(&json!({
                    "request_id": request_id,
                    "rating": numeric,
                }))
                .send()
                .await
            {
                Ok(resp) => {
                    let status = resp.status();
                    let text = resp.text().await.unwrap_or_default();
                    if status.is_success() {
                        println!("{text}");
                        ExitCode::SUCCESS
                    } else {
                        eprintln!("feedback failed (HTTP {status}): {text}");
                        ExitCode::FAILURE
                    }
                }
                Err(e) => {
                    eprintln!("failed to reach {fb_url}: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Cmd::Reload { url, admin_token } => {
            let Some(tok) = resolve_admin_token(admin_token) else {
                eprintln!("admin token required: pass --admin-token or set SYNAPSEGATE_ADMIN_TOKEN");
                return ExitCode::FAILURE;
            };
            let client = match build_http_client(15) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            };
            let reload_url = join_upstream_url(&url, "/admin/reload");
            match client.post(&reload_url).bearer_auth(&tok).send().await {
                Ok(resp) => {
                    let status = resp.status();
                    let text = resp.text().await.unwrap_or_default();
                    if status.is_success() {
                        println!("{text}");
                        ExitCode::SUCCESS
                    } else {
                        eprintln!("reload failed (HTTP {status}): {text}");
                        ExitCode::FAILURE
                    }
                }
                Err(e) => {
                    eprintln!("failed to reach {reload_url}: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Cmd::Validate { config } => {
            let raw = match std::fs::read_to_string(&config) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("failed to read config '{}': {e}", config.display());
                    return ExitCode::FAILURE;
                }
            };
            let report = validate_config_json(&raw, true);
            for w in &report.warnings {
                println!("{} {w}", pal.yellow("[WARN]"));
            }
            for e in &report.errors {
                eprintln!("{} {e}", pal.red("[ERROR]"));
            }
            if report.is_ok() {
                println!(
                    "{} '{}' is valid ({} warning(s))",
                    pal.green("[OK]"),
                    config.display(),
                    report.warnings.len()
                );
                ExitCode::SUCCESS
            } else {
                eprintln!(
                    "{} '{}' failed validation ({} error(s), {} warning(s))",
                    pal.red("[FAIL]"),
                    config.display(),
                    report.errors.len(),
                    report.warnings.len()
                );
                ExitCode::FAILURE
            }
        }
        Cmd::Init {
            profile,
            out,
            force,
        } => {
            if out.exists() && !force {
                eprintln!(
                    "refusing to overwrite existing file '{}' (pass --force to overwrite)",
                    out.display()
                );
                return ExitCode::FAILURE;
            }
            let cfg = match generate_starter_config(&profile) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            };
            let rendered = match serde_json::to_string_pretty(&cfg) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("failed to serialize config: {e}");
                    return ExitCode::FAILURE;
                }
            };
            if let Err(e) = std::fs::write(&out, format!("{rendered}\n")) {
                eprintln!("failed to write '{}': {e}", out.display());
                return ExitCode::FAILURE;
            }
            println!(
                "{} wrote '{}' (profile={}, models={}, presets={})",
                pal.green("[OK]"),
                out.display(),
                profile.trim().to_ascii_lowercase(),
                cfg.models.len(),
                cfg.presets.len()
            );
            ExitCode::SUCCESS
        }
        Cmd::Bench {
            prompts,
            config,
            preset,
            json,
        } => {
            let raw = match std::fs::read_to_string(&prompts) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("failed to read prompts '{}': {e}", prompts.display());
                    return ExitCode::FAILURE;
                }
            };
            let is_jsonl = prompts
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("jsonl") || e.eq_ignore_ascii_case("ndjson"));
            let list = load_prompts_text(&raw, is_jsonl);
            let cfg = match load_config(config.as_deref(), true) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("config error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            match run_offline_bench(cfg, &list, preset.as_deref()) {
                Ok(report) => {
                    if json {
                        println!("{}", serde_json::to_string_pretty(&report).unwrap_or_default());
                    } else {
                        print!("{}", render_bench_report(&report, pal));
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("bench error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_color_and_formatting_helpers_work() {
        assert!(!use_color_with(Some("1"), true));
        assert!(!use_color_with(Some("true"), true));
        assert!(use_color_with(Some(""), true));
        assert!(use_color_with(None, true));
        assert!(!use_color_with(None, false));

        let plain = Palette::plain();
        assert_eq!(plain.green("[ALLOW]"), "[ALLOW]");
        assert_eq!(plain.bold("Title"), "Title");
        assert!(!plain.red("err").contains("\x1b["));

        let bar = ascii_bar(0.5, 10);
        assert_eq!(bar, "#####.....");
        assert_eq!(ascii_bar(f64::NAN, 6), "......");
        assert_eq!(format_ctx(1_048_576), "1.0M");
        assert_eq!(format_ctx(1_000_000), "1M");
        assert_eq!(format_ctx(131_072), "131k");
        assert_eq!(truncate_str("hello world", 8), "hello...");

        let tbl = format_table(&["A", "BB"], &[vec!["123".into(), "x".into()]]);
        assert!(tbl.contains("A    BB"));
        assert!(tbl.contains("---  --"));
        assert!(tbl.contains("123  x "));
    }

    #[test]
    fn init_profiles_all_pass_strict_validate() {
        for profile in ["universal", "local", "sovereign", "smart"] {
            let cfg = generate_starter_config(profile).unwrap();
            let raw = serde_json::to_string_pretty(&cfg).unwrap();
            let report = validate_config_json(&raw, false);
            assert!(
                report.is_ok(),
                "profile '{profile}' failed validation: {:?}",
                report.errors
            );
            assert!(!cfg.models.is_empty());
            assert!(!cfg.presets.is_empty());
        }
        assert!(generate_starter_config("nonexistent").is_err());
    }

    #[test]
    fn validate_catches_ssrf_duplicates_secrets_and_bad_refs() {
        let bad = json!({
            "listen_addr": "127.0.0.1:8080",
            "default_upstream_url": "http://169.254.169.254/latest/meta-data/",
            "default_model_id": "m1",
            "default_embedding_model": "e1",
            "allowed_upstream_hosts": ["127.0.0.1"],
            "default_preset": "missing-preset",
            "baseline_model_for_savings": "ghost-model",
            "bandit_epsilon": 0.0,
            "bandit_ucb_scale": 0.0,
            "circuit_failure_threshold": 3,
            "circuit_cooldown_secs": 30,
            "tenant_budget_window_usd": 10.0,
            "tenant_budget_window_secs": 3600,
            "enforce_budget": false,
            "shield_enforce": true,
            "compact_logs": false,
            "compact_min_bytes": 4096,
            "kv_affinity_bonus": 0.0,
            "upstream_timeout_secs": 30,
            "models": [
                {
                    "id": "m1",
                    "upstream_url": "http://127.0.0.1:11434/v1",
                    "api_key": "sk-test-inline-leak-not-real-0000"
                },
                {
                    "id": "m1",
                    "upstream_url": "https://evil.example/v1"
                }
            ],
            "rules": [
                {
                    "name": "bad-rule",
                    "enabled": true,
                    "when": {},
                    "then": {
                        "force_model": "no-such-model",
                        "thinking_min": "high",
                        "thinking_max": "low"
                    }
                }
            ]
        });
        let rep = validate_config_json(&serde_json::to_string(&bad).unwrap(), false);
        assert!(!rep.is_ok());
        let joined = rep.errors.join("\n");
        assert!(joined.contains("default_upstream_url rejected"), "{joined}");
        assert!(joined.contains("duplicate model id 'm1'"), "{joined}");
        assert!(joined.contains("inline secret"), "{joined}");
        assert!(joined.contains("default_preset 'missing-preset'"), "{joined}");
        assert!(joined.contains("baseline_model_for_savings 'ghost-model'"), "{joined}");
        assert!(joined.contains("force_model 'no-such-model'"), "{joined}");
        assert!(joined.contains("thinking_min (high) > thinking_max (low)"), "{joined}");
    }

    #[test]
    fn bench_parses_jsonl_and_txt_and_simulates_presets() {
        let jsonl = r#"
{"prompt": "Write a Rust function to parse JSON safely."}
{"text": "Give the kubectl command to inspect crashlooping pods."}
{"messages": [{"role": "user", "content": "What is the capital of France?"}]}
# comment line
"#;
        let parsed_jsonl = load_prompts_text(jsonl, true);
        assert_eq!(parsed_jsonl.len(), 3);
        assert!(parsed_jsonl[0].contains("Rust"));
        assert!(parsed_jsonl[1].contains("kubectl"));
        assert!(parsed_jsonl[2].contains("France"));

        let txt = "Hello world\n\n# ignored\nExplain quicksort\n";
        let parsed_txt = load_prompts_text(txt, false);
        assert_eq!(parsed_txt.len(), 2);

        let cfg = generate_starter_config("smart").unwrap();
        let report = run_offline_bench(cfg, &parsed_jsonl, None).unwrap();
        assert_eq!(report.prompts_count, 3);
        assert!(report.presets.len() >= 6);
        let finops = report
            .presets
            .iter()
            .find(|p| p.preset == "finops-max")
            .unwrap();
        assert!(finops.routed > 0);
        assert!(finops.projected_usd_per_1m_tokens <= finops.baseline_usd_per_1m_tokens + 1e-9);
        let rendered = render_bench_report(&report, Palette::plain());
        assert!(rendered.contains("finops-max"));
        assert!(rendered.contains("Domain Mix"));
    }

    #[test]
    fn rating_and_mode_parsers_and_model_filter() {
        assert_eq!(parse_feedback_rating("up").unwrap(), 1.0);
        assert_eq!(parse_feedback_rating("down").unwrap(), 0.0);
        assert_eq!(parse_feedback_rating("1").unwrap(), 1.0);
        assert_eq!(parse_feedback_rating("0").unwrap(), 0.0);
        assert!((parse_feedback_rating("0.75").unwrap() - 0.75).abs() < 1e-9);
        assert!(parse_feedback_rating("2.0").is_err());
        assert!(parse_feedback_rating("abc").is_err());

        assert_eq!(parse_guard_mode_cli("sanitize").unwrap(), GuardMode::Sanitize);
        assert_eq!(parse_pii_routing_cli("local_only").unwrap(), PiiRoutingMode::LocalOnly);
        assert_eq!(parse_pii_routing_cli("local-only").unwrap(), PiiRoutingMode::LocalOnly);

        let cfg = generate_starter_config("smart").unwrap();
        assert_eq!(filter_models(&cfg.models, Some("local")).unwrap().len(), 1);
        assert_eq!(filter_models(&cfg.models, Some("eu")).unwrap().len(), 1);
        assert_eq!(filter_models(&cfg.models, Some("vision")).unwrap().len(), 2);
        assert_eq!(filter_models(&cfg.models, Some("free")).unwrap().len(), 1);
        assert!(filter_models(&cfg.models, Some("bogus")).is_err());
    }
}
