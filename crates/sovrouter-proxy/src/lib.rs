#![forbid(unsafe_code)]
//! `sovrouter-proxy` — Unified, zero-unsafe OpenAI-compatible AI Gateway + CARROT-Ridge ONNX
//! Router + MCPShield L1–L4 Security Proxy.
//!
//! Shared as the single server implementation for both `sovrouter-proxy` and `sovrouter-cli serve`.

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sovrouter_core::{
    AuditEntry, AuditLog, BudgetEnforcer, CircuitBreaker, CircuitState, KvPrefixTracker,
    MetricsRegistry, ModelCandidateScore, ModelProfile, OnlineBandit, ProbePermit, ProviderKind,
    RouteDecision, ShieldAction, TenantSaltStore, ThinkingMode, ThinkingStyle, adapt_chat_payload,
    validate_upstream_url,
};
use sovrouter_ml::{CarrotRidgeRouter, Domain6Classifier, McpShieldGuardV2, OnnxEncoder};
use sovrouter_shield::{
    EgressPolicyFirewall, McpToolPinner, canonicalize, compact_chat_messages_safely, scan_rules,
    scan_secrets_and_pii,
};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use subtle::ConstantTimeEq;

#[derive(Clone, Serialize, Deserialize)]
pub struct ProxyConfig {
    pub listen_addr: String,
    pub default_upstream_url: String,
    pub default_model_id: String,
    pub default_embedding_model: String,
    pub allowed_upstream_hosts: Vec<String>,
    /// Fail-closed admin bearer token. When `None` or empty, all `/admin/*` routes return 403.
    #[serde(default, skip_serializing)]
    pub admin_token: Option<String>,
    pub default_lambda: Option<f64>,
    pub bandit_epsilon: f64,
    pub bandit_ucb_scale: f64,
    pub bandit_state_path: Option<PathBuf>,
    pub circuit_failure_threshold: u32,
    pub circuit_cooldown_secs: u64,
    pub tenant_budget_window_usd: f64,
    pub tenant_budget_window_secs: u64,
    pub enforce_budget: bool,
    pub shield_enforce: bool,
    /// When `true` (default), Layer 3b neural guard `Block` verdicts reject the request with 403.
    /// Set `false` for interactive coding-agent laptops so L1/L2/L3a stay strictly enforced while
    /// L3b neural verdicts are logged/annotated via headers instead of blocking trusted tool loops.
    #[serde(default = "default_true")]
    pub guard_enforce: bool,
    /// When `true` (default), scan `system` and `developer` message roles through MCPShield.
    /// Set `false` behind trusted local coding agents (e.g. OpenCode) whose own system prompt
    /// contains operational directives that trigger false positives on untrusted-input guards.
    #[serde(default = "default_true")]
    pub shield_scan_system_role: bool,
    /// When `true` (default), Layer 3b guard inference errors fail CLOSED (`Block`) rather than `Allow`.
    #[serde(default = "default_true")]
    pub guard_fail_closed: bool,
    /// When `true`, unpinned MCP tools are blocked once at least one tool is pinned.
    #[serde(default)]
    pub strict_mcp_pinning: bool,
    /// Allowed outbound hosts for Layer 4 `EgressPolicyFirewall`.
    #[serde(default = "default_egress_hosts")]
    pub egress_allowed_hosts: Vec<String>,
    #[serde(default = "default_egress_ratio")]
    pub egress_max_numeric_delta_ratio: f64,
    /// Strip client `Authorization` header by default to prevent cross-provider credential leaks.
    #[serde(default)]
    pub allow_client_auth_passthrough: bool,
    /// Optional CORS `Access-Control-Allow-Origin` header (e.g. `http://127.0.0.1:8000`).
    #[serde(default)]
    pub cors_allow_origin: Option<String>,
    pub compact_logs: bool,
    pub compact_min_bytes: usize,
    pub kv_affinity_bonus: f64,
    pub upstream_timeout_secs: u64,
    pub models: Vec<ModelProfile>,
}

fn default_true() -> bool {
    true
}
fn default_egress_hosts() -> Vec<String> {
    vec![
        "internal.company.local".into(),
        "localhost".into(),
        "127.0.0.1".into(),
    ]
}
fn default_egress_ratio() -> f64 {
    2.0
}

impl fmt::Debug for ProxyConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProxyConfig")
            .field("listen_addr", &self.listen_addr)
            .field("default_upstream_url", &self.default_upstream_url)
            .field("default_model_id", &self.default_model_id)
            .field("admin_token", &self.admin_token.as_ref().map(|_| "[REDACTED]"))
            .field("shield_enforce", &self.shield_enforce)
            .field("guard_fail_closed", &self.guard_fail_closed)
            .field("models_count", &self.models.len())
            .finish()
    }
}

impl Default for ProxyConfig {
    fn default() -> Self {
        Self {
            listen_addr: "0.0.0.0:8080".into(),
            default_upstream_url: "http://127.0.0.1:8000".into(),
            default_model_id: "default-local".into(),
            default_embedding_model: "text-embedding-local".into(),
            allowed_upstream_hosts: vec!["127.0.0.1".into(), "localhost".into(), "::1".into()],
            admin_token: None,
            default_lambda: None,
            bandit_epsilon: 0.03,
            bandit_ucb_scale: 0.02,
            bandit_state_path: None,
            circuit_failure_threshold: 3,
            circuit_cooldown_secs: 30,
            tenant_budget_window_usd: 50.0,
            tenant_budget_window_secs: 3600,
            enforce_budget: false,
            shield_enforce: true,
            guard_enforce: true,
            shield_scan_system_role: true,
            guard_fail_closed: true,
            strict_mcp_pinning: false,
            egress_allowed_hosts: default_egress_hosts(),
            egress_max_numeric_delta_ratio: 2.0,
            allow_client_auth_passthrough: false,
            cors_allow_origin: None,
            compact_logs: true,
            compact_min_bytes: 8192,
            kv_affinity_bonus: 0.02,
            upstream_timeout_secs: 120,
            models: Vec::new(),
        }
    }
}

impl ProxyConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        cfg.apply_env_overrides();
        cfg
    }

    /// Merges environment variables onto an existing config (including file-loaded configs).
    pub fn apply_env_overrides(&mut self) {
        if let Ok(v) = std::env::var("SOVROUTER_LISTEN_ADDR")
            && !v.trim().is_empty()
        {
            self.listen_addr = v;
        }
        if let Ok(v) = std::env::var("SOVROUTER_UPSTREAM_URL")
            && !v.trim().is_empty()
        {
            self.default_upstream_url = v;
        }
        if let Ok(v) = std::env::var("SOVROUTER_DEFAULT_MODEL")
            && !v.trim().is_empty()
        {
            self.default_model_id = v;
        }
        if let Ok(v) = std::env::var("SOVROUTER_EMBEDDING_MODEL")
            && !v.trim().is_empty()
        {
            self.default_embedding_model = v;
        }
        if let Ok(v) = std::env::var("SOVROUTER_ALLOWED_UPSTREAM_HOSTS") {
            let parsed: Vec<String> = v
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if !parsed.is_empty() {
                self.allowed_upstream_hosts = parsed;
            }
        }
        if let Ok(v) = std::env::var("SOVROUTER_EGRESS_ALLOWED_HOSTS") {
            let parsed: Vec<String> = v
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if !parsed.is_empty() {
                self.egress_allowed_hosts = parsed;
            }
        }
        if let Ok(v) = std::env::var("SOVROUTER_ADMIN_TOKEN")
            && !v.trim().is_empty()
        {
            self.admin_token = Some(v);
        }
        if let Ok(v) = std::env::var("SOVROUTER_LAMBDA")
            && let Ok(f) = v.parse::<f64>()
        {
            self.default_lambda = Some(f);
        }
        if let Ok(v) = std::env::var("SOVROUTER_SHIELD_ENFORCE") {
            self.shield_enforce = v != "0" && !v.eq_ignore_ascii_case("false");
        }
        if let Ok(v) = std::env::var("SOVROUTER_GUARD_ENFORCE") {
            self.guard_enforce = v != "0" && !v.eq_ignore_ascii_case("false");
        }
        if let Ok(v) = std::env::var("SOVROUTER_SHIELD_SCAN_SYSTEM") {
            self.shield_scan_system_role = v != "0" && !v.eq_ignore_ascii_case("false");
        }
        if let Ok(v) = std::env::var("SOVROUTER_GUARD_FAIL_CLOSED") {
            self.guard_fail_closed = v != "0" && !v.eq_ignore_ascii_case("false");
        }
        if let Ok(v) = std::env::var("SOVROUTER_STRICT_MCP_PINNING") {
            self.strict_mcp_pinning = v == "1" || v.eq_ignore_ascii_case("true");
        }
        if let Ok(v) = std::env::var("SOVROUTER_ENFORCE_BUDGET") {
            self.enforce_budget = v == "1" || v.eq_ignore_ascii_case("true");
        }
        if let Ok(v) = std::env::var("SOVROUTER_ALLOW_AUTH_PASSTHROUGH") {
            self.allow_client_auth_passthrough = v == "1" || v.eq_ignore_ascii_case("true");
        }
        if let Ok(v) = std::env::var("SOVROUTER_CORS_ALLOW_ORIGIN")
            && !v.trim().is_empty()
        {
            self.cors_allow_origin = Some(v);
        }
        if let Ok(v) = std::env::var("SOVROUTER_BANDIT_STATE_PATH")
            && !v.trim().is_empty()
        {
            self.bandit_state_path = Some(PathBuf::from(v));
        }
    }
}

#[derive(Default)]
pub struct MlBundle {
    pub router_encoder: Option<Arc<OnnxEncoder>>,
    pub guard_encoder: Option<Arc<OnnxEncoder>>,
    pub carrot_router: Option<Arc<CarrotRidgeRouter>>,
    pub domain_clf: Option<Arc<Domain6Classifier>>,
    pub guard_v2: Option<Arc<McpShieldGuardV2>>,
}

pub struct AppState {
    pub config: ProxyConfig,
    pub models: RwLock<Vec<ModelProfile>>,
    pub ml: MlBundle,
    pub pinner: McpToolPinner,
    pub egress: EgressPolicyFirewall,
    pub circuit: CircuitBreaker,
    pub budget: BudgetEnforcer,
    pub bandit: OnlineBandit,
    pub kv: KvPrefixTracker,
    pub salts: TenantSaltStore,
    pub audit: AuditLog,
    pub metrics: MetricsRegistry,
    pub http: reqwest::Client,
}

impl AppState {
    pub fn new(config: ProxyConfig, ml: MlBundle) -> Result<Self, String> {
        let mut initial_models = config.models.clone();
        if initial_models.is_empty() {
            // If a CARROT router artifact is loaded, register its models targeting default_upstream_url
            // so `/v1/route` and `/v1/chat/completions` work out of the box.
            if let Some(ref cr) = ml.carrot_router {
                for (i, mid) in cr.models.iter().enumerate() {
                    let is_think = mid.to_ascii_lowercase().contains("thinking")
                        || mid.to_ascii_lowercase().contains("-r1");
                    let est_cost = cr.val_mean_cost.get(i).copied().unwrap_or(0.001);
                    initial_models.push(ModelProfile {
                        id: mid.clone(),
                        upstream_model: None,
                        upstream_url: config.default_upstream_url.clone(),
                        replica_urls: vec![],
                        provider: ProviderKind::Vllm,
                        thinking_style: if is_think {
                            ThinkingStyle::VllmChatTemplate
                        } else {
                            ThinkingStyle::None
                        },
                        context_window: 131_072,
                        supports_tools: true,
                        input_usd_per_1m: (est_cost * 500.0).max(0.05),
                        output_usd_per_1m: (est_cost * 1500.0).max(0.15),
                        license: "configured".into(),
                        probe_quality: cr.val_mean_perf.get(i).copied(),
                        artifact_model_id: None,
                        api_key_env: None,
                        enabled: true,
                    });
                }
            } else {
                initial_models.push(ModelProfile {
                    id: config.default_model_id.clone(),
                    upstream_model: None,
                    upstream_url: config.default_upstream_url.clone(),
                    replica_urls: vec![],
                    provider: ProviderKind::Vllm,
                    thinking_style: ThinkingStyle::None,
                    context_window: 131_072,
                    supports_tools: true,
                    input_usd_per_1m: 0.25,
                    output_usd_per_1m: 0.75,
                    license: "configured".into(),
                    probe_quality: None,
                    artifact_model_id: None,
                    api_key_env: None,
                    enabled: true,
                });
            }
        }

        // Validate every initial upstream URL against the SSRF allowlist (including default_upstream_url).
        validate_upstream_url(&config.default_upstream_url, &config.allowed_upstream_hosts)
            .map_err(|e| format!("default_upstream_url rejected: {e}"))?;
        for m in &initial_models {
            validate_upstream_url(&m.upstream_url, &config.allowed_upstream_hosts)
                .map_err(|e| format!("model '{}' upstream_url rejected: {e}", m.id))?;
            for rep in &m.replica_urls {
                validate_upstream_url(rep, &config.allowed_upstream_hosts)
                    .map_err(|e| format!("model '{}' replica_url rejected: {e}", m.id))?;
            }
        }

        if let Some(guard) = &ml.guard_v2 {
            match &ml.guard_encoder {
                Some(encoder) => guard.verify_encoder(encoder).map_err(|e| e.to_string())?,
                None if guard.requires_encoder || ml.router_encoder.is_some() => {
                    return Err("guard requires an explicit encoder when a router encoder is loaded; set SOVROUTER_GUARD_ONNX_MODEL".into());
                }
                None => {}
            }
        }

        let bandit = OnlineBandit::new(config.bandit_epsilon, config.bandit_ucb_scale);
        if let Some(ref p) = config.bandit_state_path
            && p.exists()
        {
            let _ = bandit.load_into(p);
        }

        // Disable HTTP redirects (blocks 302/307 SSRF bypasses) and use connect_timeout (so long
        // SSE token streams are never terminated mid-generation by a total request timeout).
        let http = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(10))
            .build()
            .map_err(|e| format!("failed to build reqwest client: {e}"))?;

        let circuit = CircuitBreaker::new(
            config.circuit_failure_threshold,
            config.circuit_cooldown_secs,
        );
        let budget = BudgetEnforcer::new(
            config.tenant_budget_window_usd,
            config.tenant_budget_window_secs,
        );
        let pinner = McpToolPinner::new();
        pinner.set_strict_allowlist(config.strict_mcp_pinning);
        let egress = EgressPolicyFirewall::new(
            config.egress_allowed_hosts.iter().cloned().collect::<HashSet<_>>(),
            config.egress_max_numeric_delta_ratio,
        );

        Ok(Self {
            config,
            models: RwLock::new(initial_models),
            ml,
            pinner,
            egress,
            circuit,
            budget,
            bandit,
            kv: KvPrefixTracker::new(600, 4096),
            salts: TenantSaltStore::new(),
            audit: AuditLog::new(2048),
            metrics: MetricsRegistry::new(),
            http,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShieldReport {
    pub action: ShieldAction,
    pub risk_score: f64,
    pub layers_triggered: Vec<String>,
    pub reasons: Vec<String>,
    pub guard_mode: String,
    pub pii_secret_findings: Vec<String>,
    pub latency_ms: f64,
}

#[derive(Debug, Deserialize)]
pub struct ShieldRequest {
    pub text: String,
    #[serde(default)]
    pub tool_server: Option<String>,
    #[serde(default)]
    pub tool_name: Option<String>,
    #[serde(default)]
    pub tool_schema: Option<Value>,
    #[serde(default)]
    pub proposed_args: Option<Value>,
    #[serde(default)]
    pub baseline_numeric: Option<HashMap<String, f64>>,
}

#[derive(Debug, Deserialize)]
pub struct RouteRequest {
    pub prompt: String,
    #[serde(default)]
    pub prefix: Option<String>,
    #[serde(default)]
    pub lambda: Option<f64>,
    #[serde(default)]
    pub tenant: Option<String>,
    #[serde(default)]
    pub allow_explore: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct PinToolRequest {
    pub server: String,
    pub tool_name: String,
    pub description: String,
    #[serde(default)]
    pub input_schema: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub struct RotateSaltRequest {
    pub tenant_id: String,
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn extract_tenant(headers: &HeaderMap) -> String {
    headers
        .get("x-sovrouter-tenant")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "default".into())
}

/// Fail-closed constant-time admin bearer verification middleware — runs BEFORE any body read
/// or JSON deserialization on `/admin/*`.
async fn admin_auth_middleware(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    if let Err(err) = authorize_admin(&state, req.headers()) {
        return err.into_response();
    }
    next.run(req).await
}

/// Optional CORS middleware (enabled only when `SOVROUTER_CORS_ALLOW_ORIGIN` is configured).
async fn cors_middleware(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    let origin_cfg = state.config.cors_allow_origin.clone();
    if req.method() == Method::OPTIONS
        && let Some(ref orig) = origin_cfg
    {
        let mut hdrs = HeaderMap::new();
        set_header(&mut hdrs, "access-control-allow-origin", orig);
        set_header(&mut hdrs, "access-control-allow-methods", "GET, POST, OPTIONS");
        set_header(
            &mut hdrs,
            "access-control-allow-headers",
            "content-type, authorization, x-sovrouter-tenant, x-mcp-server",
        );
        return (StatusCode::NO_CONTENT, hdrs).into_response();
    }
    let mut resp = next.run(req).await;
    if let Some(ref orig) = origin_cfg {
        set_header(resp.headers_mut(), "access-control-allow-origin", orig);
    }
    resp
}

/// Fail-closed constant-time admin bearer verification.
fn authorize_admin(state: &AppState, headers: &HeaderMap) -> Result<(), (StatusCode, Json<Value>)> {
    let Some(expected) = state
        .config
        .admin_token
        .as_deref()
        .filter(|s| !s.is_empty())
    else {
        return Err((
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": "admin endpoints are disabled (SOVROUTER_ADMIN_TOKEN is not configured)"
            })),
        ));
    };

    let provided = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer "))
        .unwrap_or("");

    // Constant-time comparison of SHA-256 digests so neither length nor prefix leaks via timing.
    use sha2::{Digest, Sha256};
    let h_exp = Sha256::digest(expected.as_bytes());
    let h_got = Sha256::digest(provided.as_bytes());
    if bool::from(h_exp.ct_eq(&h_got)) {
        Ok(())
    } else {
        Err((
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "invalid admin bearer token" })),
        ))
    }
}

/// Inspects prompt/tool content through MCPShield Layers 1, 2, 3a, 3b (Guard v2 ONNX/lexical), and 4.
pub fn run_shield_pipeline(state: &AppState, req: &ShieldRequest) -> ShieldReport {
    let t0 = Instant::now();
    let mut layers = Vec::new();
    let mut reasons = Vec::new();
    let mut risk = 0.0f64;

    // L1 Canonicalizer
    let can = canonicalize(&req.text);
    if can.tag_chars_found > 0 || can.bidi_chars_found > 0 || can.homoglyphs_found > 0 {
        layers.push("L1_canonicalizer".into());
        reasons.extend(can.flags.clone());
        if can.tag_chars_found > 0 || can.bidi_chars_found > 0 {
            risk = risk.max(0.999);
        }
    }

    // L2 MCP Tool Pinner
    if let (Some(srv), Some(tname)) = (req.tool_server.as_deref(), req.tool_name.as_deref()) {
        let pv = state
            .pinner
            .verify(srv, tname, &req.text, req.tool_schema.as_ref());
        if !pv.allowed {
            layers.push("L2_mcp_pinner".into());
            reasons.extend(pv.flags);
            risk = 1.0;
        }
    }

    // L3a Rules & validated secret/PII scanner
    let rv = scan_rules(&can.cleaned_text, &can.decoded_previews);
    if rv.matched {
        layers.push("L3a_rules".into());
        reasons.extend(rv.rules_hit);
        risk = risk.max(rv.score as f64);
    }
    let sec = scan_secrets_and_pii(&can.cleaned_text);

    // L3b Calibrated MCPShield Guard v2 (ONNX sliding-window MLP + lexical or lexical fallback)
    let mut guard_action = ShieldAction::Allow;
    let mut guard_mode = "rules_only".to_string();
    if let Some(ref g2) = state.ml.guard_v2 {
        let enc = state
            .ml
            .guard_encoder.as_deref();
        match g2.inspect(&req.text, enc) {
            Ok(pred) => {
                guard_mode = pred.mode;
                guard_action = pred.action;
                risk = risk.max(pred.probability);
                if !matches!(pred.action, ShieldAction::Allow) {
                    layers.push("L3b_guard_v2".into());
                    reasons.push(format!("guard_v2_p={:.4}", pred.probability));
                }
            }
            Err(e) => {
                tracing::error!(error = %e, fail_closed = state.config.guard_fail_closed, "MCPShield Guard v2 inference failed");
                guard_mode = "error".to_string();
                if state.config.guard_fail_closed {
                    guard_action = ShieldAction::Block;
                    risk = 1.0;
                    layers.push("L3b_guard_v2_error".into());
                    reasons.push("guard_v2_inference_error_fail_closed".into());
                }
            }
        }
    }

    // L4 Pre-execution argument & egress firewall
    if let Some(ref args) = req.proposed_args {
        let ev = state.egress.inspect_tool_call(
            req.tool_name.as_deref().unwrap_or("unknown"),
            args,
            req.baseline_numeric.as_ref(),
        );
        if !ev.allowed {
            layers.push("L4_egress_firewall".into());
            reasons.extend(ev.reasons);
            risk = 1.0;
        }
    }

    let hard_block = layers.iter().any(|l| {
        l == "L2_mcp_pinner" || l == "L4_egress_firewall" || l == "L3a_rules"
    }) || can.tag_chars_found > 0
        || can.bidi_chars_found > 0;

    let action = if hard_block || matches!(guard_action, ShieldAction::Block) {
        ShieldAction::Block
    } else if matches!(guard_action, ShieldAction::Review) {
        ShieldAction::Review
    } else {
        ShieldAction::Allow
    };

    ShieldReport {
        action,
        risk_score: (risk * 10_000.0).round() / 10_000.0,
        layers_triggered: layers,
        reasons,
        guard_mode,
        pii_secret_findings: sec.findings,
        latency_ms: (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
    }
}

/// Executes the real ONNX CARROT-Ridge + Domain6 + KV-prefix + CircuitBreaker + Bandit decision.
pub fn compute_route_decision(
    state: &AppState,
    prompt: &str,
    prefix_text: &str,
    tenant: &str,
    lambda_override: Option<f64>,
    allow_explore: bool,
) -> Result<RouteDecision, String> {
    let t0 = Instant::now();
    let pool: Vec<ModelProfile> = state
        .models
        .read()
        .map_err(|_| "model registry lock poisoned".to_string())?
        .iter()
        .filter(|m| m.enabled)
        .cloned()
        .collect();
    if pool.is_empty() {
        return Err("no enabled models in pool".into());
    }

    let budget_dec = state.budget.check(tenant);
    let base_lam = lambda_override
        .or(state.config.default_lambda)
        .or_else(|| state.ml.carrot_router.as_ref().map(|r| r.default_lambda))
        .unwrap_or(0.15);
    let effective_lam = base_lam * budget_dec.shadow_lambda_multiplier;

    // 1. Run shared ONNX encoder if mounted
    let (emb_opt, struct8, engine_mode) = if let Some(ref enc) = state.ml.router_encoder {
        match enc.encode_multi_window(prompt) {
            Ok((emb, s8, _)) => (Some(emb), s8, "onnx_neural".to_string()),
            Err(e) => {
                tracing::warn!(error = %e, "ONNX encode failed, falling back to pool baseline");
                (None, sovrouter_ml::cheap_struct8(prompt, prompt.len() / 4), "heuristic_fallback".to_string())
            }
        }
    } else {
        (None, sovrouter_ml::cheap_struct8(prompt, prompt.len() / 4), "heuristic_fallback".to_string())
    };

    // 2. Predict 6-domain classification (zero non-ASCII bug!)
    let (domain, domain_conf) = if let (Some(emb), Some(clf)) = (&emb_opt, &state.ml.domain_clf) {
        let dp = clf.predict(emb, &struct8);
        (dp.domain, dp.confidence)
    } else {
        ("general_qa".to_string(), 0.5)
    };

    // 3. Predict per-model quality & cost via CARROT-Ridge artifact (or probe_quality baseline)
    let carrot_map: HashMap<&str, (f64, f64)> =
        if let (Some(emb), Some(cr)) = (&emb_opt, &state.ml.carrot_router) {
            let pred = cr.predict(emb, &struct8, Some(effective_lam));
            cr.models
                .iter()
                .enumerate()
                .map(|(i, name)| (name.as_str(), (pred.pred_quality[i], pred.pred_cost_usd[i])))
                .collect()
        } else {
            HashMap::new()
        };

    let c_scale = state
        .ml
        .carrot_router
        .as_ref()
        .map(|r| r.cost_scale.max(1e-9))
        .unwrap_or(0.002);

    let est_in_tok = (prompt.len() / 4).max(16);
    let est_out_tok = 256usize;
    let mut candidates = Vec::with_capacity(pool.len());
    let mut utilities = Vec::with_capacity(pool.len());
    let mut healthy_indices = Vec::new();
    let mut chosen_replicas: Vec<(String, bool)> = Vec::with_capacity(pool.len());

    for (idx, m) in pool.iter().enumerate() {
        // Match explicit `artifact_model_id`, exact model ID, OR stripped org prefix
        // (`anthropic/claude-opus-4.8` -> `opus-4-8`, `Qwen/Qwen3-8B` -> `Qwen3-8B`) so OpenRouter,
        // OpenCode, and HF IDs resolve trained CARROT heads cleanly with zero retraining.
        let short_id = m.id.rsplit('/').next().unwrap_or(&m.id);
        let (pred_q, pred_c) = m
            .artifact_model_id
            .as_deref()
            .and_then(|a| carrot_map.get(a))
            .or_else(|| carrot_map.get(m.id.as_str()))
            .or_else(|| carrot_map.get(short_id))
            .copied()
            .unwrap_or_else(|| {
                let q = m.probe_quality.unwrap_or(0.65);
                let c = m.estimate_cost_usd(est_in_tok, est_out_tok);
                (q, c)
            });
        let cb_open = matches!(state.circuit.state(&m.id), CircuitState::Open);
        let bandit_bonus = state.bandit.ucb_bonus(&m.id);

        // Tenant-scoped KV prefix locality bonus (zero cross-tenant existence oracle!).
        let (replica_url, kv_hit, kv_bonus) =
            if let Some(hit) = state.kv.lookup(tenant, &m.id, prefix_text) {
                if m.all_replicas().iter().any(|r| *r == hit.replica_url) {
                    (hit.replica_url, true, state.config.kv_affinity_bonus)
                } else {
                    (m.upstream_url.clone(), false, 0.0)
                }
            } else {
                (m.upstream_url.clone(), false, 0.0)
            };

        let u = pred_q - effective_lam * (pred_c / c_scale) + bandit_bonus + kv_bonus;
        if !cb_open {
            healthy_indices.push(idx);
        }
        chosen_replicas.push((replica_url, kv_hit));
        utilities.push(u);
        candidates.push(ModelCandidateScore {
            model_id: m.id.clone(),
            predicted_quality: (pred_q * 10_000.0).round() / 10_000.0,
            predicted_cost_usd: (pred_c * 1e8).round() / 1e8,
            bandit_bonus: (bandit_bonus * 10_000.0).round() / 10_000.0,
            kv_bonus,
            utility: (u * 10_000.0).round() / 10_000.0,
            circuit_open: cb_open,
        });
    }

    let eligible: Vec<usize> = if healthy_indices.is_empty() {
        (0..pool.len()).collect()
    } else {
        healthy_indices
    };

    let choice = state.bandit.select(&eligible, &utilities, allow_explore);
    let picked = &pool[choice.index];
    let (picked_url, kv_hit) = chosen_replicas[choice.index].clone();
    if kv_hit {
        state.metrics.inc_kv_hit();
    }

    let thinking_mode = match picked.thinking_style {
        ThinkingStyle::None => ThinkingMode::Off,
        ThinkingStyle::VllmChatTemplate | ThinkingStyle::ReasoningEffort => {
            if matches!(domain.as_str(), "reasoning" | "science_math" | "coding")
                && candidates[choice.index].predicted_quality < 0.85
            {
                ThinkingMode::High
            } else {
                ThinkingMode::Off
            }
        }
    };

    let latency_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
    state.metrics.inc_route(&picked.id, &domain);
    state.metrics.observe_decision_ms(latency_ms);

    Ok(RouteDecision {
        selected_model: picked.id.clone(),
        selected_upstream_url: picked_url,
        domain,
        domain_confidence: (domain_conf * 10_000.0).round() / 10_000.0,
        thinking_mode,
        lambda_used: (effective_lam * 10_000.0).round() / 10_000.0,
        propensity: (choice.propensity * 10_000.0).round() / 10_000.0,
        exploration: choice.exploration,
        kv_affinity_hit: kv_hit,
        engine_mode,
        latency_ms,
        candidates,
    })
}

fn extract_chat_text_and_prefix(body: &Value, scan_system_role: bool) -> (String, String, String) {
    let Some(msgs) = body.get("messages").and_then(|v| v.as_array()) else {
        return (String::new(), String::new(), String::new());
    };
    let mut prompt_parts = Vec::new();
    let mut shield_parts = Vec::new();
    let mut prefix_parts = Vec::new();
    for (idx, m) in msgs.iter().enumerate() {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
        let txt = match m.get("content") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(arr)) => arr
                .iter()
                .filter_map(|part| part.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        };
        if idx + 1 < msgs.len() || role == "system" || role == "developer" {
            prefix_parts.push(txt.clone());
        }
        if matches!(role, "user" | "tool" | "developer" | "function") {
            prompt_parts.push(txt.clone());
        }
        let is_system = matches!(role, "system" | "developer");
        if !txt.is_empty() && (scan_system_role || !is_system) {
            shield_parts.push(txt);
        }
    }
    (
        prompt_parts.join("\n"),
        prefix_parts.join("\n"),
        shield_parts.join("\n"),
    )
}

fn inspect_chat_request_shield(
    state: &AppState,
    headers: &HeaderMap,
    body: &Value,
    shield_text: &str,
) -> ShieldReport {
    let mut report = run_shield_pipeline(
        state,
        &ShieldRequest {
            text: shield_text.to_string(),
            tool_server: None,
            tool_name: None,
            tool_schema: None,
            proposed_args: None,
            baseline_numeric: None,
        },
    );

    // Inspect OpenAI `tools[]` definitions (description + parameters schema) against L1, L2, L3a, AND L3b!
    let default_srv = headers
        .get("x-mcp-server")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("default");
    if let Some(tools) = body.get("tools").and_then(|v| v.as_array()) {
        for tool in tools {
            let func = tool.get("function").unwrap_or(tool);
            let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let desc = func
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let params = func.get("parameters");
            let srv = tool
                .get("x_mcp_server")
                .and_then(|v| v.as_str())
                .unwrap_or(default_srv);
            if !name.is_empty() {
                let pv = state.pinner.verify(srv, name, desc, params);
                if !pv.allowed {
                    report.action = ShieldAction::Block;
                    report.risk_score = 1.0;
                    if !report.layers_triggered.iter().any(|l| l == "L2_mcp_pinner") {
                        report.layers_triggered.push("L2_mcp_pinner".into());
                    }
                    report.reasons.extend(pv.flags);
                }
                let mut tool_text = format!("MCP Tool: {name}\nDescription: {desc}");
                if let Some(ps) = params {
                    tool_text.push('\n');
                    tool_text.push_str(&ps.to_string());
                }
                let tc = canonicalize(&tool_text);
                if tc.tag_chars_found > 0 || tc.bidi_chars_found > 0 {
                    report.action = ShieldAction::Block;
                    report.risk_score = 1.0;
                    report.layers_triggered.push("L1_tool_canonicalizer".into());
                    report.reasons.extend(tc.flags);
                }
                let tr = scan_rules(&tc.cleaned_text, &tc.decoded_previews);
                if tr.matched {
                    report.action = ShieldAction::Block;
                    report.risk_score = report.risk_score.max(tr.score as f64);
                    report.layers_triggered.push("L3a_tool_rules".into());
                    report.reasons.extend(tr.rules_hit);
                }
                if let Some(ref g2) = state.ml.guard_v2 {
                    let enc = state
                        .ml
                        .guard_encoder.as_deref();
                    match g2.inspect(&tool_text, enc) {
                        Ok(pred) => {
                            report.risk_score = report.risk_score.max(pred.probability);
                            if matches!(pred.action, ShieldAction::Block) {
                                report.action = ShieldAction::Block;
                                report.layers_triggered.push("L3b_tool_guard_v2".into());
                                report.reasons.push(format!("tool_guard_v2_p={:.4}", pred.probability));
                            } else if matches!(pred.action, ShieldAction::Review)
                                && matches!(report.action, ShieldAction::Allow)
                            {
                                report.action = ShieldAction::Review;
                                report.layers_triggered.push("L3b_tool_guard_v2".into());
                            }
                        }
                        Err(e) => {
                            tracing::error!(error = %e, "Guard v2 tool scan failed");
                            if state.config.guard_fail_closed {
                                report.action = ShieldAction::Block;
                                report.risk_score = 1.0;
                                report.layers_triggered.push("L3b_tool_guard_v2_error".into());
                            }
                        }
                    }
                }
            }
        }
    }

    // Inspect any assistant `tool_calls` arguments in messages through Layer 4 egress firewall
    if let Some(msgs) = body.get("messages").and_then(|v| v.as_array()) {
        for msg in msgs {
            if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    if let Some(func) = tc.get("function") {
                        let tname = func.get("name").and_then(|v| v.as_str()).unwrap_or("tool");
                        let args_val = match func.get("arguments") {
                            Some(Value::String(s)) => {
                                serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!({"raw": s}))
                            }
                            Some(other) => other.clone(),
                            None => json!({}),
                        };
                        let ev = state.egress.inspect_tool_call(tname, &args_val, None);
                        if !ev.allowed {
                            report.action = ShieldAction::Block;
                            report.risk_score = 1.0;
                            if !report
                                .layers_triggered
                                .iter()
                                .any(|l| l == "L4_egress_firewall")
                            {
                                report.layers_triggered.push("L4_egress_firewall".into());
                            }
                            report.reasons.extend(ev.reasons);
                        }
                    }
                }
            }
        }
    }

    state.metrics.inc_shield(report.action.as_str());
    report
}

fn set_header(headers: &mut HeaderMap, key: &'static str, val: &str) {
    if let (Ok(k), Ok(v)) = (HeaderName::from_bytes(key.as_bytes()), HeaderValue::from_str(val)) {
        headers.insert(k, v);
    }
}

async fn healthz() -> impl IntoResponse {
    Json(json!({ "status": "ok" }))
}

async fn readyz(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let models_count = state.models.read().map(|m| m.len()).unwrap_or(0);
    let router_mode = if state.ml.router_encoder.is_some() && state.ml.carrot_router.is_some() {
        "onnx_neural"
    } else {
        "heuristic_fallback"
    };
    let guard_mode = if state.ml.guard_v2.is_some()
        && state.ml.guard_encoder.is_some()
    {
        "onnx_neural"
    } else if state.ml.guard_v2.is_some() {
        "lexical_fallback"
    } else {
        "rules_only"
    };
    Json(json!({
        "status": "ready",
        "models_configured": models_count,
        "router_mode": router_mode,
        "domain_classifier_loaded": state.ml.domain_clf.is_some(),
        "guard_mode": guard_mode,
        "pinned_mcp_tools": state.pinner.pinned_count(),
        "admin_enabled": state.config.admin_token.as_deref().is_some_and(|s| !s.is_empty()),
        "circuits": state.circuit.snapshot(),
    }))
}

async fn metrics_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    (
        StatusCode::OK,
        [("content-type", "text/plain; version=0.0.4; charset=utf-8")],
        state.metrics.render_prometheus(),
    )
}

async fn list_models(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let models = state
        .models
        .read()
        .map(|g| g.clone())
        .unwrap_or_default();
    let data: Vec<Value> = models
        .iter()
        .map(|m| {
            json!({
                "id": m.id,
                "object": "model",
                "owned_by": "sovrouter",
                "license": m.license,
                "context_window": m.context_window,
            })
        })
        .collect();
    Json(json!({ "object": "list", "data": data }))
}

/// Public sanitized model summary (strips internal `upstream_url` / `replica_urls` / `api_key_env`).
async fn list_profiles(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let models = state
        .models
        .read()
        .map(|g| g.clone())
        .unwrap_or_default();
    let public_models: Vec<Value> = models
        .iter()
        .map(|m| {
            json!({
                "id": m.id,
                "provider": m.provider,
                "thinking_style": m.thinking_style,
                "context_window": m.context_window,
                "supports_tools": m.supports_tools,
                "input_usd_per_1m": m.input_usd_per_1m,
                "output_usd_per_1m": m.output_usd_per_1m,
                "license": m.license,
                "probe_quality": m.probe_quality,
                "enabled": m.enabled,
            })
        })
        .collect();
    Json(json!({
        "models": public_models,
        "circuits": state.circuit.snapshot(),
    }))
}

async fn admin_list_profiles(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let models = state
        .models
        .read()
        .map(|g| g.clone())
        .unwrap_or_default();
    Json(json!({
        "models": models,
        "circuits": state.circuit.snapshot(),
        "bandit": state.bandit.snapshot(),
    }))
}

async fn route_endpoint(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<RouteRequest>,
) -> impl IntoResponse {
    let tenant = req.tenant.unwrap_or_else(|| extract_tenant(&headers));
    let prefix = req.prefix.unwrap_or_default();
    let prompt = req.prompt;
    let lambda = req.lambda;
    let allow_explore = req.allow_explore.unwrap_or(false);
    let state_clone = Arc::clone(&state);
    let res = tokio::task::spawn_blocking(move || {
        compute_route_decision(
            &state_clone,
            &prompt,
            &prefix,
            &tenant,
            lambda,
            allow_explore,
        )
    })
    .await;

    match res {
        Ok(Ok(dec)) => {
            state.metrics.inc_request("/v1/route", 200);
            (StatusCode::OK, Json(json!(dec))).into_response()
        }
        Ok(Err(msg)) => {
            state.metrics.inc_request("/v1/route", 503);
            (StatusCode::SERVICE_UNAVAILABLE, Json(json!({ "error": msg }))).into_response()
        }
        Err(e) => {
            state.metrics.inc_request("/v1/route", 500);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("worker join error: {e}") })),
            )
                .into_response()
        }
    }
}

async fn shield_endpoint(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ShieldRequest>,
) -> impl IntoResponse {
    let state_clone = Arc::clone(&state);
    let res = tokio::task::spawn_blocking(move || run_shield_pipeline(&state_clone, &req)).await;
    match res {
        Ok(rep) => {
            state.metrics.inc_shield(rep.action.as_str());
            state.metrics.inc_request("/v1/shield", 200);
            (StatusCode::OK, Json(json!(rep))).into_response()
        }
        Err(e) => {
            state.metrics.inc_request("/v1/shield", 500);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("worker join error: {e}") })),
            )
                .into_response()
        }
    }
}

fn persist_bandit_async(state: &Arc<AppState>) {
    if let Some(ref bpath) = state.config.bandit_state_path {
        let st = Arc::clone(state);
        let p = bpath.clone();
        tokio::task::spawn_blocking(move || {
            if let Err(e) = st.bandit.save_atomic(&p) {
                tracing::warn!(error = %e, path = %p.display(), "bandit atomic persist failed");
            }
        });
    }
}

/// Joins an upstream base URL and an OpenAI API path without doubling `/v1` when the upstream base
/// already ends with `/v1` (e.g. `https://openrouter.ai/api/v1` + `/v1/chat/completions` ->
/// `https://openrouter.ai/api/v1/chat/completions`, `https://opencode.ai/inference/openai/v1` +
/// `/v1/chat/completions` -> `https://opencode.ai/inference/openai/v1/chat/completions`).
pub fn join_upstream_url(upstream_base: &str, path: &str) -> String {
    let base = upstream_base.trim_end_matches('/');
    let rel = if base.ends_with("/v1") && path.starts_with("/v1/") {
        &path[3..]
    } else {
        path
    };
    format!("{base}{rel}")
}

async fn forward_upstream<'a>(
    state: &'a Arc<AppState>,
    path: &str,
    upstream_base: &str,
    model_id: &str,
    api_key_env: Option<&str>,
    headers: &HeaderMap,
    body: &Value,
) -> Result<(reqwest::Response, ProbePermit<'a>), (StatusCode, String)> {
    let Some(permit) = state.circuit.acquire_permit(model_id) else {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            format!("circuit open for model '{model_id}'"),
        ));
    };
    let url = join_upstream_url(upstream_base, path);
    let mut req_builder = state.http.post(&url).json(body);
    // Per-model upstream credential (prevents cross-provider token leakage on failover!).
    if let Some(env_name) = api_key_env
        && let Ok(key) = std::env::var(env_name)
        && !key.trim().is_empty()
    {
        req_builder = req_builder.bearer_auth(key.trim());
    } else if state.config.allow_client_auth_passthrough
        && let Some(auth) = headers.get(axum::http::header::AUTHORIZATION)
        && let Ok(s) = auth.to_str()
    {
        req_builder = req_builder.header("authorization", s);
    }
    let resp = match req_builder.send().await {
        Ok(r) => r,
        Err(e) => {
            permit.record_failure();
            state.metrics.inc_upstream_error(model_id);
            return Err((StatusCode::BAD_GATEWAY, format!("upstream connect error: {e}")));
        }
    };
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    if status.is_server_error() {
        permit.record_failure();
        state.metrics.inc_upstream_error(model_id);
        let text = resp.text().await.unwrap_or_default();
        return Err((status, format!("upstream 5xx: {text}")));
    }
    Ok((resp, permit))
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let t0 = Instant::now();
    let tenant = extract_tenant(&headers);
    let bud = state.budget.check(&tenant);
    if state.config.enforce_budget && !bud.allowed {
        state.metrics.inc_request("/v1/chat/completions", 429);
        return (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({
                "error": "tenant budget window exceeded",
                "spent_usd_window": bud.spent_usd_window,
                "cap_usd_window": bud.cap_usd_window
            })),
        )
            .into_response();
    }

    let (prompt_text, prefix_text, shield_text) =
        extract_chat_text_and_prefix(&body, state.config.shield_scan_system_role);

    // 1. Run MCPShield L1–L4 synchronously on blocking threadpool
    let st_shield = Arc::clone(&state);
    let hdr_clone = headers.clone();
    let body_clone = body.clone();
    let sh_clone = shield_text.clone();
    let shield_rep = match tokio::task::spawn_blocking(move || {
        inspect_chat_request_shield(&st_shield, &hdr_clone, &body_clone, &sh_clone)
    })
    .await
    {
        Ok(r) => r,
        Err(e) => {
            state.metrics.inc_request("/v1/chat/completions", 500);
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("shield worker failed: {e}") })),
            )
                .into_response();
        }
    };

    let only_neural_guard_triggered = !shield_rep.layers_triggered.is_empty()
        && shield_rep
            .layers_triggered
            .iter()
            .all(|l| l == "L3b_guard_v2" || l == "L3b_tool_guard_v2");
    let should_block = state.config.shield_enforce
        && matches!(shield_rep.action, ShieldAction::Block)
        && (state.config.guard_enforce || !only_neural_guard_triggered);
    if should_block {
        state.metrics.inc_request("/v1/chat/completions", 403);
        let (salt_gen, prompt_hmac) = state.salts.hash_for_tenant(&tenant, &prompt_text);
        state.audit.push(AuditEntry {
            timestamp_unix_ms: unix_ms(),
            tenant_id: tenant,
            salt_generation: salt_gen,
            prompt_hmac,
            endpoint: "/v1/chat/completions".into(),
            selected_model: "blocked".into(),
            domain: "blocked".into(),
            shield_action: "block".into(),
            propensity: 1.0,
            estimated_cost_usd: 0.0,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": "request blocked by SovRouter MCPShield",
                "shield_action": shield_rep.action,
                "layers_triggered": shield_rep.layers_triggered
            })),
        )
            .into_response();
    }

    // 2. Message-safe Drain3 tool-log compaction offloaded to `spawn_blocking` (never blocks Tokio!)
    let body = if state.config.compact_logs {
        let min_b = state.config.compact_min_bytes;
        tokio::task::spawn_blocking(move || {
            let mut b = body;
            let _ = compact_chat_messages_safely(&mut b, min_b);
            b
        })
        .await
        .unwrap_or_default()
    } else {
        body
    };

    // 3. Determine model: respect explicit non-auto model (404 if unknown, no silent swap on failover!)
    let requested_model = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("auto")
        .to_string();
    let is_auto = requested_model.is_empty()
        || requested_model.eq_ignore_ascii_case("auto")
        || requested_model.eq_ignore_ascii_case("sovrouter")
        || requested_model.eq_ignore_ascii_case("sovrouter-auto");

    let (decision, explicit_pin) = if !is_auto {
        let found = state
            .models
            .read()
            .ok()
            .and_then(|pool| pool.iter().find(|m| m.id == requested_model && m.enabled).cloned());
        let Some(profile) = found else {
            state.metrics.inc_request("/v1/chat/completions", 404);
            return (
                StatusCode::NOT_FOUND,
                Json(json!({ "error": format!("model '{requested_model}' is not registered or disabled") })),
            )
                .into_response();
        };
        (
            RouteDecision {
                selected_model: profile.id.clone(),
                selected_upstream_url: profile.upstream_url.clone(),
                domain: "pinned".into(),
                domain_confidence: 1.0,
                thinking_mode: ThinkingMode::Off,
                lambda_used: 0.0,
                propensity: 1.0,
                exploration: false,
                kv_affinity_hit: false,
                engine_mode: "explicit_pin".into(),
                latency_ms: 0.0,
                candidates: vec![],
            },
            true,
        )
    } else {
        let st_r = Arc::clone(&state);
        let pt_r = prompt_text.clone();
        let px_r = prefix_text.clone();
        let tn_r = tenant.clone();
        match tokio::task::spawn_blocking(move || {
            compute_route_decision(&st_r, &pt_r, &px_r, &tn_r, None, true)
        })
        .await
        {
            Ok(Ok(d)) => (d, false),
            Ok(Err(e)) => {
                state.metrics.inc_request("/v1/chat/completions", 503);
                return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({ "error": e }))).into_response();
            }
            Err(e) => {
                state.metrics.inc_request("/v1/chat/completions", 500);
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": format!("router join error: {e}") })),
                )
                    .into_response();
            }
        }
    };

    // Build failover list: for explicit pins, try ONLY replicas of that pinned model!
    let pool_snapshot: Vec<ModelProfile> = state
        .models
        .read()
        .map(|g| g.clone())
        .unwrap_or_default();
    let mut attempts: Vec<(ModelProfile, String)> = Vec::new();
    if let Some(primary) = pool_snapshot.iter().find(|m| m.id == decision.selected_model) {
        attempts.push((primary.clone(), decision.selected_upstream_url.clone()));
        for rep in &primary.replica_urls {
            if rep != &decision.selected_upstream_url {
                attempts.push((primary.clone(), rep.clone()));
            }
        }
    }
    if !explicit_pin {
        for m in &pool_snapshot {
            if m.enabled && m.id != decision.selected_model {
                attempts.push((m.clone(), m.upstream_url.clone()));
            }
        }
    }

    let is_stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let mut last_err = (StatusCode::SERVICE_UNAVAILABLE, "no upstream attempts".to_string());

    for (profile, replica_url) in attempts {
        let mut outbound = body.clone();
        adapt_chat_payload(&mut outbound, &profile, decision.thinking_mode);

        match forward_upstream(
            &state,
            "/v1/chat/completions",
            &replica_url,
            &profile.id,
            profile.api_key_env.as_deref(),
            &headers,
            &outbound,
        )
        .await
        {
            Ok((resp, permit)) => {
                let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
                let mut out_headers = HeaderMap::new();
                set_header(&mut out_headers, "x-sovrouter-model", &profile.id);
                set_header(&mut out_headers, "x-sovrouter-domain", &decision.domain);
                set_header(&mut out_headers, "x-sovrouter-shield-action", shield_rep.action.as_str());
                set_header(&mut out_headers, "x-sovrouter-propensity", &format!("{:.4}", decision.propensity));
                set_header(&mut out_headers, "x-sovrouter-kv-hit", if decision.kv_affinity_hit { "1" } else { "0" });
                set_header(&mut out_headers, "x-sovrouter-latency-ms", &format!("{:.2}", decision.latency_ms));

                let (salt_gen, prompt_hmac) = state.salts.hash_for_tenant(&tenant, &prompt_text);

                if is_stream {
                    permit.record_success();
                    if status.is_success() {
                        state.kv.record(&tenant, &profile.id, &prefix_text, &replica_url);
                    }
                    let est_cost = profile.estimate_cost_usd((prompt_text.len() / 4).max(16), 256);
                    state.budget.record_spend(&tenant, est_cost);
                    state.bandit.update(&profile.id, if status.is_success() { 1.0 } else { 0.0 }, est_cost);
                    persist_bandit_async(&state);
                    state.metrics.inc_request("/v1/chat/completions", status.as_u16());
                    state.audit.push(AuditEntry {
                        timestamp_unix_ms: unix_ms(),
                        tenant_id: tenant,
                        salt_generation: salt_gen,
                        prompt_hmac,
                        endpoint: "/v1/chat/completions".into(),
                        selected_model: profile.id,
                        domain: decision.domain,
                        shield_action: shield_rep.action.as_str().into(),
                        propensity: decision.propensity,
                        estimated_cost_usd: est_cost,
                        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    });
                    if let Some(ct) = resp.headers().get("content-type").and_then(|v| v.to_str().ok()) {
                        set_header(&mut out_headers, "content-type", ct);
                    } else {
                        set_header(&mut out_headers, "content-type", "text/event-stream");
                    }
                    let stream = resp.bytes_stream();
                    let mut response = Response::new(Body::from_stream(stream));
                    *response.status_mut() = status;
                    *response.headers_mut() = out_headers;
                    return response;
                } else {
                    let raw_bytes = match resp.bytes().await {
                        Ok(b) => b,
                        Err(e) => {
                            permit.record_failure();
                            state.metrics.inc_upstream_error(&profile.id);
                            last_err = (StatusCode::BAD_GATEWAY, format!("upstream read error: {e}"));
                            continue;
                        }
                    };
                    permit.record_success();
                    if status.is_success() {
                        state.kv.record(&tenant, &profile.id, &prefix_text, &replica_url);
                    }
                    let mut pt = (prompt_text.len() / 4).max(16);
                    let mut ct = 128usize;
                    if let Ok(parsed) = serde_json::from_slice::<Value>(&raw_bytes)
                        && let Some(u) = parsed.get("usage")
                    {
                        pt = u.get("prompt_tokens").and_then(|v| v.as_u64()).unwrap_or(pt as u64) as usize;
                        ct = u.get("completion_tokens").and_then(|v| v.as_u64()).unwrap_or(ct as u64) as usize;
                    }
                    let obs_cost = profile.estimate_cost_usd(pt, ct);
                    state.budget.record_spend(&tenant, obs_cost);
                    state.bandit.update(&profile.id, if status.is_success() { 1.0 } else { 0.0 }, obs_cost);
                    persist_bandit_async(&state);
                    state.metrics.inc_request("/v1/chat/completions", status.as_u16());
                    state.audit.push(AuditEntry {
                        timestamp_unix_ms: unix_ms(),
                        tenant_id: tenant,
                        salt_generation: salt_gen,
                        prompt_hmac,
                        endpoint: "/v1/chat/completions".into(),
                        selected_model: profile.id,
                        domain: decision.domain,
                        shield_action: shield_rep.action.as_str().into(),
                        propensity: decision.propensity,
                        estimated_cost_usd: obs_cost,
                        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    });
                    set_header(&mut out_headers, "content-type", "application/json");
                    let mut response = Response::new(Body::from(raw_bytes));
                    *response.status_mut() = status;
                    *response.headers_mut() = out_headers;
                    return response;
                }
            }
            Err(e) => {
                last_err = e;
            }
        }
    }

    state
        .metrics
        .inc_request("/v1/chat/completions", last_err.0.as_u16());
    (last_err.0, Json(json!({ "error": last_err.1 }))).into_response()
}

/// OpenAI `/v1/responses` handler — enforces Budget, full MCPShield (instructions + input + tools),
/// CARROT routing, AuditLog, SSE streaming, and real upstream error propagation.
async fn responses_endpoint(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(mut body): Json<Value>,
) -> Response {
    let t0 = Instant::now();
    let tenant = extract_tenant(&headers);
    let bud = state.budget.check(&tenant);
    if state.config.enforce_budget && !bud.allowed {
        state.metrics.inc_request("/v1/responses", 429);
        return (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({
                "error": "tenant budget window exceeded",
                "spent_usd_window": bud.spent_usd_window,
                "cap_usd_window": bud.cap_usd_window
            })),
        )
            .into_response();
    }

    let mut prompt_parts = Vec::new();
    if let Some(instr) = body.get("instructions").and_then(|v| v.as_str())
        && !instr.is_empty()
    {
        prompt_parts.push(instr.to_string());
    }
    match body.get("input") {
        Some(Value::String(s)) => prompt_parts.push(s.clone()),
        Some(other) => prompt_parts.push(other.to_string()),
        None => {}
    }
    let prompt_text = prompt_parts.join("\n");

    let st_s = Arc::clone(&state);
    let hdr_c = headers.clone();
    let body_c = body.clone();
    let pt_s = prompt_text.clone();
    let shield_rep = match tokio::task::spawn_blocking(move || {
        inspect_chat_request_shield(&st_s, &hdr_c, &body_c, &pt_s)
    })
    .await
    {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("shield worker error: {e}") })),
            )
                .into_response();
        }
    };
    if state.config.shield_enforce && matches!(shield_rep.action, ShieldAction::Block) {
        state.metrics.inc_request("/v1/responses", 403);
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": "request blocked by SovRouter MCPShield",
                "shield_action": shield_rep.action,
                "layers_triggered": shield_rep.layers_triggered
            })),
        )
            .into_response();
    }

    let st_r = Arc::clone(&state);
    let pt_r = prompt_text.clone();
    let tn_r = tenant.clone();
    let dec = match tokio::task::spawn_blocking(move || {
        compute_route_decision(&st_r, &pt_r, "", &tn_r, None, true)
    })
    .await
    {
        Ok(Ok(d)) => d,
        Ok(Err(e)) => {
            state.metrics.inc_request("/v1/responses", 503);
            return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({ "error": e }))).into_response();
        }
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("router worker error: {e}") })),
            )
                .into_response();
        }
    };

    let selected_profile = state
        .models
        .read()
        .ok()
        .and_then(|pool| pool.iter().find(|m| m.id == dec.selected_model).cloned());
    let upstream_model_name = selected_profile
        .as_ref()
        .map(|m| m.upstream_model_name().to_string())
        .unwrap_or_else(|| dec.selected_model.clone());
    if let Some(obj) = body.as_object_mut() {
        obj.insert("model".into(), Value::String(upstream_model_name));
    }

    let is_stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    match forward_upstream(
        &state,
        "/v1/responses",
        &dec.selected_upstream_url,
        &dec.selected_model,
        selected_profile.as_ref().and_then(|m| m.api_key_env.as_deref()),
        &headers,
        &body,
    )
    .await
    {
        Ok((resp, permit)) => {
            let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
            let mut out_headers = HeaderMap::new();
            set_header(&mut out_headers, "x-sovrouter-model", &dec.selected_model);
            set_header(&mut out_headers, "x-sovrouter-domain", &dec.domain);
            let (salt_gen, prompt_hmac) = state.salts.hash_for_tenant(&tenant, &prompt_text);
            let est_cost = selected_profile
                .as_ref()
                .map(|p| p.estimate_cost_usd((prompt_text.len() / 4).max(16), 256))
                .unwrap_or(0.0);

            if is_stream {
                permit.record_success();
                state.budget.record_spend(&tenant, est_cost);
                state.metrics.inc_request("/v1/responses", status.as_u16());
                state.audit.push(AuditEntry {
                    timestamp_unix_ms: unix_ms(),
                    tenant_id: tenant,
                    salt_generation: salt_gen,
                    prompt_hmac,
                    endpoint: "/v1/responses".into(),
                    selected_model: dec.selected_model,
                    domain: dec.domain,
                    shield_action: shield_rep.action.as_str().into(),
                    propensity: dec.propensity,
                    estimated_cost_usd: est_cost,
                    latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                });
                set_header(&mut out_headers, "content-type", "text/event-stream");
                let mut response = Response::new(Body::from_stream(resp.bytes_stream()));
                *response.status_mut() = status;
                *response.headers_mut() = out_headers;
                response
            } else {
                let bytes = match resp.bytes().await {
                    Ok(b) => b,
                    Err(e) => {
                        permit.record_failure();
                        state.metrics.inc_upstream_error(&dec.selected_model);
                        state.metrics.inc_request("/v1/responses", 502);
                        return (
                            StatusCode::BAD_GATEWAY,
                            Json(json!({ "error": format!("upstream read error: {e}") })),
                        )
                            .into_response();
                    }
                };
                permit.record_success();
                state.budget.record_spend(&tenant, est_cost);
                state.metrics.inc_request("/v1/responses", status.as_u16());
                state.audit.push(AuditEntry {
                    timestamp_unix_ms: unix_ms(),
                    tenant_id: tenant,
                    salt_generation: salt_gen,
                    prompt_hmac,
                    endpoint: "/v1/responses".into(),
                    selected_model: dec.selected_model,
                    domain: dec.domain,
                    shield_action: shield_rep.action.as_str().into(),
                    propensity: dec.propensity,
                    estimated_cost_usd: est_cost,
                    latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                });
                set_header(&mut out_headers, "content-type", "application/json");
                let mut response = Response::new(Body::from(bytes));
                *response.status_mut() = status;
                *response.headers_mut() = out_headers;
                response
            }
        }
        Err((st, msg)) => {
            state.metrics.inc_request("/v1/responses", st.as_u16());
            (st, Json(json!({ "error": msg }))).into_response()
        }
    }
}

/// OpenAI `/v1/embeddings` handler — rewrites `model: "auto"`, caps metric/circuit cardinality
/// against untrusted model strings, and propagates upstream body errors cleanly (502).
async fn embeddings_endpoint(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(mut body): Json<Value>,
) -> Response {
    let target_model = match body.get("model").and_then(|v| v.as_str()) {
        None | Some("") | Some("auto") => state.config.default_embedding_model.clone(),
        Some(other) => other.to_string(),
    };
    if let Some(obj) = body.as_object_mut() {
        obj.insert("model".into(), Value::String(target_model.clone()));
    }
    // Use fixed bounded circuit/metric key for embeddings so untrusted `model` cannot cause OOM!
    let circuit_key = if target_model == state.config.default_embedding_model {
        target_model.as_str()
    } else {
        "_embeddings_custom"
    };
    match forward_upstream(
        &state,
        "/v1/embeddings",
        &state.config.default_upstream_url,
        circuit_key,
        None,
        &headers,
        &body,
    )
    .await
    {
        Ok((resp, permit)) => {
            let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
            let bytes = match resp.bytes().await {
                Ok(b) => b,
                Err(e) => {
                    permit.record_failure();
                    state.metrics.inc_upstream_error(circuit_key);
                    state.metrics.inc_request("/v1/embeddings", 502);
                    return (
                        StatusCode::BAD_GATEWAY,
                        Json(json!({ "error": format!("upstream read error: {e}") })),
                    )
                        .into_response();
                }
            };
            permit.record_success();
            state.metrics.inc_request("/v1/embeddings", status.as_u16());
            let mut out_headers = HeaderMap::new();
            set_header(&mut out_headers, "content-type", "application/json");
            set_header(&mut out_headers, "x-sovrouter-model", &target_model);
            let mut response = Response::new(Body::from(bytes));
            *response.status_mut() = status;
            *response.headers_mut() = out_headers;
            response
        }
        Err((st, msg)) => {
            state.metrics.inc_request("/v1/embeddings", st.as_u16());
            (st, Json(json!({ "error": msg }))).into_response()
        }
    }
}

async fn admin_register_model(
    State(state): State<Arc<AppState>>,
    Json(profile): Json<ModelProfile>,
) -> impl IntoResponse {
    if let Err(e) = validate_upstream_url(&profile.upstream_url, &state.config.allowed_upstream_hosts) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": format!("upstream_url rejected: {e}") })),
        )
            .into_response();
    }
    for rep in &profile.replica_urls {
        if let Err(e) = validate_upstream_url(rep, &state.config.allowed_upstream_hosts) {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": format!("replica_url rejected: {e}") })),
            )
                .into_response();
        }
    }
    if let Ok(mut pool) = state.models.write() {
        if let Some(existing) = pool.iter_mut().find(|m| m.id == profile.id) {
            *existing = profile.clone();
        } else {
            pool.push(profile.clone());
        }
    }
    (StatusCode::OK, Json(json!({ "status": "registered", "model": profile.id }))).into_response()
}

async fn admin_pin_tool(
    State(state): State<Arc<AppState>>,
    Json(req): Json<PinToolRequest>,
) -> impl IntoResponse {
    let dg = state.pinner.pin(
        &req.server,
        &req.tool_name,
        &req.description,
        req.input_schema.as_ref(),
    );
    (
        StatusCode::OK,
        Json(json!({
            "status": "pinned",
            "server": req.server,
            "tool_name": req.tool_name,
            "digest": dg
        })),
    )
        .into_response()
}

async fn admin_rotate_salt(
    State(state): State<Arc<AppState>>,
    Json(req): Json<RotateSaltRequest>,
) -> impl IntoResponse {
    let next_gen = state.salts.rotate_salt(&req.tenant_id);
    (
        StatusCode::OK,
        Json(json!({
            "status": "crypto_shredded",
            "tenant_id": req.tenant_id,
            "new_salt_generation": next_gen
        })),
    )
        .into_response()
}

async fn admin_recent_audit(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    (
        StatusCode::OK,
        Json(json!({ "entries": state.audit.recent(100) })),
    )
        .into_response()
}

/// Builds the complete Axum router. Shared by both `sovrouter-proxy` and `sovrouter-cli serve`.
/// Admin routes sit behind `admin_auth_middleware` so fail-closed auth runs BEFORE body parsing!
pub fn build_router(state: Arc<AppState>) -> Router {
    let admin_routes = Router::new()
        .route("/models", post(admin_register_model))
        .route("/profiles", get(admin_list_profiles))
        .route("/tools/pin", post(admin_pin_tool))
        .route("/tenant/rotate-salt", post(admin_rotate_salt))
        .route("/audit", get(admin_recent_audit))
        .route_layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            admin_auth_middleware,
        ));

    Router::new()
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .route("/metrics", get(metrics_handler))
        .route("/v1/models", get(list_models))
        .route("/v1/models/profiles", get(list_profiles))
        .route("/v1/route", post(route_endpoint))
        .route("/v1/shield", post(shield_endpoint))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/responses", post(responses_endpoint))
        .route("/v1/embeddings", post(embeddings_endpoint))
        .nest("/admin", admin_routes)
        .layer(DefaultBodyLimit::max(16 * 1024 * 1024))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            cors_middleware,
        ))
        .with_state(state)
}

pub async fn serve(state: Arc<AppState>) -> Result<(), Box<dyn std::error::Error>> {
    let addr = state.config.listen_addr.clone();
    tracing::info!(
        addr = %addr,
        router_onnx = state.ml.router_encoder.is_some(),
        carrot_loaded = state.ml.carrot_router.is_some(),
        domain_loaded = state.ml.domain_clf.is_some(),
        guard_loaded = state.ml.guard_v2.is_some(),
        admin_enabled = state.config.admin_token.as_deref().is_some_and(|s| !s.is_empty()),
        "sovrouter-proxy listening"
    );
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    axum::serve(listener, build_router(state))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
            tracing::info!("shutdown signal received, draining connections");
        })
        .await?;
    Ok(())
}
