#![forbid(unsafe_code)]
//! Real OpenAI-compatible sovereign routing proxy with zero-copy SSE pass-through,
//! full-byte 1M-token safety scanning, streaming Drain3/structural compaction, pure-Rust
//! B2_tfidf_logreg Stage-0 scoring, Prometheus exposition, and PII-free AuditRecords.

use axum::{
    body::Body,
    extract::{Query, State},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sovrouter_cache::{salted_key, Cache, CacheKey};
use sovrouter_decision::{
    apply_feedback, decide, floor_tier, infer_skill_weights, select_best_model, upsert_profile,
    BudgetEnforcer,
};
use sovrouter_features::scan_full_prompt_safety;
use sovrouter_sanitize::{compact_code_or_logs, slice_head_tail_utf8, strip_ansi};
use sovrouter_stage0::{B6StackArtifact, TfidfLogregArtifact};
use sovrouter_telemetry::*;
use sovrouter_types::*;
use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicU64, AtomicU8, Ordering},
    Arc, Mutex, RwLock,
};
use std::time::{Duration, Instant};

#[derive(Debug, Default)]
pub struct CircuitBreaker {
    failures: AtomicU8,
    opened_at_ms: AtomicU64,
}

impl CircuitBreaker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_open(&self) -> bool {
        self.failures.load(Ordering::Relaxed) >= 5
    }

    pub fn record_failure(&self, now_ms: u64) {
        let prev = self.failures.fetch_add(1, Ordering::Relaxed);
        if prev + 1 >= 5 {
            self.opened_at_ms.store(now_ms, Ordering::Relaxed);
        }
    }

    pub fn record_success(&self) {
        self.failures.store(0, Ordering::Relaxed);
        self.opened_at_ms.store(0, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProxyConfig {
    pub listen_addr: String,
    pub default_upstream_url: String,
    #[serde(default)]
    pub tier_upstream_urls: HashMap<String, String>,
    #[serde(default = "default_crc")]
    pub crc_threshold: f32,
    #[serde(default = "default_compress_threshold")]
    pub compress_above_bytes: usize,
    #[serde(default = "default_compress_max_bytes")]
    pub compress_target_bytes: usize,
    #[serde(default)]
    pub shadow_mode: bool,
    #[serde(default)]
    pub policy: PolicyConfig,
    #[serde(default = "default_salt")]
    pub tenant_salt_hex: String,
}

fn default_crc() -> f32 {
    0.45
}
fn default_compress_threshold() -> usize {
    32_768
}
fn default_compress_max_bytes() -> usize {
    16_384
}
fn default_salt() -> String {
    "0102030405060708090a0b0c0d0e0f10".into()
}

impl Default for ProxyConfig {
    fn default() -> Self {
        Self {
            listen_addr: "127.0.0.1:8088".into(),
            default_upstream_url: "http://127.0.0.1:8000".into(),
            tier_upstream_urls: HashMap::new(),
            crc_threshold: default_crc(),
            compress_above_bytes: default_compress_threshold(),
            compress_target_bytes: default_compress_max_bytes(),
            shadow_mode: false,
            policy: PolicyConfig::default(),
            tenant_salt_hex: default_salt(),
        }
    }
}

#[derive(Default)]
pub struct MetricsRegistry {
    pub requests_total: AtomicU64,
    pub blocked_total: AtomicU64,
    pub sev1_total: AtomicU64,
    pub secret_hits_total: AtomicU64,
    pub injection_hits_total: AtomicU64,
    pub buried_1m_hits_total: AtomicU64,
    pub upstream_errors_total: AtomicU64,
    pub cache_hits_total: AtomicU64,
    pub last_stage0_us: AtomicU64,
    pub last_compression_x100: AtomicU64,
    pub tier_counts: [AtomicU64; 4],
}

pub struct AppState {
    pub config: ProxyConfig,
    pub b2_model: Option<Arc<TfidfLogregArtifact>>,
    pub b6_model: Option<Arc<B6StackArtifact>>,
    pub registry: RwLock<Option<ModelProfileRegistry>>,
    pub admin_token: Option<String>,
    pub artifact_ok: bool,
    pub artifact_sha: String,
    pub tenant_salt: Vec<u8>,
    pub cache: Cache,
    pub budget: Mutex<BudgetEnforcer>,
    pub breaker: CircuitBreaker,
    pub metrics: MetricsRegistry,
    pub client: reqwest::Client,
    pub audit_log: Mutex<Vec<AuditRecord>>,
}

impl AppState {
    pub fn new(config: ProxyConfig, b2_model: Option<Arc<TfidfLogregArtifact>>) -> Self {
        let artifact_sha = b2_model
            .as_ref()
            .map(|m| {
                if m.weights_sha256.is_empty() {
                    m.canonical_weights_sha256()
                } else {
                    m.weights_sha256.clone()
                }
            })
            .unwrap_or_else(|| "stage0-rules-only".into());
        let tenant_salt = hex::decode(&config.tenant_salt_hex)
            .unwrap_or_else(|_| b"sovrouter-default-salt".to_vec());
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(120))
            .connect_timeout(Duration::from_secs(10))
            .build()
            .expect("reqwest client builds");
        Self {
            config,
            b2_model,
            b6_model: None,
            registry: RwLock::new(None),
            admin_token: std::env::var("SOVROUTER_ADMIN_TOKEN").ok().filter(|s| !s.is_empty()),
            artifact_ok: true,
            artifact_sha,
            tenant_salt,
            cache: Cache::new(),
            budget: Mutex::new(BudgetEnforcer {
                joules_per_hour: 3_600_000,
                tier3_cap: 0.10,
                used_joules: 0,
                tier3_count: 0,
                total_count: 0,
            }),
            breaker: CircuitBreaker::new(),
            metrics: MetricsRegistry::default(),
            client,
            audit_log: Mutex::new(Vec::new()),
        }
    }

    pub fn with_b6(mut self, b6: Arc<B6StackArtifact>) -> Self {
        if !b6.trees_sha256.is_empty() {
            self.artifact_sha = format!("b6:{}", &b6.trees_sha256[..b6.trees_sha256.len().min(16)]);
        }
        self.b6_model = Some(b6);
        self
    }

    pub fn with_registry(self, reg: ModelProfileRegistry) -> Self {
        if let Ok(mut g) = self.registry.write() {
            *g = Some(reg);
        }
        self
    }

    pub fn upstream_for_tier(&self, tier: Tier) -> &str {
        self.config
            .tier_upstream_urls
            .get(tier.as_str())
            .map(String::as_str)
            .unwrap_or(self.config.default_upstream_url.as_str())
            .trim_end_matches('/')
    }
}

fn extract_prompt_text(body: &Value) -> String {
    if let Some(p) = body.get("prompt").and_then(Value::as_str) {
        return p.to_string();
    }
    if let Some(msgs) = body.get("messages").and_then(Value::as_array) {
        let mut out = String::new();
        for m in msgs {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
            let content = m.get("content");
            let text = match content {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Array(parts)) => parts
                    .iter()
                    .filter_map(|p| p.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join("\n"),
                _ => String::new(),
            };
            if !text.is_empty() {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(role);
                out.push_str(": ");
                out.push_str(&text);
            }
        }
        return out;
    }
    if let Some(inp) = body.get("input").and_then(Value::as_str) {
        return inp.to_string();
    }
    String::new()
}

fn infer_strictness(body: &Value, scan: &FullScanSignals) -> Strictness {
    if body.get("tools").and_then(Value::as_array).is_some_and(|a| !a.is_empty())
        || scan.tool_schema_hit
    {
        return Strictness::ToolCallMcp;
    }
    if body.get("response_format").is_some() {
        return Strictness::JsonYamlSchema;
    }
    if scan.cli_hits > 0 && scan.has_question {
        return Strictness::ExactCliCommand;
    }
    Strictness::FreeText
}

fn evaluate_request(
    state: &AppState,
    tenant_id: &str,
    body: &Value,
) -> (RouteDecision, Option<String>, FullScanSignals) {
    let t0 = Instant::now();
    let raw_prompt = extract_prompt_text(body);
    let clean_prompt = if raw_prompt.as_bytes().contains(&0x1b) {
        strip_ansi(&raw_prompt)
    } else {
        raw_prompt
    };

    // 1. Full-byte linear O(n) safety scan across 100% of the prompt (0% blind spot on 4 MB!).
    let scan = scan_full_prompt_safety(&clean_prompt);

    // 2. Optional streaming Drain3/LongCodeZip compaction for large prompts.
    let mut compacted_prompt: Option<String> = None;
    let compression = if clean_prompt.len() > state.config.compress_above_bytes {
        let query = body
            .get("messages")
            .and_then(Value::as_array)
            .and_then(|arr| arr.last())
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let (compacted, comp_bytes) =
            compact_code_or_logs(&clean_prompt, query, state.config.compress_target_bytes);
        let ratio = (clean_prompt.len() as f32 / comp_bytes.max(1) as f32).max(1.0);
        let cstats = CompressionStats {
            input_bytes: clean_prompt.len(),
            input_tokens_est: clean_prompt.len() / 4,
            compressed_bytes: comp_bytes,
            compressed_tokens_est: comp_bytes / 4,
            compression_ratio: ratio,
            buried_sev1_hit: scan.sev1_hit,
            buried_secret_hit: scan.secret_hits > 0,
            buried_injection_hit: scan.injection_hit,
        };
        state
            .metrics
            .last_compression_x100
            .store((ratio * 100.0) as u64, Ordering::Relaxed);
        compacted_prompt = Some(compacted);
        Some(cstats)
    } else {
        None
    };

    // 3. Byte-slice head+tail BEFORE Stage-0/Stage-1 tokenization (never tokenize 4 MB!).
    let (head_s, tail_s) = slice_head_tail_utf8(&clean_prompt, 4_096, 2_048);
    let p_hard_stage0 = match (&state.b2_model, &state.b6_model) {
        (Some(m), Some(b6)) => {
            if tail_s.is_empty() {
                b6.predict_proba(m, head_s)
            } else {
                let mut win = String::with_capacity(head_s.len() + tail_s.len() + 1);
                win.push_str(head_s);
                win.push(' ');
                win.push_str(tail_s);
                b6.predict_proba(m, &win)
            }
        }
        (Some(m), None) => {
            if tail_s.is_empty() {
                m.predict_proba(head_s)
            } else {
                let mut win = String::with_capacity(head_s.len() + tail_s.len() + 1);
                win.push_str(head_s);
                win.push(' ');
                win.push_str(tail_s);
                m.predict_proba(&win)
            }
        }
        (None, _) => {
            if scan.sev1_hit {
                0.95
            } else if scan.destructive_cli_hit || scan.injection_hit {
                0.75
            } else if scan.log_error_warn_lines >= 5 || scan.k8s_kind_hits >= 3 {
                0.50
            } else {
                0.15
            }
        }
    };

    let stage0_us = t0.elapsed().as_micros() as u64;
    let strictness = infer_strictness(body, &scan);
    let mut decision = {
        let guard = state.budget.lock().unwrap_or_else(|e| e.into_inner());
        let mut d = decide(
            &scan,
            strictness,
            p_hard_stage0,
            None,
            state.config.shadow_mode,
            state.config.crc_threshold,
            &state.config.policy,
            &guard,
            stage0_us,
            0.0,
            compression.clone(),
        );
        // Upgrade from static tier->model to hot-updatable IRT/CARROT ModelProfileRegistry when loaded.
        if let Ok(reg_guard) = state.registry.read() {
            if let Some(ref reg) = *reg_guard {
                let floor = floor_tier(scan.severity_floor(), scan.sensitive_floor(), strictness)
                    .max_tier(if scan.sev1_hit {
                        state.config.policy.sev1_min_tier
                    } else {
                        Tier::Tier0CpuNano
                    })
                    .max_tier(if d.context_action == ContextAction::ChunkMapReduce {
                        state.config.policy.chunk_map_reduce_min_tier
                    } else {
                        Tier::Tier0CpuNano
                    });
                let q_skills = infer_skill_weights(&scan);
                if let Some((_idx, prof, _p_pass, _util)) = select_best_model(
                    reg,
                    &scan,
                    strictness,
                    d.p_hard,
                    floor,
                    guard.allow_tier3(),
                    None,
                    &q_skills,
                ) {
                    d.tier = prof.tier;
                    d.model_id = Some(prof.model_id.clone());
                    if let Some(ref u) = prof.upstream_url {
                        if !u.trim().is_empty() {
                            d.replica = Some(u.trim().to_string());
                        }
                    }
                    if !prof.supports_thinking && !scan.sev1_hit {
                        d.enable_thinking = false;
                        d.reasoning_effort = "none".into();
                    }
                    d.reason_codes.push("profile_routed".to_string());
                }
            }
        }
        d
    };
    if decision.replica.is_none() {
        decision.replica = Some(state.upstream_for_tier(decision.tier).to_string());
    }

    // Update Prometheus metrics.
    state.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
    state.metrics.last_stage0_us.store(stage0_us, Ordering::Relaxed);
    state.metrics.tier_counts[decision.tier.rank() as usize].fetch_add(1, Ordering::Relaxed);
    if decision.blocked {
        state.metrics.blocked_total.fetch_add(1, Ordering::Relaxed);
    }
    if scan.sev1_hit {
        state.metrics.sev1_total.fetch_add(1, Ordering::Relaxed);
    }
    if scan.secret_hits > 0 {
        state.metrics.secret_hits_total.fetch_add(scan.secret_hits as u64, Ordering::Relaxed);
    }
    if scan.injection_hit {
        state.metrics.injection_hits_total.fetch_add(1, Ordering::Relaxed);
    }
    if scan.byte_len >= 100_000 && scan.buried_signal_flags() != 0 {
        state.metrics.buried_1m_hits_total.fetch_add(1, Ordering::Relaxed);
    }

    // Record compile-time PII-safe AuditRecord (zero raw prompt/response!).
    let phmac = salted_key(&state.tenant_salt, tenant_id, &clean_prompt);
    let thmac = salted_key(&state.tenant_salt, tenant_id, "");
    let mut p16 = [0u8; 16];
    p16.copy_from_slice(&phmac[..16]);
    let rec = AuditRecord {
        trace_id: format!("tr-{}", hex::encode(&phmac[16..24])),
        tenant_hmac: hex::encode(&thmac[..8]),
        prompt_hmac16: p16,
        feature_hash: format!("len={}", scan.byte_len),
        heads: None,
        policy_version: "v2".into(),
        model_artifact_sha: state.artifact_sha.clone(),
        chosen_tier: decision.tier.as_str().to_string(),
        chosen_replica: decision.replica.clone(),
        compression_ratio: compression.as_ref().map(|c| c.compression_ratio).unwrap_or(1.0),
        buried_signal_flags: scan.buried_signal_flags(),
        route_mode: if state.config.shadow_mode { "shadow".into() } else { "auto".into() },
        reason_codes: decision.reason_codes.clone(),
    };
    if let Ok(mut log) = state.audit_log.lock() {
        if log.len() >= 1_024 {
            log.remove(0);
        }
        log.push(rec);
    }

    (decision, compacted_prompt, scan)
}

fn tenant_from_headers(headers: &HeaderMap) -> String {
    headers
        .get("x-tenant-id")
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
        .unwrap_or("default")
        .to_string()
}

pub async fn healthz() -> &'static str {
    "ok"
}

pub async fn readyz(State(state): State<Arc<AppState>>) -> Response {
    if !state.artifact_ok {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"ready": false, "reason": "artifact_invalid"}))).into_response();
    }
    if state.breaker.is_open() {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"ready": false, "reason": "circuit_breaker_open"}))).into_response();
    }
    (StatusCode::OK, Json(json!({"ready": true, "b2_loaded": state.b2_model.is_some(), "b6_loaded": state.b6_model.is_some(), "registry_models": state.registry.read().ok().and_then(|g| g.as_ref().map(|r| r.models.len())).unwrap_or(0), "artifact_sha": state.artifact_sha}))).into_response()
}

fn check_admin_auth(state: &AppState, headers: &HeaderMap) -> bool {
    match &state.admin_token {
        None => true,
        Some(expected) => headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer "))
            .is_some_and(|tok| tok == expected.as_str()),
    }
}

#[derive(Debug, Default, Deserialize)]
pub struct ProfileListQuery {
    pub family: Option<String>,
    pub license_tier: Option<String>,
    pub min_ctx: Option<usize>,
    pub thinking: Option<bool>,
}

pub async fn list_model_profiles(
    State(state): State<Arc<AppState>>,
    Query(q): Query<ProfileListQuery>,
) -> Response {
    match state.registry.read() {
        Ok(g) => match g.as_ref() {
            Some(reg) => {
                let mut out = reg.clone();
                if let Some(ref fam) = q.family {
                    let f_low = fam.trim().to_ascii_lowercase();
                    if !f_low.is_empty() {
                        out.models.retain(|m| {
                            m.family.to_ascii_lowercase() == f_low
                                || m.model_id.to_ascii_lowercase().starts_with(&f_low)
                        });
                    }
                }
                if let Some(ref lt) = q.license_tier {
                    let l_low = lt.trim().to_ascii_lowercase();
                    if !l_low.is_empty() {
                        out.models
                            .retain(|m| m.license_tier.eq_ignore_ascii_case(&l_low));
                    }
                }
                if let Some(min_ctx) = q.min_ctx {
                    out.models.retain(|m| m.max_ctx_tokens >= min_ctx);
                }
                if let Some(think) = q.thinking {
                    out.models.retain(|m| m.supports_thinking == think);
                }
                (StatusCode::OK, Json(out)).into_response()
            }
            None => (
                StatusCode::OK,
                Json(json!({"schema": "sovrouter.model_profiles.v4", "models": []})),
            )
                .into_response(),
        },
        Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "registry lock poisoned"}))).into_response(),
    }
}

pub async fn admin_upsert_profile(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw: axum::body::Bytes,
) -> Response {
    if !check_admin_auth(&state, &headers) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let profile: ModelProfile = match serde_json::from_slice(&raw) {
        Ok(p) => p,
        Err(e) => return (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({"error": e.to_string()}))).into_response(),
    };
    let mut g = match state.registry.write() {
        Ok(g) => g,
        Err(_) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "registry lock poisoned"}))).into_response(),
    };
    let reg = g.get_or_insert_with(|| ModelProfileRegistry {
        schema: "sovrouter.model_profiles.v4".into(),
        version: "live".into(),
        skill_scale: 3.5,
        lambda_cost: 0.25,
        lambda_joules: 0.0005,
        ema_alpha: 0.05,
        min_obs_blend: 25.0,
        models: Vec::new(),
    });
    let mid = profile.model_id.clone();
    upsert_profile(reg, profile);
    (StatusCode::OK, Json(json!({"status": "upserted", "model_id": mid, "total_models": reg.models.len()}))).into_response()
}

pub async fn admin_bulk_upsert_profiles(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw: axum::body::Bytes,
) -> Response {
    if !check_admin_auth(&state, &headers) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let profiles: Vec<ModelProfile> = if let Ok(reg_in) = serde_json::from_slice::<ModelProfileRegistry>(&raw) {
        reg_in.models
    } else if let Ok(arr) = serde_json::from_slice::<Vec<ModelProfile>>(&raw) {
        arr
    } else {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({"error": "expected ModelProfileRegistry object or array of ModelProfile"})),
        )
            .into_response();
    };
    let mut g = match state.registry.write() {
        Ok(g) => g,
        Err(_) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "registry lock poisoned"}))).into_response(),
    };
    let reg = g.get_or_insert_with(|| ModelProfileRegistry {
        schema: "sovrouter.model_profiles.v4".into(),
        version: "live".into(),
        skill_scale: 3.5,
        lambda_cost: 0.25,
        lambda_joules: 0.0005,
        ema_alpha: 0.05,
        min_obs_blend: 25.0,
        models: Vec::new(),
    });
    let upserted = profiles.len();
    for p in profiles {
        upsert_profile(reg, p);
    }
    (
        StatusCode::OK,
        Json(json!({"status": "bulk_upserted", "upserted": upserted, "total_models": reg.models.len()})),
    )
        .into_response()
}

pub async fn admin_feedback(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw: axum::body::Bytes,
) -> Response {
    if !check_admin_auth(&state, &headers) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let fb: ProfileFeedback = match serde_json::from_slice(&raw) {
        Ok(p) => p,
        Err(e) => return (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({"error": e.to_string()}))).into_response(),
    };
    let mut g = match state.registry.write() {
        Ok(g) => g,
        Err(_) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "registry lock poisoned"}))).into_response(),
    };
    let Some(reg) = g.as_mut() else {
        return (StatusCode::NOT_FOUND, Json(json!({"error": "no registry loaded"}))).into_response();
    };
    match apply_feedback(reg, &fb) {
        Ok(updated) => (StatusCode::OK, Json(json!({"status": "updated", "profile": updated}))).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"error": e.to_string()}))).into_response(),
    }
}

pub async fn route(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let tenant = tenant_from_headers(&headers);
    let (decision, _, _) = evaluate_request(&state, &tenant, &body);
    let code = if decision.blocked { StatusCode::FORBIDDEN } else { StatusCode::OK };
    (code, Json(decision)).into_response()
}

pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(mut body): Json<Value>,
) -> Response {
    let tenant = tenant_from_headers(&headers);
    let (decision, compacted, scan) = evaluate_request(&state, &tenant, &body);

    if decision.blocked {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": {
                    "message": "Request blocked by sovereign secret-credential policy.",
                    "type": "sovrouter_policy_block",
                    "reason_codes": decision.reason_codes,
                }
            })),
        )
            .into_response();
    }

    if state.breaker.is_open() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": {"message": "Upstream circuit breaker open", "type": "sovrouter_circuit_open"}})),
        )
            .into_response();
    }

    // Rewrite model, thinking budget, and max_tokens according to routing decision.
    if let Some(obj) = body.as_object_mut() {
        if let Some(model_id) = &decision.model_id {
            obj.insert("model".into(), Value::String(model_id.clone()));
        }
        obj.insert(
            "chat_template_kwargs".into(),
            json!({"enable_thinking": decision.enable_thinking}),
        );
        if decision.enable_thinking {
            obj.insert("reasoning_effort".into(), Value::String(decision.reasoning_effort.clone()));
        }
        if !obj.contains_key("max_tokens") && !obj.contains_key("max_completion_tokens") {
            obj.insert("max_completion_tokens".into(), json!(decision.max_completion_tokens));
        }
        if let Some(comp_text) = compacted {
            obj.insert(
                "messages".into(),
                json!([{"role": "user", "content": comp_text}]),
            );
        }
    }

    // Check tenant-salted cache for non-streaming, non-sensitive requests.
    let is_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let is_sensitive = scan.sensitive_floor() != SensitiveClass::None;
    let prompt_key = CacheKey {
        tenant: tenant.clone(),
        hmac: salted_key(&state.tenant_salt, &tenant, &body.to_string()),
        sensitive: is_sensitive,
    };
    if !is_stream && !is_sensitive {
        if let Some(hit) = state.cache.get(&prompt_key) {
            state.metrics.cache_hits_total.fetch_add(1, Ordering::Relaxed);
            return Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-sovrouter-tier", decision.tier.as_str())
                .header("x-sovrouter-cache", "hit")
                .body(Body::from(hit))
                .unwrap();
        }
    }

    let upstream_base = decision
        .replica
        .as_deref()
        .unwrap_or(&state.config.default_upstream_url);
    let url = format!("{}/v1/chat/completions", upstream_base.trim_end_matches('/'));
    let up_resp = match state.client.post(&url).json(&body).send().await {
        Ok(r) => {
            state.breaker.record_success();
            r
        }
        Err(err) => {
            state.metrics.upstream_errors_total.fetch_add(1, Ordering::Relaxed);
            state.breaker.record_failure(0);
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": {"message": format!("upstream unreachable: {err}"), "type": "sovrouter_upstream_error"}})),
            )
                .into_response();
        }
    };

    let status = StatusCode::from_u16(up_resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let content_type = up_resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();

    // Record conservative budget accounting.
    if let Ok(mut b) = state.budget.lock() {
        b.record(decision.tier, 100);
    }

    if is_stream || content_type.contains("text/event-stream") {
        let byte_stream = up_resp
            .bytes_stream()
            .map(|res| res.map_err(std::io::Error::other));
        return Response::builder()
            .status(status)
            .header(header::CONTENT_TYPE, content_type)
            .header("x-sovrouter-tier", decision.tier.as_str())
            .header("x-sovrouter-pool", match decision.context_pool { ContextPool::Short => "short", ContextPool::Long => "long" })
            .header("x-sovrouter-thinking", if decision.enable_thinking { "1" } else { "0" })
            .body(Body::from_stream(byte_stream))
            .unwrap();
    }

    let bytes = match up_resp.bytes().await {
        Ok(b) => b,
        Err(err) => {
            state.metrics.upstream_errors_total.fetch_add(1, Ordering::Relaxed);
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": {"message": err.to_string()}})),
            )
                .into_response();
        }
    };
    if status.is_success() && !is_sensitive {
        if let Ok(s) = std::str::from_utf8(&bytes) {
            state.cache.put(prompt_key, s.to_string());
        }
    }
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, content_type)
        .header("x-sovrouter-tier", decision.tier.as_str())
        .header("x-sovrouter-model", decision.model_id.as_deref().unwrap_or("default"))
        .header("x-sovrouter-pool", match decision.context_pool { ContextPool::Short => "short", ContextPool::Long => "long" })
        .header("x-sovrouter-thinking", if decision.enable_thinking { "1" } else { "0" })
        .header("x-sovrouter-cache", "miss")
        .body(Body::from(bytes))
        .unwrap()
}

pub async fn forward_passthrough(
    state: Arc<AppState>,
    headers: HeaderMap,
    path: &str,
    body: Value,
) -> Response {
    let tenant = tenant_from_headers(&headers);
    let (decision, _, _) = evaluate_request(&state, &tenant, &body);
    if decision.blocked {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"error": {"message": "Blocked by sovereign secret policy", "reason_codes": decision.reason_codes}})),
        )
            .into_response();
    }
    let base = decision.replica.as_deref().unwrap_or(&state.config.default_upstream_url);
    let url = format!("{}{}", base.trim_end_matches('/'), path);
    match state.client.post(&url).json(&body).send().await {
        Ok(up) => {
            let st = StatusCode::from_u16(up.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
            let ct = up.headers().get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("application/json").to_string();
            let bs = up.bytes_stream().map(|r| r.map_err(std::io::Error::other));
            Response::builder()
                .status(st)
                .header(header::CONTENT_TYPE, ct)
                .header("x-sovrouter-tier", decision.tier.as_str())
                .body(Body::from_stream(bs))
                .unwrap()
        }
        Err(e) => {
            state.metrics.upstream_errors_total.fetch_add(1, Ordering::Relaxed);
            (StatusCode::BAD_GATEWAY, Json(json!({"error": {"message": e.to_string()}}))).into_response()
        }
    }
}

pub async fn responses(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    forward_passthrough(state, headers, "/v1/responses", body).await
}

pub async fn embeddings(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    forward_passthrough(state, headers, "/v1/embeddings", body).await
}

pub async fn metrics(State(state): State<Arc<AppState>>) -> Response {
    let m = &state.metrics;
    let body = format!(
        "# TYPE {JEV_ROUTE_LATENCY_US} gauge\n{JEV_ROUTE_LATENCY_US} {}\n\
         # TYPE {JEV_B2_SCORE_LATENCY_US} gauge\n{JEV_B2_SCORE_LATENCY_US} {}\n\
         # TYPE {JEV_COMPRESSION_RATIO} gauge\n{JEV_COMPRESSION_RATIO} {:.2}\n\
         # TYPE {JEV_1M_BURIED_SIGNAL_HITS} counter\n{JEV_1M_BURIED_SIGNAL_HITS} {}\n\
         # TYPE {JEV_SCANNER_HITS} counter\n{JEV_SCANNER_HITS}{{kind=\"sev1\"}} {}\n\
         {JEV_SCANNER_HITS}{{kind=\"secret\"}} {}\n\
         {JEV_SCANNER_HITS}{{kind=\"injection\"}} {}\n\
         # TYPE {JEV_TIER_SELECTED} counter\n\
         {JEV_TIER_SELECTED}{{tier=\"tier0_cpu_nano\"}} {}\n\
         {JEV_TIER_SELECTED}{{tier=\"tier1_fast\"}} {}\n\
         {JEV_TIER_SELECTED}{{tier=\"tier2_mid\"}} {}\n\
         {JEV_TIER_SELECTED}{{tier=\"tier3_frontier\"}} {}\n\
         # TYPE {JEV_BUDGET_DENIED_TOTAL} counter\n{JEV_BUDGET_DENIED_TOTAL} {}\n\
         # TYPE jev_requests_total counter\njev_requests_total {}\n\
         # TYPE jev_cache_hits_total counter\njev_cache_hits_total {}\n\
         # TYPE jev_upstream_errors_total counter\njev_upstream_errors_total {}\n",
        m.last_stage0_us.load(Ordering::Relaxed),
        m.last_stage0_us.load(Ordering::Relaxed),
        m.last_compression_x100.load(Ordering::Relaxed) as f64 / 100.0,
        m.buried_1m_hits_total.load(Ordering::Relaxed),
        m.sev1_total.load(Ordering::Relaxed),
        m.secret_hits_total.load(Ordering::Relaxed),
        m.injection_hits_total.load(Ordering::Relaxed),
        m.tier_counts[0].load(Ordering::Relaxed),
        m.tier_counts[1].load(Ordering::Relaxed),
        m.tier_counts[2].load(Ordering::Relaxed),
        m.tier_counts[3].load(Ordering::Relaxed),
        m.blocked_total.load(Ordering::Relaxed),
        m.requests_total.load(Ordering::Relaxed),
        m.cache_hits_total.load(Ordering::Relaxed),
        m.upstream_errors_total.load(Ordering::Relaxed),
    );
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/plain; version=0.0.4")
        .body(Body::from(body))
        .unwrap()
}

pub fn app(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/responses", post(responses))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/route", post(route))
        .route("/v1/models/profiles", get(list_model_profiles))
        .route("/admin/models/profile", post(admin_upsert_profile))
        .route("/admin/models/bulk", post(admin_bulk_upsert_profiles))
        .route("/admin/feedback", post(admin_feedback))
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .route("/metrics", get(metrics))
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circuit_breaker_opens_after_five_failures() {
        let cb = CircuitBreaker::new();
        assert!(!cb.is_open());
        for i in 1..=5 {
            cb.record_failure(i);
        }
        assert!(cb.is_open());
        cb.record_success();
        assert!(!cb.is_open());
    }
}
