#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::net::IpAddr;
use thiserror::Error;
use url::Url;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    #[default]
    Vllm,
    Sglang,
    OpenAi,
    OpenRouter,
    OpenCode,
    Mistral,
    Ollama,
    Custom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SovereigntyTier {
    Local,
    Eu,
    Us,
    #[default]
    Global,
}

impl SovereigntyTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Eu => "eu",
            Self::Us => "us",
            Self::Global => "global",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum GuardMode {
    #[default]
    Block,
    Sanitize,
    Escalate,
    Shadow,
}

impl GuardMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Block => "block",
            Self::Sanitize => "sanitize",
            Self::Escalate => "escalate",
            Self::Shadow => "shadow",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PiiRoutingMode {
    #[default]
    Block,
    LocalOnly,
    RedactAndRoute,
    Audit,
}

impl PiiRoutingMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Block => "block",
            Self::LocalOnly => "local_only",
            Self::RedactAndRoute => "redact_and_route",
            Self::Audit => "audit",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingStyle {
    /// Never inject provider-specific reasoning parameters (safe default for standard OpenAI/Mistral endpoints).
    #[default]
    None,
    /// Qwen3 / Nemotron vLLM/SGLang `chat_template_kwargs: { "enable_thinking": bool }`.
    VllmChatTemplate,
    /// OpenAI / gpt-oss / DeepSeek `reasoning_effort: "low" | "medium" | "high"`.
    ReasoningEffort,
    /// Anthropic extended thinking `thinking: { "type": "enabled", "budget_tokens": 2048 | 8192 | 16384 }`.
    AnthropicExtended,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingMode {
    #[default]
    Off,
    Low,
    Medium,
    High,
}

impl ThinkingMode {
    pub fn rank(&self) -> u8 {
        match self {
            Self::Off => 0,
            Self::Low => 1,
            Self::Medium => 2,
            Self::High => 3,
        }
    }

    pub fn clamp_max(self, max: ThinkingMode) -> ThinkingMode {
        if self.rank() > max.rank() {
            max
        } else {
            self
        }
    }

    pub fn clamp_min(self, min: ThinkingMode) -> ThinkingMode {
        if self.rank() < min.rank() {
            min
        } else {
            self
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ShieldAction {
    #[default]
    Allow,
    Review,
    Block,
}

impl ShieldAction {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Allow => "allow",
            Self::Review => "review",
            Self::Block => "block",
        }
    }
}

/// Runtime model profile — populated strictly from loaded artifacts, operator config, or live
/// BULLPEN probe runs. Zero hardcoded synthetic leaderboard priors.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelProfile {
    pub id: String,
    /// Optional upstream model identifier if different from `id`.
    #[serde(default)]
    pub upstream_model: Option<String>,
    /// Primary upstream base URL (e.g. `http://127.0.0.1:8000`).
    pub upstream_url: String,
    /// Optional additional replica URLs for KV-prefix locality affinity.
    #[serde(default)]
    pub replica_urls: Vec<String>,
    #[serde(default)]
    pub provider: ProviderKind,
    #[serde(default)]
    pub thinking_style: ThinkingStyle,
    #[serde(default = "default_context_window")]
    pub context_window: usize,
    #[serde(default)]
    pub supports_tools: bool,
    /// USD per 1M input tokens (operator-configured or empirical benchmark pricing).
    #[serde(default = "default_input_usd")]
    pub input_usd_per_1m: f64,
    /// USD per 1M output tokens.
    #[serde(default = "default_output_usd")]
    pub output_usd_per_1m: f64,
    /// Optional license metadata for sovereign governance auditing.
    #[serde(default)]
    pub license: String,
    /// Optional empirical capability baseline (e.g. from BULLPEN probe or validation split).
    #[serde(default)]
    pub probe_quality: Option<f64>,
    /// Optional 6-domain capability profile (`coding`, `cli_itops`, `science_math`, `reasoning`,
    /// `general_qa`, `long_context`) used by the SynapseGate v7 IRT cold-start head on unseen models.
    #[serde(default)]
    pub capability_scores: Option<HashMap<String, f64>>,
    /// Whether this model emits hidden/explicit reasoning tokens before final content.
    #[serde(default)]
    pub is_reasoning: bool,
    /// Optional `max_tokens` floor applied when `is_reasoning` is true so thinking doesn't starve content.
    #[serde(default)]
    pub min_reasoning_max_tokens: Option<u64>,
    /// Optional model ID alias matching a trained CARROT artifact head (e.g. map OpenRouter's
    /// `anthropic/claude-opus-4.8` to `wmo_routerbench_9`'s `opus-4-8` head without retraining).
    #[serde(default)]
    pub artifact_model_id: Option<String>,
    /// Optional environment variable name holding this model's upstream bearer API key.
    /// Prevents leaking one provider's client `Authorization` token to another provider on failover.
    #[serde(default)]
    pub api_key_env: Option<String>,
    #[serde(default)]
    pub supports_vision: bool,
    #[serde(default)]
    pub supports_json_schema: bool,
    #[serde(default)]
    pub supports_prompt_caching: bool,
    #[serde(default)]
    pub sovereignty: SovereigntyTier,
    #[serde(default)]
    pub is_free: bool,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub cache_read_usd_per_1m: Option<f64>,
    #[serde(default)]
    pub latency_tier: Option<String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_context_window() -> usize {
    131_072
}
fn default_input_usd() -> f64 {
    0.50
}
fn default_output_usd() -> f64 {
    1.50
}
fn default_true() -> bool {
    true
}
fn default_shadow_timeout_ms() -> u64 {
    5_000
}
fn default_max_escalations() -> u32 {
    1
}

impl ModelProfile {
    pub fn upstream_model_name(&self) -> &str {
        self.upstream_model.as_deref().unwrap_or(&self.id)
    }

    pub fn is_free_model(&self) -> bool {
        self.is_free || self.id.ends_with(":free")
    }

    /// Returns `true` for rate-limited cloud `:free` tiers while keeping self-hosted local
    /// GPU / vLLM / SGLang / Ollama models (`$0` API billing) eligible under `exclude_free_tier`.
    pub fn is_cloud_free_tier(&self) -> bool {
        if self.id.ends_with(":free") {
            return true;
        }
        let self_hosted = matches!(self.sovereignty, SovereigntyTier::Local)
            || matches!(
                self.provider,
                ProviderKind::Vllm | ProviderKind::Sglang | ProviderKind::Ollama
            );
        !self_hosted && self.is_free
    }

    pub fn all_replicas(&self) -> Vec<&str> {
        let mut out = Vec::with_capacity(1 + self.replica_urls.len());
        out.push(self.upstream_url.as_str());
        for r in &self.replica_urls {
            if r != &self.upstream_url {
                out.push(r.as_str());
            }
        }
        out
    }

    pub fn estimate_cost_usd(&self, prompt_tokens: usize, completion_tokens: usize) -> f64 {
        self.estimate_cost_usd_f64(prompt_tokens as f64, completion_tokens as f64)
    }

    pub fn estimate_cost_usd_f64(&self, prompt_tokens: f64, completion_tokens: f64) -> f64 {
        (prompt_tokens.max(0.0) / 1_000_000.0) * self.input_usd_per_1m
            + (completion_tokens.max(0.0) / 1_000_000.0) * self.output_usd_per_1m
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PresetConfig {
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub routing_mode: Option<String>,
    #[serde(default)]
    pub lambda: Option<f64>,
    #[serde(default)]
    pub exclude_free_tier: Option<bool>,
    #[serde(default)]
    pub sovereignty_only: Option<Vec<SovereigntyTier>>,
    #[serde(default)]
    pub allow_tags: Option<Vec<String>>,
    #[serde(default)]
    pub deny_tags: Option<Vec<String>>,
    #[serde(default)]
    pub allow_models: Option<Vec<String>>,
    #[serde(default)]
    pub deny_models: Option<Vec<String>>,
    #[serde(default)]
    pub allow_licenses: Option<Vec<String>>,
    #[serde(default)]
    pub max_cost_per_request_usd: Option<f64>,
    #[serde(default)]
    pub max_ttft_ms: Option<f64>,
    #[serde(default)]
    pub latency_weight: Option<f64>,
    #[serde(default)]
    pub session_stickiness_secs: Option<u64>,
    #[serde(default)]
    pub allow_upward_escalation: Option<bool>,
    #[serde(default)]
    pub cascade_verify: Option<bool>,
    #[serde(default)]
    pub response_cache_ttl_secs: Option<u64>,
    #[serde(default)]
    pub compact_logs: Option<bool>,
    #[serde(default)]
    pub compact_min_bytes: Option<usize>,
    #[serde(default)]
    pub auto_prompt_cache: Option<bool>,
    #[serde(default)]
    pub guard_mode: Option<GuardMode>,
    #[serde(default)]
    pub pii_routing: Option<PiiRoutingMode>,
    #[serde(default)]
    pub thinking_max: Option<ThinkingMode>,
    #[serde(default)]
    pub min_context_window: Option<usize>,
    #[serde(default)]
    pub strict_capability_filters: Option<bool>,
}

/// Six built-in operational presets covering common enterprise and FinOps workloads.
pub fn builtin_presets() -> HashMap<String, PresetConfig> {
    let mut m = HashMap::new();
    m.insert(
        "coding-agent".into(),
        PresetConfig {
            description: Some(
                "Sticky high-signal routing for agentic coding with prompt caching and cascade verification."
                    .into(),
            ),
            routing_mode: Some("balanced".into()),
            lambda: Some(0.15),
            exclude_free_tier: Some(true),
            session_stickiness_secs: Some(1800),
            allow_upward_escalation: Some(true),
            cascade_verify: Some(true),
            auto_prompt_cache: Some(true),
            compact_logs: Some(true),
            compact_min_bytes: Some(8192),
            guard_mode: Some(GuardMode::Sanitize),
            pii_routing: Some(PiiRoutingMode::RedactAndRoute),
            thinking_max: Some(ThinkingMode::High),
            min_context_window: Some(32_768),
            strict_capability_filters: Some(true),
            ..Default::default()
        },
    );
    m.insert(
        "sovereign-strict".into(),
        PresetConfig {
            description: Some(
                "EU/local sovereignty-locked routing with permissive open licenses and local-only PII handling."
                    .into(),
            ),
            routing_mode: Some("balanced".into()),
            lambda: Some(0.25),
            exclude_free_tier: Some(true),
            sovereignty_only: Some(vec![SovereigntyTier::Local, SovereigntyTier::Eu]),
            allow_licenses: Some(vec![
                "Apache-2.0".into(),
                "MIT".into(),
                "BSD-3-Clause".into(),
                "Llama".into(),
                "open-weight".into(),
            ]),
            response_cache_ttl_secs: Some(0),
            auto_prompt_cache: Some(false),
            guard_mode: Some(GuardMode::Block),
            pii_routing: Some(PiiRoutingMode::LocalOnly),
            strict_capability_filters: Some(true),
            ..Default::default()
        },
    );
    m.insert(
        "finops-max".into(),
        PresetConfig {
            description: Some(
                "Maximum cost savings using frugal routing, deterministic response caching, and FrugalGPT cascade verification."
                    .into(),
            ),
            routing_mode: Some("frugal".into()),
            lambda: Some(0.85),
            exclude_free_tier: Some(false),
            max_cost_per_request_usd: Some(0.02),
            latency_weight: Some(0.05),
            cascade_verify: Some(true),
            response_cache_ttl_secs: Some(600),
            compact_logs: Some(true),
            compact_min_bytes: Some(4096),
            auto_prompt_cache: Some(true),
            guard_mode: Some(GuardMode::Block),
            pii_routing: Some(PiiRoutingMode::RedactAndRoute),
            thinking_max: Some(ThinkingMode::Low),
            ..Default::default()
        },
    );
    m.insert(
        "sre-logs".into(),
        PresetConfig {
            description: Some(
                "Log and incident triage with aggressive log compaction, long context floor, and secret redaction."
                    .into(),
            ),
            routing_mode: Some("balanced".into()),
            lambda: Some(0.45),
            cascade_verify: Some(true),
            response_cache_ttl_secs: Some(120),
            compact_logs: Some(true),
            compact_min_bytes: Some(2048),
            auto_prompt_cache: Some(true),
            guard_mode: Some(GuardMode::Sanitize),
            pii_routing: Some(PiiRoutingMode::RedactAndRoute),
            thinking_max: Some(ThinkingMode::Medium),
            min_context_window: Some(65_536),
            ..Default::default()
        },
    );
    m.insert(
        "low-latency".into(),
        PresetConfig {
            description: Some(
                "Speed-first routing optimizing TTFT with thinking disabled and response caching enabled."
                    .into(),
            ),
            routing_mode: Some("frugal".into()),
            lambda: Some(0.50),
            max_ttft_ms: Some(1500.0),
            latency_weight: Some(0.60),
            session_stickiness_secs: Some(300),
            cascade_verify: Some(false),
            response_cache_ttl_secs: Some(300),
            auto_prompt_cache: Some(true),
            guard_mode: Some(GuardMode::Block),
            pii_routing: Some(PiiRoutingMode::Block),
            thinking_max: Some(ThinkingMode::Off),
            ..Default::default()
        },
    );
    m.insert(
        "openweight-only".into(),
        PresetConfig {
            description: Some(
                "Restricts traffic to tagged open-weight models with approved permissive licenses."
                    .into(),
            ),
            routing_mode: Some("balanced".into()),
            lambda: Some(0.30),
            exclude_free_tier: Some(false),
            allow_tags: Some(vec!["openweight".into()]),
            allow_licenses: Some(vec![
                "Apache-2.0".into(),
                "MIT".into(),
                "BSD-3-Clause".into(),
                "Llama".into(),
                "Qwen".into(),
                "Gemma".into(),
            ]),
            cascade_verify: Some(true),
            auto_prompt_cache: Some(true),
            guard_mode: Some(GuardMode::Block),
            pii_routing: Some(PiiRoutingMode::LocalOnly),
            strict_capability_filters: Some(true),
            ..Default::default()
        },
    );
    m
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RuleCondition {
    #[serde(default)]
    pub domains: Option<Vec<String>>,
    #[serde(default)]
    pub has_tools: Option<bool>,
    #[serde(default)]
    pub has_vision: Option<bool>,
    #[serde(default)]
    pub has_json_schema: Option<bool>,
    #[serde(default)]
    pub min_tokens: Option<usize>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub guard_actions: Option<Vec<String>>,
    #[serde(default)]
    pub pii_detected: Option<bool>,
    #[serde(default)]
    pub tenants: Option<Vec<String>>,
    #[serde(default)]
    pub header_match: Option<(String, String)>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RuleAction {
    #[serde(default)]
    pub allow_models: Option<Vec<String>>,
    #[serde(default)]
    pub deny_models: Option<Vec<String>>,
    #[serde(default)]
    pub allow_tags: Option<Vec<String>>,
    #[serde(default)]
    pub deny_tags: Option<Vec<String>>,
    #[serde(default)]
    pub sovereignty_only: Option<Vec<SovereigntyTier>>,
    #[serde(default)]
    pub force_model: Option<String>,
    #[serde(default)]
    pub min_context_window: Option<usize>,
    #[serde(default)]
    pub max_cost_per_request_usd: Option<f64>,
    #[serde(default)]
    pub thinking_max: Option<ThinkingMode>,
    #[serde(default)]
    pub thinking_min: Option<ThinkingMode>,
    #[serde(default)]
    pub override_lambda: Option<f64>,
    #[serde(default)]
    pub compact_logs: Option<bool>,
    #[serde(default)]
    pub guard_mode: Option<GuardMode>,
    #[serde(default)]
    pub pii_routing: Option<PiiRoutingMode>,
    #[serde(default)]
    pub exclude_free_tier: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoutingRule {
    pub name: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub when: RuleCondition,
    #[serde(default)]
    pub then: RuleAction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShadowConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub sample_rate: f64,
    #[serde(default = "default_shadow_timeout_ms")]
    pub max_timeout_ms: u64,
}

impl Default for ShadowConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            model: String::new(),
            sample_rate: 0.0,
            max_timeout_ms: default_shadow_timeout_ms(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CascadeConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_true")]
    pub verifier_strict_json: bool,
    #[serde(default = "default_true")]
    pub verifier_check_tools: bool,
    #[serde(default)]
    pub escalate_min_quality: f64,
    #[serde(default = "default_max_escalations")]
    pub max_escalations: u32,
}

impl Default for CascadeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            verifier_strict_json: true,
            verifier_check_tools: true,
            escalate_min_quality: 0.0,
            max_escalations: default_max_escalations(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct PolicyEvalInput {
    pub domain: String,
    pub has_tools: bool,
    pub has_vision: bool,
    pub has_json_schema: bool,
    pub approx_tokens: usize,
    pub guard_action: String,
    pub pii_detected: bool,
    pub tenant_id: String,
    pub headers: HashMap<String, String>,
}

/// Evaluates ordered declarative routing rules and returns all enabled rules whose `when`
/// conditions match `input`.
pub fn evaluate_rules<'a>(
    rules: &'a [RoutingRule],
    input: &PolicyEvalInput,
) -> Vec<&'a RoutingRule> {
    rules
        .iter()
        .filter(|rule| rule.enabled && condition_matches(&rule.when, input))
        .collect()
}

fn condition_matches(when: &RuleCondition, input: &PolicyEvalInput) -> bool {
    if let Some(domains) = &when.domains
        && !domains.iter().any(|d| d.eq_ignore_ascii_case(&input.domain))
    {
        return false;
    }
    if let Some(want) = when.has_tools
        && input.has_tools != want
    {
        return false;
    }
    if let Some(want) = when.has_vision
        && input.has_vision != want
    {
        return false;
    }
    if let Some(want) = when.has_json_schema
        && input.has_json_schema != want
    {
        return false;
    }
    if let Some(min_tok) = when.min_tokens
        && input.approx_tokens < min_tok
    {
        return false;
    }
    if let Some(max_tok) = when.max_tokens
        && input.approx_tokens > max_tok
    {
        return false;
    }
    if let Some(actions) = &when.guard_actions
        && !actions
            .iter()
            .any(|a| a.eq_ignore_ascii_case(&input.guard_action))
    {
        return false;
    }
    if let Some(want) = when.pii_detected
        && input.pii_detected != want
    {
        return false;
    }
    if let Some(tenants) = &when.tenants
        && !tenants
            .iter()
            .any(|t| t.eq_ignore_ascii_case(&input.tenant_id))
    {
        return false;
    }
    if let Some((hk, hv)) = &when.header_match {
        let matched = input
            .headers
            .iter()
            .any(|(k, v)| k.eq_ignore_ascii_case(hk) && v.eq_ignore_ascii_case(hv));
        if !matched {
            return false;
        }
    }
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCandidateScore {
    pub model_id: String,
    pub predicted_quality: f64,
    pub predicted_cost_usd: f64,
    pub bandit_bonus: f64,
    pub kv_bonus: f64,
    pub utility: f64,
    pub circuit_open: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteDecision {
    pub selected_model: String,
    pub selected_upstream_url: String,
    pub domain: String,
    pub domain_confidence: f64,
    pub thinking_mode: ThinkingMode,
    pub lambda_used: f64,
    pub propensity: f64,
    pub exploration: bool,
    pub kv_affinity_hit: bool,
    pub engine_mode: String,
    pub latency_ms: f64,
    #[serde(default)]
    pub irt_difficulty: Option<f64>,
    pub candidates: Vec<ModelCandidateScore>,
    #[serde(default)]
    pub request_id: Option<String>,
    #[serde(default)]
    pub preset_used: Option<String>,
    #[serde(default)]
    pub rule_matched: Option<String>,
    #[serde(default)]
    pub reasons: Vec<String>,
    #[serde(default)]
    pub estimated_cost_usd: Option<f64>,
    #[serde(default)]
    pub saved_vs_baseline_usd: Option<f64>,
    #[serde(default)]
    pub sovereignty_applied: Option<Vec<SovereigntyTier>>,
    #[serde(default)]
    pub cache_hit: bool,
    #[serde(default)]
    pub session_pinned: bool,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum UrlGuardError {
    #[error("invalid URL: {0}")]
    Parse(String),
    #[error("disallowed scheme '{0}': only http and https are allowed")]
    Scheme(String),
    #[error("URL must contain a host")]
    MissingHost,
    #[error("blocked SSRF / metadata / link-local host '{0}'")]
    BlockedHost(String),
    #[error("host '{0}' is not in SYNAPSEGATE_ALLOWED_UPSTREAM_HOSTS")]
    NotAllowlisted(String),
}

fn is_blocked_ipv4(v4: std::net::Ipv4Addr) -> bool {
    let o = v4.octets();
    let is_zero_net = o[0] == 0; // 0.0.0.0/8 (routes to loopback on Linux)
    let is_cgnat = o[0] == 100 && (o[1] & 0b1100_0000) == 64; // 100.64.0.0/10 (incl. 100.100.100.200)
    is_zero_net
        || is_cgnat
        || v4.is_link_local()
        || v4.is_unspecified()
        || v4.is_multicast()
        || v4.is_broadcast()
}

/// Validates upstream URLs against SSRF, embedded userinfo, cloud metadata endpoints (incl.
/// trailing-dot FQDNs), IPv4-mapped IPv6, link-local / 0.0.0.0/8 / CGNAT / multicast IPs,
/// and the operator's explicit host allowlist.
pub fn validate_upstream_url(raw: &str, allowed_hosts: &[String]) -> Result<Url, UrlGuardError> {
    let parsed = Url::parse(raw).map_err(|e| UrlGuardError::Parse(e.to_string()))?;
    match parsed.scheme() {
        "http" | "https" => {}
        other => return Err(UrlGuardError::Scheme(other.to_string())),
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(UrlGuardError::BlockedHost("userinfo_not_allowed".into()));
    }
    let host_raw = parsed.host_str().ok_or(UrlGuardError::MissingHost)?;
    let host = host_raw
        .trim_matches(|c| c == '[' || c == ']')
        .trim_end_matches('.')
        .to_ascii_lowercase();
    if host.is_empty() {
        return Err(UrlGuardError::MissingHost);
    }

    // Always block cloud metadata hostnames regardless of allowlist.
    if host == "metadata.google.internal"
        || host == "metadata.goog"
        || host == "169.254.169.254"
        || host == "100.100.100.200"
        || host == "fd00:ec2::254"
        || host.ends_with(".metadata.google.internal")
    {
        return Err(UrlGuardError::BlockedHost(host));
    }

    if let Ok(ip) = host.parse::<IpAddr>() {
        match ip {
            IpAddr::V4(v4) => {
                if is_blocked_ipv4(v4) {
                    return Err(UrlGuardError::BlockedHost(host));
                }
            }
            IpAddr::V6(v6) => {
                if let Some(v4) = v6.to_ipv4_mapped().or_else(|| v6.to_ipv4())
                    && is_blocked_ipv4(v4)
                {
                    return Err(UrlGuardError::BlockedHost(host));
                }
                let seg0 = v6.segments()[0];
                let is_link_local = (seg0 & 0xffc0) == 0xfe80;
                if is_link_local || v6.is_unspecified() || v6.is_multicast() {
                    return Err(UrlGuardError::BlockedHost(host));
                }
            }
        }
    }

    let allowed = allowed_hosts.iter().any(|entry| {
        let e = entry.trim().trim_end_matches('.').to_ascii_lowercase();
        if e.is_empty() {
            return false;
        }
        if e == "*" {
            return true;
        }
        if let Some(suffix) = e.strip_prefix('.') {
            host == suffix || host.ends_with(&format!(".{suffix}"))
        } else {
            host == e
        }
    });

    if !allowed {
        return Err(UrlGuardError::NotAllowlisted(host));
    }

    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssrf_blocks_cloud_metadata_and_unlisted_hosts() {
        let allow = vec!["127.0.0.1".into(), "localhost".into(), ".vllm.svc".into()];
        assert!(validate_upstream_url("http://127.0.0.1:8000", &allow).is_ok());
        assert!(validate_upstream_url("http://qwen.vllm.svc:8000", &allow).is_ok());
        assert!(matches!(
            validate_upstream_url("http://169.254.169.254/latest/meta-data/", &allow),
            Err(UrlGuardError::BlockedHost(_))
        ));
        assert!(matches!(
            validate_upstream_url("http://metadata.google.internal/computeMetadata/v1/", &allow),
            Err(UrlGuardError::BlockedHost(_))
        ));
        assert!(matches!(
            validate_upstream_url("file:///etc/passwd", &allow),
            Err(UrlGuardError::Scheme(_))
        ));
        assert!(matches!(
            validate_upstream_url("https://evil.example/v1", &allow),
            Err(UrlGuardError::NotAllowlisted(_))
        ));
    }

    #[test]
    fn thinking_mode_rank_and_clamps_work() {
        assert_eq!(ThinkingMode::Off.rank(), 0);
        assert_eq!(ThinkingMode::Low.rank(), 1);
        assert_eq!(ThinkingMode::Medium.rank(), 2);
        assert_eq!(ThinkingMode::High.rank(), 3);
        assert_eq!(ThinkingMode::High.clamp_max(ThinkingMode::Low), ThinkingMode::Low);
        assert_eq!(ThinkingMode::Off.clamp_min(ThinkingMode::Medium), ThinkingMode::Medium);
        assert_eq!(ThinkingMode::Medium.as_str(), "medium");
    }

    #[test]
    fn model_profile_serde_backwards_compat_and_free_helper() {
        let json_old = r#"{
            "id": "openrouter/model:free",
            "upstream_url": "https://openrouter.ai/api"
        }"#;
        let mp: ModelProfile = serde_json::from_str(json_old).unwrap();
        assert!(mp.is_free_model());
        assert_eq!(mp.sovereignty, SovereigntyTier::Global);
        assert!(!mp.supports_vision);
        assert!(!mp.supports_json_schema);
        assert!(!mp.supports_prompt_caching);
        assert!(mp.tags.is_empty());
        assert!(mp.enabled);
    }

    #[test]
    fn builtin_presets_and_rule_evaluation_work() {
        let presets = builtin_presets();
        for name in [
            "coding-agent",
            "sovereign-strict",
            "finops-max",
            "sre-logs",
            "low-latency",
            "openweight-only",
        ] {
            assert!(presets.contains_key(name), "missing preset {name}");
        }
        assert_eq!(
            presets["sovereign-strict"].sovereignty_only,
            Some(vec![SovereigntyTier::Local, SovereigntyTier::Eu])
        );

        let rules = vec![
            RoutingRule {
                name: "disabled-rule".into(),
                enabled: false,
                when: RuleCondition::default(),
                then: RuleAction::default(),
            },
            RoutingRule {
                name: "eu-pii-coding".into(),
                enabled: true,
                when: RuleCondition {
                    domains: Some(vec!["coding".into()]),
                    has_tools: Some(true),
                    pii_detected: Some(true),
                    min_tokens: Some(100),
                    header_match: Some(("x-env".into(), "prod".into())),
                    ..Default::default()
                },
                then: RuleAction {
                    sovereignty_only: Some(vec![SovereigntyTier::Local, SovereigntyTier::Eu]),
                    thinking_min: Some(ThinkingMode::Low),
                    ..Default::default()
                },
            },
            RoutingRule {
                name: "vision-only".into(),
                enabled: true,
                when: RuleCondition {
                    has_vision: Some(true),
                    ..Default::default()
                },
                then: RuleAction::default(),
            },
        ];
        let mut headers = HashMap::new();
        headers.insert("X-Env".into(), "prod".into());
        let input = PolicyEvalInput {
            domain: "CODING".into(),
            has_tools: true,
            has_vision: false,
            has_json_schema: false,
            approx_tokens: 512,
            guard_action: "allow".into(),
            pii_detected: true,
            tenant_id: "acme".into(),
            headers,
        };
        let matched = evaluate_rules(&rules, &input);
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].name, "eu-pii-coding");
    }
}
