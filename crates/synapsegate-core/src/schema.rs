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

impl ModelProfile {
    pub fn upstream_model_name(&self) -> &str {
        self.upstream_model.as_deref().unwrap_or(&self.id)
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
}
