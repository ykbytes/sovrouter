#![forbid(unsafe_code)]
//! `synapsegate-core` — Zero-unsafe domain schemas, policy/preset engine, SSRF URL validator,
//! half-open circuit breaker, rolling-window USD budget enforcer, UCB1/epsilon-greedy online
//! bandit with logged propensities and feedback, deterministic response cache, session
//! stickiness tracker, FrugalGPT verifier, EWMA latency tracker, KV-prefix replica affinity
//! tracker, crypto-shredding tenant audit log, provider payload adapter, and Prometheus
//! `synapsegate_*` metrics.

pub mod audit;
pub mod cache;
pub mod kv;
pub mod latency;
pub mod metrics;
pub mod provider;
pub mod resilience;
pub mod schema;
pub mod session;
pub mod verifier;

pub use audit::{AuditEntry, AuditLog, TenantSaltStore};
pub use cache::ResponseCache;
pub use kv::{KvMatch, KvPrefixTracker};
pub use latency::{LatencyTracker, ModelLatencyStats};
pub use metrics::MetricsRegistry;
pub use provider::{
    adapt_chat_payload, inject_prompt_cache_control, inject_stream_include_usage,
    request_has_json_schema, request_has_vision, strip_thinking_params,
};
pub use resilience::{
    BanditArm, BanditChoice, BanditStats, BudgetDecision, BudgetEnforcer, CircuitBreaker,
    CircuitState, OnlineBandit, ProbePermit,
};
pub use schema::{
    CascadeConfig, GuardMode, ModelCandidateScore, ModelProfile, PiiRoutingMode, PolicyEvalInput,
    PresetConfig, ProviderKind, RouteDecision, RoutingRule, RuleAction, RuleCondition,
    ShadowConfig, ShieldAction, SovereigntyTier, ThinkingMode, ThinkingStyle, UrlGuardError,
    builtin_presets, evaluate_rules, validate_upstream_url,
};
pub use session::{SessionPin, SessionStickiness, should_unpin_for_escalation};
pub use verifier::{VerificationResult, verify_completion, verify_completion_with_schema};
