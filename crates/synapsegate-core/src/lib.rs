#![forbid(unsafe_code)]
//! `synapsegate-core` — Zero-unsafe domain schemas, SSRF URL validator, half-open circuit breaker,
//! rolling-window USD budget enforcer, UCB1/epsilon-greedy online bandit with logged propensities,
//! KV-prefix replica affinity tracker, crypto-shredding tenant audit log, provider payload adapter,
//! and Prometheus `synapsegate_*` metrics.

pub mod audit;
pub mod kv;
pub mod metrics;
pub mod provider;
pub mod resilience;
pub mod schema;

pub use audit::{AuditEntry, AuditLog, TenantSaltStore};
pub use kv::{KvMatch, KvPrefixTracker};
pub use metrics::MetricsRegistry;
pub use provider::adapt_chat_payload;
pub use resilience::{
    BanditChoice, BanditStats, BudgetDecision, BudgetEnforcer, CircuitBreaker, CircuitState,
    OnlineBandit, ProbePermit,
};
pub use schema::{
    ModelCandidateScore, ModelProfile, ProviderKind, RouteDecision, ShieldAction, ThinkingMode,
    ThinkingStyle, UrlGuardError, validate_upstream_url,
};
