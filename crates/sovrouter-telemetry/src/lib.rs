#![forbid(unsafe_code)]

use serde::Serialize;
use sovrouter_types::DecisionHeads;

pub const JEV_ROUTE_LATENCY_US: &str = "jev_route_latency_us";
pub const JEV_STAGE0_FIRE_RATE: &str = "jev_stage0_fire_rate";
pub const JEV_TIER_SELECTED: &str = "jev_tier_selected";
pub const JEV_CONFORMAL_VIOLATION_RATE: &str = "jev_conformal_violation_rate";
pub const JEV_CACHE_HIT_RATIO: &str = "jev_cache_hit_ratio";
pub const JEV_KV_AFFINITY_HIT_TOKENS: &str = "jev_kv_affinity_hit_tokens";
pub const JEV_ESTIMATED_JOULES_SAVED: &str = "jev_estimated_joules_saved";
pub const JEV_BUDGET_DENIED_TOTAL: &str = "jev_budget_denied_total";
pub const JEV_SCANNER_HITS: &str = "jev_scanner_hits";
pub const JEV_COMPRESSION_RATIO: &str = "jev_compression_ratio";
pub const JEV_1M_BURIED_SIGNAL_HITS: &str = "jev_1m_buried_signal_hits";
pub const JEV_B2_SCORE_LATENCY_US: &str = "jev_b2_score_latency_us";

/// Compile-time PII-safe audit record: contains ZERO raw prompt or response text fields.
#[derive(Debug, Clone, Serialize)]
pub struct AuditRecord {
    pub trace_id: String,
    pub tenant_hmac: String,
    pub prompt_hmac16: [u8; 16],
    pub feature_hash: String,
    pub heads: Option<DecisionHeads>,
    pub policy_version: String,
    pub model_artifact_sha: String,
    pub chosen_tier: String,
    pub chosen_replica: Option<String>,
    pub compression_ratio: f32,
    pub buried_signal_flags: u8,
    pub route_mode: String,
    pub reason_codes: Vec<String>,
}

impl AuditRecord {
    pub fn prompt_hmac_hex(&self) -> String {
        hex::encode(self.prompt_hmac16)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audit_no_raw_prompt_field() {
        let r = AuditRecord {
            trace_id: "t".into(),
            tenant_hmac: "h".into(),
            prompt_hmac16: [0u8; 16],
            feature_hash: "fh".into(),
            heads: None,
            policy_version: "v2".into(),
            model_artifact_sha: "sha".into(),
            chosen_tier: "tier0_cpu_nano".into(),
            chosen_replica: None,
            compression_ratio: 4.2,
            buried_signal_flags: 0,
            route_mode: "auto".into(),
            reason_codes: vec![],
        };
        let j = serde_json::to_string(&r).unwrap();
        assert!(!j.contains("raw_prompt"));
        assert!(!j.contains("prompt_text"));
        assert!(j.contains("compression_ratio"));
    }
}
