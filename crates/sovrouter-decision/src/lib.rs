#![forbid(unsafe_code)]
//! Canonical DecisionModel trait, fixed deterministic floor logic (zero dead branches),
//! joint utility scoring, DoW budget enforcer, and unified `decide()` orchestrator.

use sovrouter_types::*;

pub mod model_profile;
pub use model_profile::{apply_feedback, effective_skills, infer_skill_weights, select_best_model, upsert_profile};

pub trait DecisionModel: Send + Sync {
    fn predict(&self, req: &RouteRequest) -> Result<DecisionHeads, RouterError>;

    /// Optional compact probability of "hard / escalate" (used by ONNX & Tract runtimes).
    fn predict_p_hard(&self, _text: &str) -> Result<f32, RouterError> {
        Err(RouterError::ModelLoadFailed("predict_p_hard not implemented".into()))
    }
}

/// Fixed monotone floor hierarchy (no unreachable branches!):
/// - `CriticalSev1`, `High`, or `sensitive != None` -> `Tier2Mid` minimum.
/// - `JsonYamlSchema`, `ToolCallMcp`, or `ExactCliCommand` -> `Tier1Fast` minimum (plus `quant_ok` check).
/// - Otherwise `Tier0CpuNano`.
pub fn floor_tier(
    severity: SeverityRisk,
    sensitive: SensitiveClass,
    strictness: Strictness,
) -> Tier {
    if severity >= SeverityRisk::High || sensitive != SensitiveClass::None {
        return Tier::Tier2Mid;
    }
    if strictness >= Strictness::JsonYamlSchema {
        return Tier::Tier1Fast;
    }
    Tier::Tier0CpuNano
}

pub fn quant_ok(q: QuantFormat, strictness: Strictness) -> bool {
    if strictness < Strictness::JsonYamlSchema {
        return true;
    }
    matches!(
        q,
        QuantFormat::Q5Km | QuantFormat::Q8 | QuantFormat::Fp8 | QuantFormat::Fp16 | QuantFormat::Bf16
    )
}

pub fn joint_utility(
    p_pass: f32,
    cost: f32,
    joules: f32,
    ttft: f32,
    tpot: f32,
    l_out: f32,
    kv_save: f32,
) -> f32 {
    1.0 * (p_pass.max(1e-5).ln().max(-10.0))
        - 1.0 * cost
        - 0.5 * joules
        - 0.002 * (ttft + tpot * l_out)
        + 0.8 * kv_save
}

pub struct BudgetEnforcer {
    pub joules_per_hour: u64,
    pub tier3_cap: f32,
    pub used_joules: u64,
    pub tier3_count: u32,
    pub total_count: u32,
}

impl BudgetEnforcer {
    pub fn allow_tier3(&self) -> bool {
        if self.total_count == 0 {
            return true;
        }
        (self.tier3_count as f32 / self.total_count as f32) < self.tier3_cap
    }

    pub fn record(&mut self, tier: Tier, joules: u64) {
        self.used_joules = self.used_joules.saturating_add(joules);
        self.total_count = self.total_count.saturating_add(1);
        if tier == Tier::Tier3Frontier {
            self.tier3_count = self.tier3_count.saturating_add(1);
        }
    }

    pub fn budget_ok(&self, extra: u64) -> bool {
        self.used_joules.saturating_add(extra) <= self.joules_per_hour
    }
}

/// Default model ID per tier matching `configs/model_pool_eu.json` (verified Apache-2.0 / MIT).
pub fn default_model_for_tier(tier: Tier) -> &'static str {
    match tier {
        Tier::Tier0CpuNano => "mistralai/ministral-8b-2512",
        Tier::Tier1Fast => "qwen/qwen4-35b-a3b",
        Tier::Tier2Mid => "mistralai/mistral-small-2603",
        Tier::Tier3Frontier => "deepseek/deepseek-v4.1-flash-1214",
    }
}

/// Unified routing decision composing full-byte scan floors, Stage-0 B2 probability,
/// optional Stage-1 probability/shadow score, conformal threshold, and DoW budget cap.
#[allow(clippy::too_many_arguments)]
pub fn decide(
    scan: &FullScanSignals,
    strictness: Strictness,
    p_hard_stage0: f32,
    stage1_p_hard: Option<f32>,
    shadow_mode: bool,
    crc_threshold: f32,
    policy: &PolicyConfig,
    budget: &BudgetEnforcer,
    stage0_us: u64,
    stage1_ms: f32,
    compression: Option<CompressionStats>,
) -> RouteDecision {
    let mut reasons = Vec::with_capacity(6);
    let sev = scan.severity_floor();
    let sens = scan.sensitive_floor();
    let floor = floor_tier(sev, sens, strictness);

    let mut blocked = false;
    let mut alert = false;
    if scan.secret_hits > 0 {
        alert = true;
        reasons.push("secret_detected_local_only".to_string());
        if policy.secret_cred_action_block {
            blocked = true;
            reasons.push("secret_cred_blocked".to_string());
        }
    }
    if scan.sev1_hit {
        alert = true;
        reasons.push("sev1_hard_floor".to_string());
    }
    if scan.destructive_cli_hit {
        reasons.push("destructive_cli_floor".to_string());
    }
    if scan.injection_hit {
        alert = true;
        reasons.push("prompt_injection_guard".to_string());
    }

    let est_tokens = scan.byte_len / 4;
    let context_pool = if est_tokens <= 8_192 {
        ContextPool::Short
    } else {
        ContextPool::Long
    };
    let context_action = if est_tokens > 32_768 {
        ContextAction::ChunkMapReduce
    } else if scan.log_error_warn_lines >= 10 || est_tokens > 8_192 {
        ContextAction::SummarizeLogs
    } else {
        ContextAction::Keep
    };

    let p_hard = match (stage1_p_hard, shadow_mode) {
        (Some(p1), false) => {
            reasons.push("stage1_fused".to_string());
            (0.55 * p_hard_stage0 + 0.45 * p1).clamp(0.0, 1.0)
        }
        _ => p_hard_stage0.clamp(0.0, 1.0),
    };
    let shadow_tier = stage1_p_hard.map(|p1| tier_from_prob(p1, crc_threshold));

    let mut tier = tier_from_prob(p_hard, crc_threshold).max_tier(floor);
    if sev == SeverityRisk::CriticalSev1 {
        tier = tier.max_tier(policy.sev1_min_tier);
    }
    if context_action == ContextAction::ChunkMapReduce {
        tier = tier.max_tier(policy.chunk_map_reduce_min_tier);
        reasons.push("long_context_floor".to_string());
    }
    if tier == Tier::Tier3Frontier && !budget.allow_tier3() {
        tier = Tier::Tier2Mid;
        reasons.push("tier3_cap_downgraded_to_t2".to_string());
    }
    if !budget.budget_ok(1) && tier.rank() > floor.rank() {
        tier = floor;
        reasons.push("budget_clamped_to_floor".to_string());
    }

    let reasoning_budget = if scan.sev1_hit || p_hard >= 0.85 {
        ReasoningBudgetBucket::Deep
    } else if p_hard >= 0.62 || scan.destructive_cli_hit {
        ReasoningBudgetBucket::Medium
    } else if p_hard >= crc_threshold || strictness >= Strictness::JsonYamlSchema {
        ReasoningBudgetBucket::Short
    } else {
        ReasoningBudgetBucket::None
    };
    let max_completion_tokens = match reasoning_budget {
        ReasoningBudgetBucket::None => 512,
        ReasoningBudgetBucket::Short => 1024,
        ReasoningBudgetBucket::Medium => 2048,
        ReasoningBudgetBucket::Deep => 4096,
    };
    reasons.push(format!("b2_tier_{}", tier.as_str()));

    RouteDecision {
        tier,
        model_id: Some(default_model_for_tier(tier).to_string()),
        replica: None,
        context_pool,
        reasoning_budget,
        enable_thinking: reasoning_budget.enable_thinking(),
        reasoning_effort: reasoning_budget.effort_str().to_string(),
        max_completion_tokens,
        context_action,
        p_hard,
        stage0_us,
        stage1_ms,
        compression,
        reason_codes: reasons,
        blocked,
        alert,
        shadow_tier,
    }
}

fn tier_from_prob(p_hard: f32, crc_threshold: f32) -> Tier {
    if p_hard >= 0.88 {
        Tier::Tier3Frontier
    } else if p_hard >= crc_threshold.max(0.45) {
        Tier::Tier2Mid
    } else if p_hard >= 0.22 {
        Tier::Tier1Fast
    } else {
        Tier::Tier0CpuNano
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floor_tier_all_branches_reachable() {
        assert_eq!(floor_tier(SeverityRisk::Low, SensitiveClass::None, Strictness::FreeText), Tier::Tier0CpuNano);
        assert_eq!(floor_tier(SeverityRisk::Low, SensitiveClass::None, Strictness::JsonYamlSchema), Tier::Tier1Fast);
        assert_eq!(floor_tier(SeverityRisk::Low, SensitiveClass::None, Strictness::ToolCallMcp), Tier::Tier1Fast);
        assert_eq!(floor_tier(SeverityRisk::Low, SensitiveClass::None, Strictness::ExactCliCommand), Tier::Tier1Fast);
        assert_eq!(floor_tier(SeverityRisk::High, SensitiveClass::None, Strictness::FreeText), Tier::Tier2Mid);
        assert_eq!(floor_tier(SeverityRisk::CriticalSev1, SensitiveClass::None, Strictness::FreeText), Tier::Tier2Mid);
        assert_eq!(floor_tier(SeverityRisk::Low, SensitiveClass::SecretCred, Strictness::FreeText), Tier::Tier2Mid);
    }

    #[test]
    fn forbidden_quant_rejected() {
        assert!(!quant_ok(QuantFormat::Q4Km, Strictness::ToolCallMcp));
        assert!(!quant_ok(QuantFormat::Int4, Strictness::JsonYamlSchema));
        assert!(quant_ok(QuantFormat::Fp8, Strictness::ToolCallMcp));
        assert!(quant_ok(QuantFormat::Q4Km, Strictness::FreeText));
    }

    #[test]
    fn budget_blocks_excessive_tier3() {
        let b = BudgetEnforcer { joules_per_hour: 1000, tier3_cap: 0.10, used_joules: 0, tier3_count: 1, total_count: 5 };
        assert!(!b.allow_tier3());
    }

    #[test]
    fn decide_pins_sev1_and_blocks_secret() {
        let scan = FullScanSignals {
            byte_len: 100,
            sev1_hit: true,
            secret_hits: 1,
            ..Default::default()
        };
        let b = BudgetEnforcer { joules_per_hour: 1_000_000, tier3_cap: 0.1, used_joules: 0, tier3_count: 0, total_count: 0 };
        let d = decide(&scan, Strictness::FreeText, 0.05, None, false, 0.35, &PolicyConfig::default(), &b, 50, 0.0, None);
        assert!(d.tier.rank() >= Tier::Tier2Mid.rank());
        assert!(d.blocked);
        assert!(d.alert);
    }
}
