#![forbid(unsafe_code)]
//! Hot-updatable per-model benchmark profile routing (IRT/CARROT utility + online Beta/EMA updates).
//! Decouples model capabilities from neural encoder weights so new models or production feedback
//! take effect live via JSON upsert / feedback stream with zero retraining.

use sovrouter_types::*;

use crate::joint_utility;

/// Fast O(n) query skill-demand weights derived straight from `FullScanSignals` (zero regex!).
pub fn infer_skill_weights(scan: &FullScanSignals) -> SkillVector {
    let est_tokens = (scan.byte_len / 4) as f32;
    let coding = ((scan.code_fences as f32 * 0.5)
        + (scan.stack_markers as f32 * 0.25)
        + if scan.has_json_braces { 0.2 } else { 0.0 })
    .min(1.0);
    let science_math = if scan.non_ascii_bytes > 8 && scan.code_fences == 0 {
        0.5
    } else if scan.has_question && scan.line_count > 3 && scan.cli_hits == 0 {
        0.35
    } else {
        0.1
    };
    let reasoning = if scan.multi_turn_hit {
        0.55
    } else if scan.stack_markers > 0 || scan.log_error_warn_lines >= 5 {
        0.65
    } else if scan.has_question && scan.byte_len > 400 {
        0.45
    } else {
        0.15
    };
    let long_context = ((est_tokens - 512.0) / 15_872.0).clamp(0.0, 1.0);
    let cli_itops = ((scan.cli_hits as f32 * 0.3)
        + (scan.k8s_kind_hits as f32 * 0.35)
        + if scan.promql_hit || scan.sql_hit { 0.4 } else { 0.0 }
        + if scan.sev1_hit { 0.5 } else { 0.0 }
        + if scan.has_yaml_keys { 0.25 } else { 0.0 })
    .min(1.0);
    let spec_sum = coding + science_math + reasoning + long_context + cli_itops;
    let general_qa = (1.0 - (spec_sum * 0.35).min(0.85)).max(0.15);
    SkillVector {
        coding,
        science_math,
        reasoning,
        long_context,
        cli_itops,
        general_qa,
    }
    .normalized()
}

/// Shrinkage-blended skill profile combining static benchmark/probe prior with live online EMAs.
/// Guarantees a single noisy observation never destabilizes routing, while sustained drift adapts.
pub fn effective_skills(profile: &ModelProfile, min_obs_blend: f32) -> SkillVector {
    let w_obs = (profile.obs_count as f32) / (profile.obs_count as f32 + min_obs_blend.max(1.0));
    let w_prior = 1.0 - w_obs;
    let p = profile.skills.as_array();
    let e = profile.skill_ema.as_array();
    SkillVector::from_array([
        w_prior * p[0] + w_obs * e[0],
        w_prior * p[1] + w_obs * e[1],
        w_prior * p[2] + w_obs * e[2],
        w_prior * p[3] + w_obs * e[3],
        w_prior * p[4] + w_obs * e[4],
        w_prior * p[5] + w_obs * e[5],
    ])
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Hard feasibility filter + IRT/CARROT `joint_utility` model selection.
/// Returns `(index, &ModelProfile, predicted_p_pass, utility_score)`.
#[allow(clippy::too_many_arguments)]
pub fn select_best_model<'a>(
    registry: &'a ModelProfileRegistry,
    scan: &FullScanSignals,
    strictness: Strictness,
    p_hard: f32,
    floor: Tier,
    allow_tier3: bool,
    kv_hit_model_id: Option<&str>,
    query_skills: &SkillVector,
) -> Option<(usize, &'a ModelProfile, f32, f32)> {
    let est_tokens = scan.byte_len / 4;
    let max_cost = registry
        .models
        .iter()
        .map(|m| m.cost_blended_per_m)
        .fold(0.01f32, f32::max);
    let max_joules = registry
        .models
        .iter()
        .map(|m| m.joules_per_query)
        .fold(1.0f32, f32::max);

    // Difficulty scalar shifts intercept upward for hard prompts so specialist/stronger models win.
    let beta = (p_hard.clamp(0.0, 1.0) - 0.5) * 2.2;
    let mut best: Option<(usize, &'a ModelProfile, f32, f32)> = None;

    for (idx, m) in registry.models.iter().enumerate() {
        if !m.eu_license_ok || m.license_tier.eq_ignore_ascii_case("eu_blocked") {
            continue;
        }
        if m.max_ctx_tokens < est_tokens {
            continue;
        }
        if !crate::quant_ok(m.quant, strictness) {
            continue;
        }
        if m.tier.rank() < floor.rank() {
            continue;
        }
        if m.tier == Tier::Tier3Frontier && !allow_tier3 {
            continue;
        }
        let eff = effective_skills(m, registry.min_obs_blend);
        let skill_match = query_skills.dot(&eff);
        let logit = registry.skill_scale * (skill_match - 0.5) + m.bias - beta * (1.0 - skill_match);
        let p_pass = sigmoid(logit).clamp(1e-4, 0.9999);
        let kv_save = if kv_hit_model_id.is_some_and(|id| id == m.model_id) {
            0.35
        } else {
            0.0
        };
        let cost_norm = m.cost_blended_per_m / max_cost;
        let joules_norm = m.joules_per_query / max_joules;
        let util = joint_utility(
            p_pass,
            registry.lambda_cost * cost_norm,
            registry.lambda_joules * 1000.0 * joules_norm,
            0.0,
            0.0,
            0.0,
            kv_save,
        );
        if best.is_none() || util > best.unwrap().3 {
            best = Some((idx, m, p_pass, util));
        }
    }
    best
}

/// Apply one privacy-safe feedback event (online per-skill EMA + cost EMA).
pub fn apply_feedback(
    registry: &mut ModelProfileRegistry,
    fb: &ProfileFeedback,
) -> Result<ModelProfile, RouterError> {
    let m = registry
        .models
        .iter_mut()
        .find(|m| m.model_id == fb.model_id)
        .ok_or_else(|| RouterError::InvalidPolicy(format!("unknown model_id: {}", fb.model_id)))?;
    let y = if fb.passed { 1.0f32 } else { 0.0f32 };
    let base_alpha = registry.ema_alpha.clamp(0.005, 0.5);
    // Warm-start first observation directly from prior so online EMA stays well-behaved.
    if m.obs_count == 0 {
        m.skill_ema = m.skills;
        m.emp_pass_ema = m.skills.general_qa;
    }
    m.emp_pass_ema = (1.0 - base_alpha) * m.emp_pass_ema + base_alpha * y;
    let sw = fb.skill_weights.normalized().as_array();
    let mut e = m.skill_ema.as_array();
    for i in 0..6 {
        let a_i = (base_alpha * sw[i] * 3.0).clamp(0.0, 0.5);
        e[i] = (1.0 - a_i) * e[i] + a_i * y;
    }
    m.skill_ema = SkillVector::from_array(e);
    if let Some(c) = fb.observed_cost_per_m {
        if c.is_finite() && c >= 0.0 {
            m.cost_blended_per_m = (1.0 - base_alpha) * m.cost_blended_per_m + base_alpha * c;
        }
    }
    m.obs_count = m.obs_count.saturating_add(1);
    if fb.timestamp_epoch_s > 0 {
        m.last_updated_epoch_s = fb.timestamp_epoch_s;
    }
    Ok(m.clone())
}

/// Hot-upsert a new model profile (or refresh benchmark prior) without restarting or retraining.
pub fn upsert_profile(registry: &mut ModelProfileRegistry, profile: ModelProfile) {
    if let Some(slot) = registry
        .models
        .iter_mut()
        .find(|m| m.model_id == profile.model_id)
    {
        *slot = profile;
    } else {
        registry.models.push(profile);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_profile(
        id: &str,
        tier: Tier,
        quant: QuantFormat,
        ctx: usize,
        cost: f32,
        joules: f32,
        skills: SkillVector,
    ) -> ModelProfile {
        ModelProfile {
            model_id: id.into(),
            tier,
            quant,
            max_ctx_tokens: ctx,
            cost_blended_per_m: cost,
            joules_per_query: joules,
            eu_license_ok: true,
            supports_thinking: false,
            profile_source: "unit_test".into(),
            skills,
            bias: 0.0,
            obs_count: 0,
            emp_pass_ema: 0.5,
            skill_ema: SkillVector::default(),
            last_updated_epoch_s: 0,
            family: String::new(),
            license_spdx: String::new(),
            license_tier: String::new(),
            active_params_b: None,
            total_params_b: None,
            input_cost_per_m: None,
            output_cost_per_m: None,
            supports_tools: false,
            open_weights: true,
            upstream_url: None,
        }
    }

    fn sample_registry() -> ModelProfileRegistry {
        let mut sci = make_test_profile(
            "sci-mid",
            Tier::Tier2Mid,
            QuantFormat::Fp8,
            131_072,
            0.90,
            120.0,
            SkillVector {
                coding: 0.55,
                science_math: 0.95,
                reasoning: 0.90,
                long_context: 0.92,
                cli_itops: 0.60,
                general_qa: 0.80,
            },
        );
        sci.supports_thinking = true;
        ModelProfileRegistry {
            schema: "sovrouter.model_profiles.v4".into(),
            version: "test".into(),
            skill_scale: 4.0,
            lambda_cost: 0.25,
            lambda_joules: 0.0002,
            ema_alpha: 0.15,
            min_obs_blend: 10.0,
            models: vec![
                make_test_profile(
                    "coder-small",
                    Tier::Tier1Fast,
                    QuantFormat::Fp8,
                    16_384,
                    0.30,
                    30.0,
                    SkillVector {
                        coding: 0.90,
                        science_math: 0.30,
                        reasoning: 0.50,
                        long_context: 0.30,
                        cli_itops: 0.70,
                        general_qa: 0.55,
                    },
                ),
                sci,
                make_test_profile(
                    "q4-noncompliant",
                    Tier::Tier0CpuNano,
                    QuantFormat::Q4Km,
                    32_768,
                    0.05,
                    5.0,
                    SkillVector {
                        coding: 0.80,
                        science_math: 0.80,
                        reasoning: 0.80,
                        long_context: 0.80,
                        cli_itops: 0.80,
                        general_qa: 0.80,
                    },
                ),
            ],
        }
    }

    #[test]
    fn picks_specialist_by_skill_and_enforces_ctx_and_quant() {
        let reg = sample_registry();
        let code_scan = FullScanSignals { byte_len: 400, code_fences: 3, stack_markers: 2, ..Default::default() };
        let q_code = SkillVector { coding: 0.9, general_qa: 0.1, ..Default::default() };
        let (_, m1, _, _) = select_best_model(&reg, &code_scan, Strictness::ToolCallMcp, 0.35, Tier::Tier1Fast, true, None, &q_code).unwrap();
        assert_eq!(m1.model_id, "coder-small");

        // Science query prefers sci-mid
        let q_sci = SkillVector { science_math: 0.95, reasoning: 0.05, ..Default::default() };
        let (_, m2, _, _) = select_best_model(&reg, &code_scan, Strictness::ToolCallMcp, 0.65, Tier::Tier1Fast, true, None, &q_sci).unwrap();
        assert_eq!(m2.model_id, "sci-mid");

        // Long context (>16K tok) excludes coder-small (max 16K) automatically!
        let long_scan = FullScanSignals { byte_len: 200_000, ..Default::default() };
        let (_, m3, _, _) = select_best_model(&reg, &long_scan, Strictness::FreeText, 0.25, Tier::Tier0CpuNano, true, None, &q_code).unwrap();
        assert_eq!(m3.model_id, "sci-mid");
    }

    #[test]
    fn online_feedback_reroutes_away_from_degrading_model() {
        let mut reg = sample_registry();
        let scan = FullScanSignals { byte_len: 400, code_fences: 3, ..Default::default() };
        let q_code = SkillVector { coding: 0.95, general_qa: 0.05, ..Default::default() };
        let (_, before, _, _) = select_best_model(&reg, &scan, Strictness::ToolCallMcp, 0.40, Tier::Tier1Fast, true, None, &q_code).unwrap();
        assert_eq!(before.model_id, "coder-small");

        // Stream 40 live failure observations for coder-small on coding tasks.
        for t in 1..=40 {
            apply_feedback(&mut reg, &ProfileFeedback {
                model_id: "coder-small".into(),
                skill_weights: q_code,
                passed: false,
                observed_cost_per_m: None,
                timestamp_epoch_s: t,
            }).unwrap();
        }
        let (_, after, _, _) = select_best_model(&reg, &scan, Strictness::ToolCallMcp, 0.40, Tier::Tier1Fast, true, None, &q_code).unwrap();
        assert_eq!(after.model_id, "sci-mid");
    }

    #[test]
    fn hot_upsert_onboards_brand_new_model_without_retraining() {
        let mut reg = sample_registry();
        let scan = FullScanSignals { byte_len: 400, code_fences: 2, ..Default::default() };
        let q_code = SkillVector { coding: 0.95, general_qa: 0.05, ..Default::default() };
        let mut new_m = make_test_profile(
            "new-eu-coder-8b",
            Tier::Tier1Fast,
            QuantFormat::Fp8,
            131_072,
            0.18,
            20.0,
            SkillVector { coding: 0.97, cli_itops: 0.85, ..Default::default() },
        );
        new_m.profile_source = "measured_probe_bullpen".into();
        new_m.bias = 0.2;
        new_m.obs_count = 400;
        new_m.emp_pass_ema = 0.90;
        new_m.skill_ema = SkillVector { coding: 0.97, cli_itops: 0.85, ..Default::default() };
        new_m.last_updated_epoch_s = 1798300000;
        upsert_profile(&mut reg, new_m);
        let (_, picked, _, _) = select_best_model(&reg, &scan, Strictness::ToolCallMcp, 0.40, Tier::Tier1Fast, true, None, &q_code).unwrap();
        assert_eq!(picked.model_id, "new-eu-coder-8b");
    }

    #[test]
    fn modern_openweight_catalog_routes_mistral_qwen_deepseek_and_blocks_eu_blocked() {
        let mut mistral = make_test_profile(
            "mistralai/mistral-small-2603",
            Tier::Tier2Mid,
            QuantFormat::Fp8,
            262_144,
            0.2625,
            60.0,
            SkillVector { coding: 0.86, science_math: 0.82, reasoning: 0.84, long_context: 0.80, cli_itops: 0.83, general_qa: 0.84 },
        );
        mistral.family = "mistralai".into();
        mistral.license_spdx = "Apache-2.0".into();
        mistral.license_tier = "permissive_eu".into();
        mistral.supports_thinking = true;

        let mut qwen = make_test_profile(
            "qwen/qwen4-35b-a3b",
            Tier::Tier1Fast,
            QuantFormat::Fp8,
            1_048_576,
            0.0525,
            25.0,
            SkillVector { coding: 0.85, science_math: 0.78, reasoning: 0.80, long_context: 0.90, cli_itops: 0.84, general_qa: 0.82 },
        );
        qwen.family = "qwen".into();
        qwen.license_spdx = "Apache-2.0".into();
        qwen.license_tier = "permissive_eu".into();

        let mut ds = make_test_profile(
            "deepseek/deepseek-v4.1-flash-1214",
            Tier::Tier3Frontier,
            QuantFormat::Fp8,
            1_048_576,
            0.04,
            140.0,
            SkillVector { coding: 0.95, science_math: 0.92, reasoning: 0.94, long_context: 0.93, cli_itops: 0.92, general_qa: 0.88 },
        );
        ds.family = "deepseek".into();
        ds.license_spdx = "MIT".into();
        ds.license_tier = "permissive_eu".into();
        ds.supports_thinking = true;

        let mut gpt_oss = make_test_profile(
            "openai/gpt-oss-120b",
            Tier::Tier3Frontier,
            QuantFormat::Fp8,
            131_072,
            0.1575,
            110.0,
            SkillVector { coding: 0.90, science_math: 0.91, reasoning: 0.92, long_context: 0.72, cli_itops: 0.84, general_qa: 0.89 },
        );
        gpt_oss.family = "gpt-oss".into();
        gpt_oss.license_spdx = "Apache-2.0".into();
        gpt_oss.license_tier = "permissive_eu".into();
        gpt_oss.supports_thinking = true;

        // Even if eu_license_ok were erroneously true, license_tier == "eu_blocked" MUST fail closed.
        let mut llama_blocked = make_test_profile(
            "meta-llama/llama-4-scout",
            Tier::Tier1Fast,
            QuantFormat::Fp8,
            1_310_720,
            0.01,
            1.0,
            SkillVector { coding: 0.99, science_math: 0.99, reasoning: 0.99, long_context: 0.99, cli_itops: 0.99, general_qa: 0.99 },
        );
        llama_blocked.family = "meta-llama".into();
        llama_blocked.license_tier = "eu_blocked".into();

        let mut codestral_blocked = make_test_profile(
            "mistralai/codestral-2508",
            Tier::Tier1Fast,
            QuantFormat::Fp8,
            256_000,
            0.01,
            1.0,
            SkillVector { coding: 0.99, science_math: 0.99, reasoning: 0.99, long_context: 0.99, cli_itops: 0.99, general_qa: 0.99 },
        );
        codestral_blocked.family = "mistralai".into();
        codestral_blocked.license_spdx = "MNPL".into();
        codestral_blocked.license_tier = "eu_blocked".into();

        let reg = ModelProfileRegistry {
            schema: "sovrouter.model_profiles.v4".into(),
            version: "openweight-2026".into(),
            skill_scale: 4.0,
            lambda_cost: 0.25,
            lambda_joules: 0.0005,
            ema_alpha: 0.05,
            min_obs_blend: 25.0,
            models: vec![mistral, qwen, ds, gpt_oss, llama_blocked, codestral_blocked],
        };

        // 1M-token prompt (4 MB) filters out 131K/262K models and blocks eu_blocked Llama-4/Codestral.
        let long_scan = FullScanSignals { byte_len: 3_600_000, ..Default::default() };
        let q_long = SkillVector { long_context: 0.7, cli_itops: 0.3, ..Default::default() };
        let (_, picked_long, _, _) = select_best_model(&reg, &long_scan, Strictness::FreeText, 0.75, Tier::Tier1Fast, true, None, &q_long).unwrap();
        assert!(matches!(picked_long.model_id.as_str(), "qwen/qwen4-35b-a3b" | "deepseek/deepseek-v4.1-flash-1214"));
        assert_ne!(picked_long.license_tier, "eu_blocked");

        // Short prompt with allow_tier3=false picks Qwen4 or Mistral Small 4, never eu_blocked.
        let short_scan = FullScanSignals { byte_len: 512, code_fences: 2, ..Default::default() };
        let q_code = SkillVector { coding: 0.85, cli_itops: 0.15, ..Default::default() };
        let (_, picked_short, _, _) = select_best_model(&reg, &short_scan, Strictness::ToolCallMcp, 0.45, Tier::Tier1Fast, false, None, &q_code).unwrap();
        assert!(matches!(picked_short.model_id.as_str(), "qwen/qwen4-35b-a3b" | "mistralai/mistral-small-2603"));
    }
}
