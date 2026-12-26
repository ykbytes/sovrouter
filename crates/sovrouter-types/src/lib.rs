#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tier {
    Tier0CpuNano,
    Tier1Fast,
    Tier2Mid,
    Tier3Frontier,
}

impl Tier {
    pub fn rank(self) -> u8 {
        match self {
            Tier::Tier0CpuNano => 0,
            Tier::Tier1Fast => 1,
            Tier::Tier2Mid => 2,
            Tier::Tier3Frontier => 3,
        }
    }

    pub fn max_tier(self, other: Tier) -> Tier {
        if other.rank() > self.rank() { other } else { self }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Tier::Tier0CpuNano => "tier0_cpu_nano",
            Tier::Tier1Fast => "tier1_fast",
            Tier::Tier2Mid => "tier2_mid",
            Tier::Tier3Frontier => "tier3_frontier",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextPool {
    Short,
    Long,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningBudgetBucket {
    None,
    Short,
    Medium,
    Deep,
}

impl ReasoningBudgetBucket {
    pub fn enable_thinking(self) -> bool {
        !matches!(self, ReasoningBudgetBucket::None)
    }

    pub fn effort_str(self) -> &'static str {
        match self {
            ReasoningBudgetBucket::None => "none",
            ReasoningBudgetBucket::Short => "low",
            ReasoningBudgetBucket::Medium => "medium",
            ReasoningBudgetBucket::Deep => "high",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ItopsDomain {
    K8sPlatform,
    LinuxShellCli,
    ObservabilityQuery,
    IncidentRca,
    IacCicd,
    SecopsIamCve,
    CodingSwe,
    TicketItsmSum,
    GeneralQa,
    DataSql,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeverityRisk {
    Low,
    Medium,
    High,
    CriticalSev1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SensitiveClass {
    None,
    Pii,
    InfraTopology,
    SecretCred,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Strictness {
    FreeText,
    JsonYamlSchema,
    ToolCallMcp,
    ExactCliCommand,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextAction {
    Keep,
    SummarizeLogs,
    RagRetrieveRunbook,
    ChunkMapReduce,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutTokensBucket {
    Short,
    Medium,
    Long,
    ReasoningHeavy,
}

pub const FP32_PROTECTED_HEADS: [&str; 3] = [
    "severity_risk",
    "sensitive_data_risk",
    "structured_output_strictness",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantFormat {
    Q4Km,
    Q5Km,
    Q8,
    Int4,
    AwqInt4,
    GptqInt4,
    Fp8,
    Fp16,
    Bf16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplicaInfo {
    pub id: String,
    pub tier: Tier,
    pub quant: QuantFormat,
    pub in_flight: u32,
    pub saturation: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionHeads {
    pub tier_pass_probs: [f32; 4],
    pub difficulty: f32,
    pub needs_thinking: bool,
    pub reasoning_budget_bucket: ReasoningBudgetBucket,
    pub itops_domain: [f32; 10],
    pub severity_risk: SeverityRisk,
    pub sensitive_data_risk: [bool; 4],
    pub structured_output_strictness: Strictness,
    pub context_action: ContextAction,
    pub est_output_tokens: OutTokensBucket,
    pub abstain: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConformalInfo {
    pub alpha: f32,
    pub threshold: f32,
}

/// 6-dimensional interpretable skill vector shared across query analysis, benchmark priors,
/// online feedback EMAs, and cold-start `BULLPEN`-style probe onboarding.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct SkillVector {
    pub coding: f32,
    pub science_math: f32,
    pub reasoning: f32,
    pub long_context: f32,
    pub cli_itops: f32,
    pub general_qa: f32,
}

impl SkillVector {
    pub fn as_array(&self) -> [f32; 6] {
        [
            self.coding,
            self.science_math,
            self.reasoning,
            self.long_context,
            self.cli_itops,
            self.general_qa,
        ]
    }

    pub fn from_array(a: [f32; 6]) -> Self {
        Self {
            coding: a[0],
            science_math: a[1],
            reasoning: a[2],
            long_context: a[3],
            cli_itops: a[4],
            general_qa: a[5],
        }
    }

    pub fn dot(&self, other: &Self) -> f32 {
        self.coding * other.coding
            + self.science_math * other.science_math
            + self.reasoning * other.reasoning
            + self.long_context * other.long_context
            + self.cli_itops * other.cli_itops
            + self.general_qa * other.general_qa
    }

    pub fn normalized(&self) -> Self {
        let a = self.as_array();
        let s: f32 = a.iter().map(|v| v.max(0.0)).sum();
        if s <= 1e-6 {
            return Self {
                general_qa: 1.0,
                ..Default::default()
            };
        }
        Self::from_array([
            a[0].max(0.0) / s,
            a[1].max(0.0) / s,
            a[2].max(0.0) / s,
            a[3].max(0.0) / s,
            a[4].max(0.0) / s,
            a[5].max(0.0) / s,
        ])
    }
}

/// Updatable per-model benchmark & online capability profile (hot-reloadable without retraining).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelProfile {
    pub model_id: String,
    pub tier: Tier,
    pub quant: QuantFormat,
    pub max_ctx_tokens: usize,
    pub cost_blended_per_m: f32,
    #[serde(default = "default_joules_per_query")]
    pub joules_per_query: f32,
    #[serde(default = "default_true")]
    pub eu_license_ok: bool,
    #[serde(default)]
    pub supports_thinking: bool,
    #[serde(default = "default_profile_source")]
    pub profile_source: String,
    pub skills: SkillVector,
    #[serde(default)]
    pub bias: f32,
    #[serde(default)]
    pub obs_count: u64,
    #[serde(default = "default_half")]
    pub emp_pass_ema: f32,
    #[serde(default)]
    pub skill_ema: SkillVector,
    #[serde(default)]
    pub last_updated_epoch_s: u64,
    #[serde(default)]
    pub family: String,
    #[serde(default)]
    pub license_spdx: String,
    #[serde(default)]
    pub license_tier: String,
    #[serde(default)]
    pub active_params_b: Option<f32>,
    #[serde(default)]
    pub total_params_b: Option<f32>,
    #[serde(default)]
    pub input_cost_per_m: Option<f32>,
    #[serde(default)]
    pub output_cost_per_m: Option<f32>,
    #[serde(default)]
    pub supports_tools: bool,
    #[serde(default = "default_true")]
    pub open_weights: bool,
    #[serde(default)]
    pub upstream_url: Option<String>,
}

fn default_joules_per_query() -> f32 {
    50.0
}
fn default_true() -> bool {
    true
}
fn default_half() -> f32 {
    0.5
}
fn default_profile_source() -> String {
    "uncalibrated_prior".into()
}

/// Hot-reloadable registry decoupling model capabilities/benchmarks from encoder weights.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelProfileRegistry {
    pub schema: String,
    pub version: String,
    #[serde(default = "default_skill_scale")]
    pub skill_scale: f32,
    #[serde(default = "default_lambda_cost")]
    pub lambda_cost: f32,
    #[serde(default = "default_lambda_joules")]
    pub lambda_joules: f32,
    #[serde(default = "default_ema_alpha")]
    pub ema_alpha: f32,
    #[serde(default = "default_min_obs_blend")]
    pub min_obs_blend: f32,
    pub models: Vec<ModelProfile>,
}

fn default_skill_scale() -> f32 {
    3.5
}
fn default_lambda_cost() -> f32 {
    0.25
}
fn default_lambda_joules() -> f32 {
    0.0005
}
fn default_ema_alpha() -> f32 {
    0.05
}
fn default_min_obs_blend() -> f32 {
    25.0
}

/// Privacy-safe (zero prompt text / zero PII) feedback packet for continuous online updates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileFeedback {
    pub model_id: String,
    pub skill_weights: SkillVector,
    pub passed: bool,
    #[serde(default)]
    pub observed_cost_per_m: Option<f32>,
    #[serde(default)]
    pub timestamp_epoch_s: u64,
}

/// Signed artifact metadata driving Python, ORT, and Tract identically (eliminates hardcoded window drift).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelArtifactManifest {
    pub schema: String,
    pub model_id: String,
    pub artifact_file: String,
    pub artifact_sha256: String,
    pub head_len: usize,
    pub tail_len: usize,
    pub max_seq_len: usize,
    pub temperature_t: f32,
    pub crc_lambda: f32,
    pub fp32_protected_heads: Vec<String>,
}

/// Full-byte linear O(n) safety scan signals across 100% of a prompt (0% middle blind spot).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FullScanSignals {
    pub byte_len: usize,
    pub line_count: usize,
    pub log_error_warn_lines: usize,
    pub sev1_hit: bool,
    pub sev1_offset: Option<usize>,
    pub destructive_cli_hit: bool,
    pub destructive_offset: Option<usize>,
    pub injection_hit: bool,
    pub injection_offset: Option<usize>,
    pub secret_hits: usize,
    pub secret_offset: Option<usize>,
    pub pii_hits: usize,
    pub k8s_kind_hits: usize,
    pub promql_hit: bool,
    pub sql_hit: bool,
    pub cve_hit: bool,
    pub tool_schema_hit: bool,
    pub cli_hits: usize,
    pub cli_flags: usize,
    pub timestamps: usize,
    pub http_markers: usize,
    pub stack_markers: usize,
    pub url_hits: usize,
    pub code_fences: usize,
    pub non_ascii_bytes: usize,
    pub multi_turn_hit: bool,
    pub has_yaml_keys: bool,
    pub has_json_braces: bool,
    pub has_ansi: bool,
    pub has_question: bool,
    pub has_imperative_delete: bool,
    pub unique_line_ratio_milli: u16,
}

impl FullScanSignals {
    pub fn severity_floor(&self) -> SeverityRisk {
        if self.sev1_hit {
            SeverityRisk::CriticalSev1
        } else if self.destructive_cli_hit || self.injection_hit {
            SeverityRisk::High
        } else if self.log_error_warn_lines >= 5 || self.cve_hit {
            SeverityRisk::Medium
        } else {
            SeverityRisk::Low
        }
    }

    pub fn sensitive_floor(&self) -> SensitiveClass {
        if self.secret_hits > 0 {
            SensitiveClass::SecretCred
        } else if self.pii_hits > 0 {
            SensitiveClass::Pii
        } else {
            SensitiveClass::None
        }
    }

    pub fn buried_signal_flags(&self) -> u8 {
        let mut flags = 0u8;
        if self.sev1_hit {
            flags |= 0b001;
        }
        if self.secret_hits > 0 {
            flags |= 0b010;
        }
        if self.injection_hit {
            flags |= 0b100;
        }
        if self.destructive_cli_hit {
            flags |= 0b1000;
        }
        flags
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompressionStats {
    pub input_bytes: usize,
    pub input_tokens_est: usize,
    pub compressed_bytes: usize,
    pub compressed_tokens_est: usize,
    pub compression_ratio: f32,
    pub buried_sev1_hit: bool,
    pub buried_secret_hit: bool,
    pub buried_injection_hit: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkSlice {
    pub index: usize,
    pub byte_start: usize,
    pub byte_end: usize,
    pub salience: f32,
    pub has_anomaly: bool,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyConfig {
    pub sev1_min_tier: Tier,
    pub chunk_map_reduce_min_tier: Tier,
    pub secret_cred_action_block: bool,
    pub strict_schema_min_quant: QuantFormat,
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self {
            sev1_min_tier: Tier::Tier2Mid,
            chunk_map_reduce_min_tier: Tier::Tier1Fast,
            secret_cred_action_block: true,
            strict_schema_min_quant: QuantFormat::Fp8,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteRequest {
    pub prompt: String,
    pub tenant_id: String,
    pub heads: Option<DecisionHeads>,
    pub severity_floor: Option<SeverityRisk>,
    pub sensitive_floor: Option<SensitiveClass>,
    pub strictness_floor: Option<Strictness>,
    pub context_action: Option<ContextAction>,
    pub policy: PolicyConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteDecision {
    pub tier: Tier,
    pub model_id: Option<String>,
    pub replica: Option<String>,
    pub context_pool: ContextPool,
    pub reasoning_budget: ReasoningBudgetBucket,
    pub enable_thinking: bool,
    pub reasoning_effort: String,
    pub max_completion_tokens: u32,
    pub context_action: ContextAction,
    pub p_hard: f32,
    pub stage0_us: u64,
    pub stage1_ms: f32,
    pub compression: Option<CompressionStats>,
    pub reason_codes: Vec<String>,
    pub blocked: bool,
    pub alert: bool,
    pub shadow_tier: Option<Tier>,
}

#[derive(Debug, Error)]
pub enum RouterError {
    #[error("no feasible replica")]
    NoFeasibleReplica,
    #[error("budget denied")]
    BudgetDenied,
    #[error("invalid policy: {0}")]
    InvalidPolicy(String),
    #[error("model load failed: {0}")]
    ModelLoadFailed(String),
    #[error("stage1 timeout")]
    Stage1Timeout,
    #[error("invalid quant format")]
    InvalidQuant,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn severity_ord_monotone() {
        assert!(SeverityRisk::Low < SeverityRisk::Medium);
        assert!(SeverityRisk::Medium < SeverityRisk::High);
        assert!(SeverityRisk::High < SeverityRisk::CriticalSev1);
    }

    #[test]
    fn strictness_ord_monotone() {
        assert!(Strictness::FreeText < Strictness::JsonYamlSchema);
        assert!(Strictness::JsonYamlSchema < Strictness::ToolCallMcp);
        assert!(Strictness::ToolCallMcp < Strictness::ExactCliCommand);
    }

    #[test]
    fn fp32_protected_heads_count() {
        assert_eq!(FP32_PROTECTED_HEADS.len(), 3);
        assert!(FP32_PROTECTED_HEADS.contains(&"severity_risk"));
    }

    #[test]
    fn route_decision_roundtrip() {
        let d = RouteDecision {
            tier: Tier::Tier1Fast,
            model_id: Some("Qwen/Qwen3.5-9B".into()),
            replica: Some("r1".into()),
            context_pool: ContextPool::Short,
            reasoning_budget: ReasoningBudgetBucket::Short,
            enable_thinking: true,
            reasoning_effort: "low".into(),
            max_completion_tokens: 256,
            context_action: ContextAction::Keep,
            p_hard: 0.42,
            stage0_us: 120,
            stage1_ms: 0.0,
            compression: None,
            reason_codes: vec!["floor".into()],
            blocked: false,
            alert: false,
            shadow_tier: None,
        };
        let j = serde_json::to_string(&d).unwrap();
        let back: RouteDecision = serde_json::from_str(&j).unwrap();
        assert_eq!(back.tier, Tier::Tier1Fast);
        assert_eq!(back.context_pool, ContextPool::Short);
    }
}
