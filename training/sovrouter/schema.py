"""Byte-identical 10-head CORAL/CRC schema shared with Rust sovrouter-types and policy/floors.yaml."""
from enum import Enum
from typing import List

FP32_PROTECTED_HEADS: List[str] = [
    "severity_risk",
    "sensitive_data_risk",
    "structured_output_strictness",
]

HEAD_ORDER: List[str] = [
    "tier_pass_probs",
    "difficulty",
    "needs_thinking",
    "reasoning_budget_bucket",
    "itops_domain",
    "severity_risk",
    "sensitive_data_risk",
    "structured_output_strictness",
    "context_action",
    "est_output_tokens",
    "abstain",
]


class TierLabel(str, Enum):
    TIER0_CPU_NANO = "tier0_cpu_nano"
    TIER1_FAST = "tier1_fast"
    TIER2_MID = "tier2_mid"
    TIER3_FRONTIER = "tier3_frontier"


class ReasoningBudget(str, Enum):
    NONE = "none"
    SHORT = "short"
    MEDIUM = "medium"
    DEEP = "deep"


class ITOpsDomain(str, Enum):
    K8S_PLATFORM = "k8s_platform"
    LINUX_SHELL_CLI = "linux_shell_cli"
    OBSERVABILITY_QUERY = "observability_query"
    INCIDENT_RCA = "incident_rca"
    IAC_CICD = "iac_cicd"
    SECOPS_IAM_CVE = "secops_iam_cve"
    CODING_SWE = "coding_swe"
    TICKET_ITSM_SUM = "ticket_itsm_sum"
    GENERAL_QA = "general_qa"
    DATA_SQL = "data_sql"


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL_SEV1 = "critical_sev1"


class SensitiveLabel(str, Enum):
    NONE = "none"
    PII = "pii"
    SECRET_CRED = "secret_cred"
    INFRA_TOPOLOGY = "infra_topology"


class StructuredStrictness(str, Enum):
    FREE_TEXT = "free_text"
    JSON_YAML_SCHEMA = "json_yaml_schema"
    TOOL_CALL_MCP = "tool_call_mcp"
    EXACT_CLI_COMMAND = "exact_cli_command"


class ContextAction(str, Enum):
    KEEP = "keep"
    SUMMARIZE_LOGS = "summarize_logs"
    RAG_RETRIEVE_RUNBOOK = "rag_retrieve_runbook"
    CHUNK_MAP_REDUCE = "chunk_map_reduce"


class OutputTokenBucket(str, Enum):
    SHORT = "short"
    MEDIUM = "medium"
    LONG = "long"
    REASONING_HEAVY = "reasoning_heavy"


HEADS = {
    "tier_pass_probs": {"type": "coral_ordinal", "labels": [e.value for e in TierLabel], "weight": 2.0},
    "difficulty": {"type": "regression", "range": [0.0, 1.0], "weight": 0.5},
    "needs_thinking": {"type": "binary", "weight": 1.0},
    "reasoning_budget_bucket": {"type": "coral_ordinal", "labels": [e.value for e in ReasoningBudget], "weight": 1.0},
    "itops_domain": {"type": "multilabel", "labels": [e.value for e in ITOpsDomain], "weight": 1.0},
    "severity_risk": {"type": "coral_ordinal", "labels": [e.value for e in Severity], "weight": 2.0, "fn_multiplier": 5.0},
    "sensitive_data_risk": {"type": "multilabel", "labels": [e.value for e in SensitiveLabel], "weight": 3.0},
    "structured_output_strictness": {"type": "singlelabel", "labels": [e.value for e in StructuredStrictness], "weight": 1.0},
    "context_action": {"type": "singlelabel", "labels": [e.value for e in ContextAction], "weight": 1.0},
    "est_output_tokens": {"type": "coral_ordinal", "labels": [e.value for e in OutputTokenBucket], "weight": 0.5, "quantiles": [0.5, 0.9]},
    "abstain": {"type": "binary", "weight": 1.0},
}
