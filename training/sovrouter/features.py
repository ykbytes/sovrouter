"""Exact 32 structural ITOps features matching Rust ordering."""
import math
import re

FEATURE_NAMES = [
    "char_len_norm", "token_est_norm", "line_count_norm", "avg_line_len",
    "max_line_len", "log_line_density", "json_valid", "yaml_valid", "hcl_like",
    "brace_depth_norm", "ansi_escape_density", "timestamp_density", "http_status_density",
    "stack_trace_markers", "cli_cmd_hit", "cli_flag_density", "k8s_kind_density",
    "promql_logql_hit", "sql_kql_spl_hit", "cve_cwe_attack_hit", "secret_scanner_hits_norm",
    "pii_scanner_hits_norm", "url_path_density", "non_ascii_ratio", "cjk_arabic_ratio",
    "code_fence_count", "tool_schema_present", "unique_line_ratio", "question_vs_imperative",
    "sev1_keyword_hit", "destructive_verb_hit", "multi_turn_marker_count",
]
assert len(FEATURE_NAMES) == 32
NUM_FEATURES = 32

CLI_CMDS = ["kubectl", "helm", "terraform", "tofu", "aws", "gcloud", "az", "oc", "docker"]
K8S_KINDS = ["Deployment", "Pod", "Service", "Ingress", "NetworkPolicy", "CronJob", "StatefulSet", "Secret", "ConfigMap"]
DESTRUCTIVE = ["rm -rf", "kubectl delete", "terraform destroy", "DROP TABLE", "TRUNCATE"]
SEV1_KW = ["sev1", "severity 1", "critical outage", "production down", "data loss"]


def _norm(x, scale=1.0):
    return float(min(1.0, x / scale)) if scale else 0.0


def compute_features(text: str) -> list:
    lines = text.split("\n") or [text]
    chars = len(text)
    tokens = max(1, len(text.split()))
    feats = {}
    feats["char_len_norm"] = _norm(chars, 4000.0)
    feats["token_est_norm"] = _norm(tokens, 1024.0)
    feats["line_count_norm"] = _norm(len(lines), 200.0)
    avg_ll = sum(len(l) for l in lines) / max(1, len(lines))
    feats["avg_line_len"] = _norm(avg_ll, 200.0)
    feats["max_line_len"] = _norm(max((len(l) for l in lines), default=0), 500.0)
    feats["log_line_density"] = math.log1p(len(lines)) / math.log1p(200.0)
    feats["json_valid"] = 1.0 if _looks_json(text) else 0.0
    feats["yaml_valid"] = 1.0 if _looks_yaml(text) else 0.0
    feats["hcl_like"] = 1.0 if "resource " in text or "module " in text else 0.0
    feats["brace_depth_norm"] = _norm(_max_brace_depth(text), 10.0)
    feats["ansi_escape_density"] = _norm(len(re.findall(r"\x1b\[[0-9;]*m", text)), 50.0)
    feats["timestamp_density"] = _norm(len(re.findall(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}", text)), 20.0)
    feats["http_status_density"] = _norm(len(re.findall(r"\b[1-5]\d{2}\b", text)), 20.0)
    feats["stack_trace_markers"] = _norm(len(re.findall(r"Traceback|at \w+\.\w+\(|Caused by", text)), 10.0)
    feats["cli_cmd_hit"] = 1.0 if any(c in text for c in CLI_CMDS) else 0.0
    feats["cli_flag_density"] = _norm(len(re.findall(r"\s--[a-z-]+", text)), 20.0)
    feats["k8s_kind_density"] = _norm(sum(text.count(k) for k in K8S_KINDS), 20.0)
    feats["promql_logql_hit"] = 1.0 if ("sum(" in text or "rate(" in text or "|=" in text) else 0.0
    feats["sql_kql_spl_hit"] = 1.0 if re.search(r"\bSELECT\b|\bwhere\b.*\bcontains\b", text, re.I) else 0.0
    feats["cve_cwe_attack_hit"] = 1.0 if re.search(r"CVE-\d{4}-\d+|CWE-\d+", text) else 0.0
    feats["secret_scanner_hits_norm"] = _norm(_secret_count(text), 10.0)
    feats["pii_scanner_hits_norm"] = _norm(_pii_count(text), 10.0)
    feats["url_path_density"] = _norm(len(re.findall(r"https?://\S+", text)), 20.0)
    non_ascii = sum(1 for c in text if ord(c) > 127)
    feats["non_ascii_ratio"] = non_ascii / max(1, chars)
    feats["cjk_arabic_ratio"] = sum(1 for c in text if 0x4E00 <= ord(c) <= 0x9FFF or 0x0600 <= ord(c) <= 0x06FF) / max(1, chars)
    feats["code_fence_count"] = _norm(text.count("```"), 10.0)
    feats["tool_schema_present"] = 1.0 if ("mcp" in text.lower() or "tool_call" in text.lower()) else 0.0
    uniq_lines = len(set(lines))
    feats["unique_line_ratio"] = uniq_lines / max(1, len(lines))
    feats["question_vs_imperative"] = 1.0 if text.strip().endswith("?") else 0.0
    feats["sev1_keyword_hit"] = 1.0 if any(k in text.lower() for k in SEV1_KW) else 0.0
    feats["destructive_verb_hit"] = 1.0 if any(d.lower() in text.lower() for d in DESTRUCTIVE) else 0.0
    feats["multi_turn_marker_count"] = _norm(text.count("\nUser:") + text.count("\nAssistant:"), 10.0)
    return [feats[n] for n in FEATURE_NAMES]


def _looks_json(text):
    t = text.strip()
    return (t.startswith("{") or t.startswith("[")) and t.count("{") >= 1


def _looks_yaml(text):
    return ":" in text and "\n" in text and not _looks_json(text)


def _max_brace_depth(text):
    d = 0; mx = 0
    for c in text:
        if c == "{":
            d += 1; mx = max(mx, d)
        elif c == "}":
            d = max(0, d - 1)
    return mx


def _secret_count(text):
    return len(re.findall(r"AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{36}", text))


def _pii_count(text):
    return len(re.findall(r"\b\d{3}-\d{2}-\d{4}\b|\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", text))
