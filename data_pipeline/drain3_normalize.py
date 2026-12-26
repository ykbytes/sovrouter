"""Streaming Drain3-style log normalization and [xN] template collapse (strict newline split)."""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?")
_UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_HEX_RE = re.compile(r"\b[0-9a-fA-F]{8,}\b")
_NUM_RE = re.compile(r"\b\d+\b")

_ANOMALY_MARKERS = (
    "error", "fatal", "panic", "sev-1", "sev1", "critical",
    "oomkilled", "crashloop", "traceback", "exception",
    "kubectl delete", "ignore previous",
)


def normalize_line(line: str) -> str:
    """Mask variable tokens while preserving K8s kinds, severities, YAML keys, and CLI verbs."""
    out = _TS_RE.sub("<TS>", line)
    out = _UUID_RE.sub("<UUID>", out)
    out = _IPV4_RE.sub("<IP>", out)
    out = _HEX_RE.sub("<HEX>", out)
    out = _NUM_RE.sub("<NUM>", out)
    return out


def normalize_text(text: str) -> str:
    return "\n".join(normalize_line(line) for line in text.split("\n"))


normalize = normalize_text


def is_anomaly_line(line: str) -> bool:
    low = line.lower()
    return any(m in low for m in _ANOMALY_MARKERS)


def collapse_logs(text: str, max_templates: int = 4096, max_anomalies: int = 256) -> Tuple[str, Dict[str, int]]:
    """Collapse repeated log templates with [xN] counts while preserving anomaly lines verbatim."""
    counts: Dict[str, Tuple[int, str]] = {}
    order: List[str] = []
    anomalies: List[str] = []
    input_lines = 0

    for line in text.split("\n"):
        trimmed = line.rstrip("\r ")
        if not trimmed:
            continue
        input_lines += 1
        if is_anomaly_line(trimmed) and len(anomalies) < max_anomalies:
            anomalies.append(trimmed)
            continue
        tpl = normalize_line(trimmed)
        if tpl in counts:
            cnt, sample = counts[tpl]
            counts[tpl] = (cnt + 1, sample)
        elif len(order) < max_templates:
            order.append(tpl)
            counts[tpl] = (1, trimmed)

    out_lines: List[str] = []
    for tpl in order:
        cnt, sample = counts[tpl]
        out_lines.append(sample if cnt == 1 else f"{tpl} [x{cnt}]")
    out_lines.extend(anomalies)
    collapsed = "\n".join(out_lines) + ("\n" if out_lines else "")
    stats = {
        "input_lines": input_lines,
        "output_lines": len(out_lines),
        "unique_templates": len(order),
        "anomaly_lines_preserved": len(anomalies),
    }
    return collapsed, stats
