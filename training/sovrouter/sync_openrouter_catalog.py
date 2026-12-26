"""Sync live OpenRouter open-weight metadata into sovrouter.model_profiles.v4.

Zero user prompts ever leave your cluster! Preserves existing measured benchmark/probe
skills and online EMA statistics; assigns conservative SPDX license tiers
(`permissive_eu`, `review_required`, `eu_blocked`) and public 2026 priors for flagship
open-weight models so new checkpoints can be routed immediately with zero retraining.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEFAULT_URL = "https://openrouter.ai/api/v1/models"

# Canonical open-weight namespaces mapped to normalized family names.
OPENWEIGHT_PREFIXES: List[Tuple[str, str]] = [
    ("mistralai/", "mistralai"),
    ("qwen/", "qwen"),
    ("deepseek/", "deepseek"),
    ("google/gemma", "gemma"),
    ("nvidia/", "nvidia"),
    ("openai/gpt-oss", "gpt-oss"),
    ("z-ai/", "z-ai"),
    ("moonshotai/", "moonshotai"),
    ("minimax/", "minimax"),
    ("ibm-granite/", "ibm-granite"),
    ("microsoft/phi", "phi"),
    ("meta-llama/", "meta-llama"),
    ("allenai/", "allenai"),
    ("xiaomi/", "xiaomi"),
    ("tencent/", "tencent"),
    ("stepfun/", "stepfun"),
    ("prime-intellect/", "prime-intellect"),
    ("liquid/", "liquid"),
    ("upstage/", "upstage"),
    ("cohere/", "cohere"),
    ("nousresearch/", "nousresearch"),
    ("arcee-ai/", "arcee-ai"),
    ("baidu/", "baidu"),
]

NON_CANONICAL_SUFFIXES = (
    ":free",
    ":batch",
    ":tee",
    ":exacto",
    ":nitro",
    ":floor",
    ":extended",
    ":online",
    ":thinking",
    ":beta",
)

# Publicly reported Dec 2026 architecture & capability priors for flagship open-weight models.
# NOTE: These are cold-start priors (`openrouter_live_sync+public_prior_2026`) — NOT measured
# SovRouter offline benchmark rows. Replace with 400-query BULLPEN probe scores in production.
# Tuple: (active_params_b, total_params_b, tier_override, skills_dict)
BENCHMARK_PRIORS_2026: Dict[str, Tuple[Optional[float], Optional[float], Optional[str], Dict[str, float]]] = {
    # Mistral AI
    "mistralai/mistral-5-flash": (24.1, 422.1, "tier2_mid", {"coding": 0.91, "science_math": 0.84, "reasoning": 0.90, "long_context": 0.92, "cli_itops": 0.88, "general_qa": 0.89}),
    "mistralai/mistral-5-nano": (None, None, "tier1_fast", {"coding": 0.80, "science_math": 0.74, "reasoning": 0.78, "long_context": 0.88, "cli_itops": 0.80, "general_qa": 0.81}),
    "mistralai/mistral-large-4-0": (None, None, "tier3_frontier", {"coding": 0.89, "science_math": 0.90, "reasoning": 0.91, "long_context": 0.91, "cli_itops": 0.87, "general_qa": 0.91}),
    "mistralai/mistral-small-2603": (6.5, 119.0, "tier2_mid", {"coding": 0.84, "science_math": 0.82, "reasoning": 0.85, "long_context": 0.82, "cli_itops": 0.83, "general_qa": 0.84}),
    "mistralai/ministral-14b-2512": (14.0, 14.0, "tier1_fast", {"coding": 0.74, "science_math": 0.68, "reasoning": 0.71, "long_context": 0.78, "cli_itops": 0.76, "general_qa": 0.75}),
    "mistralai/ministral-8b-2512": (8.0, 8.0, "tier0_cpu_nano", {"coding": 0.69, "science_math": 0.62, "reasoning": 0.65, "long_context": 0.75, "cli_itops": 0.72, "general_qa": 0.71}),
    "mistralai/ministral-3b-2512": (3.0, 3.0, "tier0_cpu_nano", {"coding": 0.56, "science_math": 0.50, "reasoning": 0.53, "long_context": 0.68, "cli_itops": 0.60, "general_qa": 0.62}),
    "mistralai/codestral-2508": (None, None, "tier2_mid", {"coding": 0.86, "science_math": 0.64, "reasoning": 0.72, "long_context": 0.78, "cli_itops": 0.80, "general_qa": 0.68}),
    "mistralai/mistral-small-3.2-24b-instruct": (24.0, 24.0, "tier1_fast", {"coding": 0.77, "science_math": 0.72, "reasoning": 0.75, "long_context": 0.74, "cli_itops": 0.76, "general_qa": 0.78}),
    # Qwen
    "qwen/qwen4-35b-a3b": (3.0, 35.0, "tier1_fast", {"coding": 0.86, "science_math": 0.79, "reasoning": 0.82, "long_context": 0.90, "cli_itops": 0.84, "general_qa": 0.83}),
    "qwen/qwen4-max": (None, None, "tier3_frontier", {"coding": 0.93, "science_math": 0.92, "reasoning": 0.93, "long_context": 0.92, "cli_itops": 0.89, "general_qa": 0.93}),
    "qwen/qwen3.8-27b": (27.0, 27.0, "tier2_mid", {"coding": 0.84, "science_math": 0.81, "reasoning": 0.83, "long_context": 0.89, "cli_itops": 0.82, "general_qa": 0.83}),
    "qwen/qwen3.8-flash": (None, None, "tier1_fast", {"coding": 0.82, "science_math": 0.78, "reasoning": 0.81, "long_context": 0.89, "cli_itops": 0.81, "general_qa": 0.82}),
    "qwen/qwen3.8-omni-flash": (None, None, "tier1_fast", {"coding": 0.79, "science_math": 0.76, "reasoning": 0.79, "long_context": 0.88, "cli_itops": 0.78, "general_qa": 0.82}),
    "qwen/qwen3.7-flash": (None, None, "tier0_cpu_nano", {"coding": 0.76, "science_math": 0.73, "reasoning": 0.75, "long_context": 0.86, "cli_itops": 0.76, "general_qa": 0.77}),
    "qwen/qwen3.6-35b-a3b": (3.0, 35.0, "tier1_fast", {"coding": 0.81, "science_math": 0.75, "reasoning": 0.78, "long_context": 0.80, "cli_itops": 0.79, "general_qa": 0.79}),
    # DeepSeek
    "deepseek/deepseek-v4.1-flash-1214": (None, 552.0, "tier3_frontier", {"coding": 0.94, "science_math": 0.92, "reasoning": 0.93, "long_context": 0.94, "cli_itops": 0.93, "general_qa": 0.89}),
    "deepseek/deepseek-v4.1-flash-1017": (None, 552.0, "tier2_mid", {"coding": 0.91, "science_math": 0.90, "reasoning": 0.91, "long_context": 0.92, "cli_itops": 0.90, "general_qa": 0.88}),
    "deepseek/deepseek-v4.1-flash": (None, 552.0, "tier2_mid", {"coding": 0.90, "science_math": 0.89, "reasoning": 0.90, "long_context": 0.92, "cli_itops": 0.89, "general_qa": 0.87}),
    "deepseek/deepseek-v4-pro": (None, None, "tier3_frontier", {"coding": 0.92, "science_math": 0.93, "reasoning": 0.94, "long_context": 0.90, "cli_itops": 0.89, "general_qa": 0.91}),
    "deepseek/deepseek-v4-flash": (None, None, "tier1_fast", {"coding": 0.84, "science_math": 0.83, "reasoning": 0.85, "long_context": 0.89, "cli_itops": 0.84, "general_qa": 0.83}),
    # Google Gemma
    "google/gemma-4-26b-a4b-it": (3.8, 25.2, "tier1_fast", {"coding": 0.78, "science_math": 0.78, "reasoning": 0.80, "long_context": 0.79, "cli_itops": 0.77, "general_qa": 0.82}),
    "google/gemma-4-31b-it": (31.0, 31.0, "tier2_mid", {"coding": 0.81, "science_math": 0.81, "reasoning": 0.83, "long_context": 0.80, "cli_itops": 0.79, "general_qa": 0.84}),
    "google/gemma-3-12b-it": (12.0, 12.0, "tier0_cpu_nano", {"coding": 0.68, "science_math": 0.66, "reasoning": 0.67, "long_context": 0.71, "cli_itops": 0.66, "general_qa": 0.73}),
    "google/gemma-3-27b-it": (27.0, 27.0, "tier1_fast", {"coding": 0.74, "science_math": 0.73, "reasoning": 0.74, "long_context": 0.74, "cli_itops": 0.71, "general_qa": 0.79}),
    # NVIDIA Nemotron
    "nvidia/nemotron-3.5-lightning": (3.0, 30.0, "tier1_fast", {"coding": 0.83, "science_math": 0.82, "reasoning": 0.83, "long_context": 0.82, "cli_itops": 0.84, "general_qa": 0.82}),
    "nvidia/nemotron-3.5-super-vl": (None, None, "tier2_mid", {"coding": 0.86, "science_math": 0.85, "reasoning": 0.87, "long_context": 0.90, "cli_itops": 0.85, "general_qa": 0.86}),
    "nvidia/nemotron-3-super-120b-a12b": (12.0, 120.0, "tier2_mid", {"coding": 0.85, "science_math": 0.84, "reasoning": 0.86, "long_context": 0.82, "cli_itops": 0.83, "general_qa": 0.84}),
    "nvidia/nemotron-3-ultra-550b-a55b": (55.0, 550.0, "tier3_frontier", {"coding": 0.90, "science_math": 0.91, "reasoning": 0.92, "long_context": 0.84, "cli_itops": 0.87, "general_qa": 0.90}),
    # OpenAI gpt-oss
    "openai/gpt-oss-20b": (3.6, 20.9, "tier1_fast", {"coding": 0.80, "science_math": 0.81, "reasoning": 0.82, "long_context": 0.72, "cli_itops": 0.78, "general_qa": 0.80}),
    "openai/gpt-oss-120b": (5.1, 117.0, "tier3_frontier", {"coding": 0.89, "science_math": 0.90, "reasoning": 0.91, "long_context": 0.74, "cli_itops": 0.84, "general_qa": 0.89}),
    "openai/gpt-oss-safeguard-20b": (3.6, 20.9, "tier1_fast", {"coding": 0.70, "science_math": 0.68, "reasoning": 0.78, "long_context": 0.70, "cli_itops": 0.82, "general_qa": 0.75}),
    # Z.ai GLM
    "z-ai/glm-5.3-flash": (18.0, 320.0, "tier2_mid", {"coding": 0.88, "science_math": 0.85, "reasoning": 0.87, "long_context": 0.91, "cli_itops": 0.85, "general_qa": 0.86}),
    "z-ai/glm-5.3": (None, None, "tier3_frontier", {"coding": 0.90, "science_math": 0.88, "reasoning": 0.90, "long_context": 0.92, "cli_itops": 0.87, "general_qa": 0.89}),
    "z-ai/glm-5.4": (None, None, "tier3_frontier", {"coding": 0.92, "science_math": 0.91, "reasoning": 0.92, "long_context": 0.93, "cli_itops": 0.88, "general_qa": 0.91}),
    "z-ai/glm-4.7-flash": (None, None, "tier1_fast", {"coding": 0.79, "science_math": 0.75, "reasoning": 0.77, "long_context": 0.74, "cli_itops": 0.78, "general_qa": 0.77}),
    # Moonshot Kimi
    "moonshotai/kimi-k3.2-flash": (None, None, "tier2_mid", {"coding": 0.85, "science_math": 0.83, "reasoning": 0.85, "long_context": 0.91, "cli_itops": 0.82, "general_qa": 0.85}),
    "moonshotai/kimi-k2.7-code": (None, None, "tier2_mid", {"coding": 0.89, "science_math": 0.78, "reasoning": 0.82, "long_context": 0.82, "cli_itops": 0.83, "general_qa": 0.78}),
    "moonshotai/kimi-k3.1-pro": (None, None, "tier3_frontier", {"coding": 0.90, "science_math": 0.89, "reasoning": 0.91, "long_context": 0.92, "cli_itops": 0.86, "general_qa": 0.90}),
    # MiniMax
    "minimax/minimax-m3.1-flash": (None, None, "tier1_fast", {"coding": 0.82, "science_math": 0.78, "reasoning": 0.81, "long_context": 0.90, "cli_itops": 0.80, "general_qa": 0.81}),
    "minimax/minimax-m4": (None, None, "tier3_frontier", {"coding": 0.89, "science_math": 0.87, "reasoning": 0.89, "long_context": 0.91, "cli_itops": 0.85, "general_qa": 0.89}),
    # IBM Granite & Microsoft Phi
    "ibm-granite/granite-4.2-8b": (8.0, 8.0, "tier0_cpu_nano", {"coding": 0.72, "science_math": 0.76, "reasoning": 0.78, "long_context": 0.72, "cli_itops": 0.78, "general_qa": 0.76}),
    "microsoft/phi-4": (14.0, 14.0, "tier0_cpu_nano", {"coding": 0.73, "science_math": 0.77, "reasoning": 0.75, "long_context": 0.45, "cli_itops": 0.68, "general_qa": 0.73}),
    # Xiaomi, Tencent, StepFun, Prime Intellect, Liquid, Upstage
    "xiaomi/mimo-v2.6-flash": (None, None, "tier1_fast", {"coding": 0.83, "science_math": 0.81, "reasoning": 0.83, "long_context": 0.89, "cli_itops": 0.80, "general_qa": 0.81}),
    "tencent/hy4.1-flash": (None, None, "tier1_fast", {"coding": 0.80, "science_math": 0.78, "reasoning": 0.80, "long_context": 0.88, "cli_itops": 0.77, "general_qa": 0.80}),
    "stepfun/step-5": (None, None, "tier3_frontier", {"coding": 0.87, "science_math": 0.88, "reasoning": 0.89, "long_context": 0.90, "cli_itops": 0.83, "general_qa": 0.87}),
    "prime-intellect/intellect-4": (None, None, "tier2_mid", {"coding": 0.86, "science_math": 0.88, "reasoning": 0.89, "long_context": 0.88, "cli_itops": 0.82, "general_qa": 0.82}),
    "liquid/lfm-3-1.7b": (1.7, 1.7, "tier0_cpu_nano", {"coding": 0.50, "science_math": 0.49, "reasoning": 0.54, "long_context": 0.74, "cli_itops": 0.55, "general_qa": 0.58}),
    "upstage/solar-pro4": (None, None, "tier1_fast", {"coding": 0.80, "science_math": 0.78, "reasoning": 0.80, "long_context": 0.85, "cli_itops": 0.78, "general_qa": 0.82}),
    # Meta Llama (EU-blocked multimodal / audit-only entries)
    "meta-llama/llama-4-scout": (17.0, 109.0, "tier1_fast", {"coding": 0.80, "science_math": 0.76, "reasoning": 0.78, "long_context": 0.92, "cli_itops": 0.79, "general_qa": 0.82}),
    "meta-llama/llama-4-maverick": (17.0, 400.0, "tier2_mid", {"coding": 0.85, "science_math": 0.83, "reasoning": 0.84, "long_context": 0.88, "cli_itops": 0.82, "general_qa": 0.86}),
}


def detect_family(model_id: str) -> Optional[str]:
    low = model_id.lower()
    for prefix, family in OPENWEIGHT_PREFIXES:
        if low.startswith(prefix):
            return family
    return None


def is_non_canonical_variant(model_id: str) -> bool:
    return any(model_id.endswith(suf) for suf in NON_CANONICAL_SUFFIXES) or ":" in model_id


def _prices_per_m(pricing: dict) -> Optional[Tuple[float, float, float]]:
    """Return `(input_per_m, output_per_m, blended_3to1_per_m)`, or None if sentinel/negative."""
    try:
        p_raw = float(pricing.get("prompt") or 0.0) * 1e6
        c_raw = float(pricing.get("completion") or 0.0) * 1e6
    except Exception:
        return None
    if p_raw < 0 or c_raw < 0:
        return None
    blended = round(0.75 * p_raw + 0.25 * c_raw, 6)
    return round(p_raw, 6), round(c_raw, 6), blended


def _tier_for_cost(cost_per_m: float, ctx: int) -> str:
    if cost_per_m <= 0.10 and ctx < 500_000:
        return "tier0_cpu_nano"
    if cost_per_m <= 0.35:
        return "tier1_fast"
    if cost_per_m <= 1.50:
        return "tier2_mid"
    return "tier3_frontier"


def _joules_for_tier(tier: str) -> float:
    return {
        "tier0_cpu_nano": 18.0,
        "tier1_fast": 42.0,
        "tier2_mid": 115.0,
        "tier3_frontier": 320.0,
    }.get(tier, 50.0)


def classify_openweight_license(model_id: str) -> Tuple[str, str, bool]:
    """Return conservative `(license_spdx, license_tier, eu_license_ok)`.

    Only unmodified OSI Apache-2.0 / MIT open-weight releases receive `permissive_eu`.
    Models with revenue caps, MaaS clauses, Gemma terms, or OpenMDW-1.1 receive `review_required`.
    EU-restricted multimodal Llama 4 / MNPL Codestral / proprietary APIs receive `eu_blocked`.
    """
    low = model_id.lower()

    # Hard-blocked EU-restricted or proprietary models.
    if low.startswith(("meta-llama/llama-4", "meta-llama/llama-guard-4")) or ("llama-3.2" in low and "vision" in low):
        return "Llama-4-Community", "eu_blocked", False
    if low.startswith("mistralai/codestral"):
        return "MNPL", "eu_blocked", False
    if low.startswith(("anthropic/", "google/gemini", "x-ai/")) or (
        low.startswith("openai/") and not low.startswith("openai/gpt-oss")
    ):
        return "Proprietary", "eu_blocked", False

    # Verified unmodified Apache-2.0 / MIT open-weight models.
    if low.startswith(("mistralai/mistral-small-2603", "mistralai/ministral-", "mistralai/mistral-small-3", "mistralai/mistral-small-24b-", "mistralai/devstral-", "mistralai/mistral-nemo")):
        return "Apache-2.0", "permissive_eu", True
    if low in {"qwen/qwen4-35b-a3b", "qwen/qwen3.8-27b", "qwen/qwen3.8-flash", "qwen/qwen3.8-omni-flash", "qwen/qwen3.7-flash", "qwen/qwen3.6-35b-a3b", "qwen/qwen3.6-27b"} or low.startswith(("qwen/qwen3-", "qwen/qwen2.5-")):
        return "Apache-2.0", "permissive_eu", True
    if low.startswith("deepseek/deepseek-"):
        return "MIT", "permissive_eu", True
    if low.startswith("openai/gpt-oss-"):
        return "Apache-2.0", "permissive_eu", True
    if low.startswith("ibm-granite/granite-"):
        return "Apache-2.0", "permissive_eu", True
    if low.startswith("microsoft/phi-4"):
        return "MIT", "permissive_eu", True
    if low in {"z-ai/glm-5.3-flash", "z-ai/glm-4.7-flash", "z-ai/glm-4.5-air"}:
        return "MIT", "permissive_eu", True
    if low.startswith("allenai/"):
        return "Apache-2.0", "permissive_eu", True

    # Self-hostable open-weight models requiring legal/terms review.
    if low.startswith(("mistralai/mistral-5-flash", "mistralai/mistral-5-nano")):
        return "Mistral-Ecosystem-OW-5", "review_required", False
    if low.startswith(("mistralai/mistral-large-", "mistralai/mistral-medium-", "mistralai/pixtral-", "mistralai/voxtral-")):
        return "Mistral-Ecosystem-OW", "review_required", False
    if low.startswith(("google/gemma-4", "google/gemma-3", "google/gemma-2")):
        return "Apache-2.0+Gemma-Terms", "review_required", False
    if low.startswith("nvidia/nemotron-"):
        return "OpenMDW-1.1", "review_required", False
    return "custom-openweight-review", "review_required", False


def _default_unprobed_skills(ctx: int, supports_thinking: bool, supports_tools: bool) -> Dict[str, float]:
    long_s = 0.85 if ctx >= 900_000 else (0.72 if ctx >= 200_000 else (0.60 if ctx >= 65_536 else 0.42))
    reason_s = 0.68 if supports_thinking else 0.52
    cli_s = 0.64 if supports_tools else 0.50
    return {
        "coding": 0.62 if supports_tools else 0.52,
        "science_math": 0.60 if supports_thinking else 0.50,
        "reasoning": reason_s,
        "long_context": long_s,
        "cli_itops": cli_s,
        "general_qa": 0.60,
    }


def _load_catalog_data(source_url: str, source_file: Optional[Path]) -> List[dict]:
    if source_file is not None:
        raw = json.loads(source_file.read_text(encoding="utf-8"))
    else:
        req = urllib.request.Request(source_url, headers={"User-Agent": "sovrouter-catalog-sync/4.1"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    if isinstance(raw, dict):
        return list(raw.get("data") or [])
    if isinstance(raw, list):
        return raw
    return []


def _priority_key(item: dict) -> Tuple[int, int, int]:
    mid = str(item.get("id") or "")
    has_prior = 1 if mid in BENCHMARK_PRIORS_2026 else 0
    ctx = int(item.get("context_length") or 0)
    created = int(item.get("created") or 0)
    return (has_prior, 1 if ctx >= 200_000 else 0, created)


def _push_to_proxy(proxy_url: str, registry: dict) -> dict:
    token = os.environ.get("SOVROUTER_ADMIN_TOKEN", "").strip()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(
        proxy_url.rstrip("/") + "/admin/models/bulk",
        data=json.dumps(registry).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def sync_openrouter_into_registry(
    registry_path: Optional[Path],
    out_path: Path,
    *,
    max_new: int = 80,
    eu_policy: str = "permissive",
    open_weights_only: bool = True,
    keep_variants: bool = False,
    allow_review_eu: bool = False,
    dry_run_url: str = DEFAULT_URL,
    source_file: Optional[Path] = None,
    custom_model_json: Optional[Path] = None,
    push_to_proxy: Optional[str] = None,
) -> dict:
    data = _load_catalog_data(dry_run_url, source_file)

    if registry_path and registry_path.is_file():
        reg = json.loads(registry_path.read_text(encoding="utf-8"))
    else:
        reg = {
            "schema": "sovrouter.model_profiles.v4",
            "version": "v4.1-openweight-2026",
            "skill_scale": 3.5,
            "lambda_cost": 0.25,
            "lambda_joules": 0.0005,
            "ema_alpha": 0.05,
            "min_obs_blend": 25.0,
            "models": [],
        }

    by_id: Dict[str, dict] = {m["model_id"]: m for m in reg.get("models", [])}
    now = int(time.time())
    updated = 0
    added = 0
    skipped_negative = 0
    skipped_variant = 0
    families_seen: set[str] = set()

    # Sort so flagship/prior models and newest releases are included first when capped by max_new.
    for item in sorted(data, key=_priority_key, reverse=True):
        mid = str(item.get("id") or "").strip()
        if not mid:
            continue
        if not keep_variants and is_non_canonical_variant(mid):
            skipped_variant += 1
            continue
        family = detect_family(mid)
        if open_weights_only and family is None:
            continue
        family = family or (mid.split("/", 1)[0] if "/" in mid else "custom")
        prices = _prices_per_m(item.get("pricing") or {})
        if prices is None:
            skipped_negative += 1
            continue
        in_cost, out_cost, blended = prices
        ctx = int(item.get("context_length") or 0)
        if ctx <= 0:
            continue

        params = set(item.get("supported_parameters") or [])
        supports_thinking = (
            "reasoning" in params
            or "include_reasoning" in params
            or "thinking" in mid.lower()
            or "-r1" in mid.lower()
        )
        supports_tools = "tools" in params
        lic_spdx, lic_tier, lic_eu_ok = classify_openweight_license(mid)
        if eu_policy == "permissive" and lic_tier != "permissive_eu":
            continue
        if eu_policy == "self_hostable" and lic_tier == "eu_blocked":
            continue

        eu_ok_final = True if (lic_tier == "permissive_eu" or (allow_review_eu and lic_tier == "review_required")) else False
        open_weights_flag = lic_spdx != "Proprietary"
        prior = BENCHMARK_PRIORS_2026.get(mid)

        if mid in by_id:
            # Refresh live metadata ONLY — preserve measured skills & online EMA stats!
            slot = by_id[mid]
            if blended > 0:
                slot["cost_blended_per_m"] = blended
                slot["input_cost_per_m"] = in_cost
                slot["output_cost_per_m"] = out_cost
            slot["max_ctx_tokens"] = ctx
            slot["supports_thinking"] = bool(slot.get("supports_thinking") or supports_thinking)
            slot["supports_tools"] = bool(slot.get("supports_tools") or supports_tools)
            slot["family"] = slot.get("family") or family
            slot["license_spdx"] = slot.get("license_spdx") or lic_spdx
            slot["license_tier"] = slot.get("license_tier") or lic_tier
            slot["open_weights"] = open_weights_flag
            slot["last_updated_epoch_s"] = now
            families_seen.add(family)
            updated += 1
        elif added < max_new:
            if prior is not None:
                active_b, total_b, tier_override, skills = prior
                tier = tier_override or _tier_for_cost(blended, ctx)
                source_tag = "openrouter_live_sync+public_prior_2026"
            else:
                active_b, total_b = None, None
                tier = _tier_for_cost(blended, ctx)
                skills = _default_unprobed_skills(ctx, supports_thinking, supports_tools)
                source_tag = "openrouter_catalog_sync_unprobed"
            by_id[mid] = {
                "model_id": mid,
                "family": family,
                "license_spdx": lic_spdx,
                "license_tier": lic_tier,
                "tier": tier,
                "quant": "fp8",
                "max_ctx_tokens": ctx,
                "cost_blended_per_m": blended,
                "input_cost_per_m": in_cost,
                "output_cost_per_m": out_cost,
                "joules_per_query": _joules_for_tier(tier),
                "eu_license_ok": eu_ok_final,
                "supports_thinking": supports_thinking,
                "supports_tools": supports_tools,
                "open_weights": open_weights_flag,
                "active_params_b": active_b,
                "total_params_b": total_b,
                "profile_source": source_tag,
                "skills": dict(skills),
                "bias": 0.0,
                "obs_count": 0,
                "emp_pass_ema": round(sum(skills.values()) / len(skills), 4),
                "skill_ema": dict(skills),
                "last_updated_epoch_s": now,
            }
            families_seen.add(family)
            added += 1

    if custom_model_json is not None and custom_model_json.is_file():
        custom = json.loads(custom_model_json.read_text(encoding="utf-8"))
        entries = custom if isinstance(custom, list) else [custom]
        for entry in entries:
            mid = str(entry.get("model_id") or "").strip()
            if mid:
                by_id[mid] = entry
                families_seen.add(str(entry.get("family") or "custom"))
                added += 1

    reg["models"] = list(by_id.values())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")

    summary = {
        "catalog_seen": len(data),
        "updated_existing": updated,
        "added_new": added,
        "skipped_negative_price": skipped_negative,
        "skipped_non_canonical_variant": skipped_variant,
        "families_count": len(families_seen),
        "families": sorted(families_seen),
        "total_models": len(reg["models"]),
        "out": str(out_path),
    }
    if push_to_proxy:
        summary["proxy_push"] = _push_to_proxy(push_to_proxy, reg)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Sync live OpenRouter open-weight metadata into SovRouter registry")
    ap.add_argument("--in-registry", type=str, default=None)
    ap.add_argument("--out", type=str, default="models/model_profiles_openweight_2026.json")
    ap.add_argument("--source-url", type=str, default=DEFAULT_URL)
    ap.add_argument("--source-file", type=str, default=None, help="Offline JSON snapshot for air-gapped sync")
    ap.add_argument("--max-new", type=int, default=80)
    ap.add_argument("--eu-only", action="store_true", help="Alias for --eu-policy permissive")
    ap.add_argument("--eu-policy", choices=("permissive", "self_hostable", "all"), default="permissive")
    ap.add_argument("--allow-review-eu", action="store_true", help="Explicitly set eu_license_ok=true on review_required entries")
    ap.add_argument("--include-closed", action="store_true", help="Include non-open-weight namespaces")
    ap.add_argument("--keep-variants", action="store_true", help="Keep :free/:batch/:tee alias variants")
    ap.add_argument("--add-custom-model-json", type=str, default=None, help="Merge custom local vLLM/SGLang model JSON")
    ap.add_argument("--push-to-proxy", type=str, default=None, help="POST resulting registry to <url>/admin/models/bulk")
    args = ap.parse_args()

    policy = "permissive" if args.eu_only else args.eu_policy
    res = sync_openrouter_into_registry(
        Path(args.in_registry) if args.in_registry else None,
        Path(args.out),
        max_new=args.max_new,
        eu_policy=policy,
        open_weights_only=not args.include_closed,
        keep_variants=args.keep_variants,
        allow_review_eu=args.allow_review_eu,
        dry_run_url=args.source_url,
        source_file=Path(args.source_file) if args.source_file else None,
        custom_model_json=Path(args.add_custom_model_json) if args.add_custom_model_json else None,
        push_to_proxy=args.push_to_proxy,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
