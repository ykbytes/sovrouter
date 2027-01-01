#!/usr/bin/env python3
"""Sync live model prices, capabilities, metadata, discovery, and local Ollama models.

Works with zero API keys required using the public OpenRouter and OpenCode model catalogs
plus optional local Ollama `/api/tags`. Never touches secrets, never removes custom models,
and marks heuristic cold-start capability estimates explicitly for unseen discovered models.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

OPENROUTER_CATALOG_URL = "https://openrouter.ai/api/v1/models"
OPENCODE_CATALOG_URL = "https://opencode.ai/zen/v1/models"
OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENCODE_BASE_URL = "https://opencode.ai/inference/openai/v1"
OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"

DOMAINS = (
    "coding",
    "cli_itops",
    "science_math",
    "reasoning",
    "general_qa",
    "long_context",
)

# Priority provider prefixes for balanced multi-vendor `--discover`.
DISCOVERY_PROVIDERS = (
    "anthropic",
    "openai",
    "google",
    "deepseek",
    "qwen",
    "mistralai",
    "moonshotai",
    "z-ai",
    "x-ai",
    "meta-llama",
    "nvidia",
)

SKIP_VARIANT_SUFFIXES = (
    ":batch",
    ":tee",
    ":nitro",
    ":floor",
    ":online",
    ":extended",
    ":thinking",
    ":exacto",
)

EU_PROVIDERS = {"mistral", "mistralai"}
US_PROVIDERS = {
    "anthropic",
    "openai",
    "google",
    "x-ai",
    "meta-llama",
    "meta",
    "nvidia",
    "cohere",
    "amazon",
    "microsoft",
}
LOCAL_PROVIDERS = {"vllm", "sglang", "ollama"}

SKIP_NAME_TOKENS = (
    "guard",
    "embed",
    "whisper",
    "tts",
    "stt",
    "asr",
    "rerank",
    "moderation",
    "image",
    "video",
    "lyria",
    "sora",
    "veo",
    "dall-e",
    "flux",
    "nano-banana",
    "switchyard",
    "decision",
)

FAST_TOKENS = ("flash", "mini", "nano", "haiku", "lite", "lightning", "fast", "small", "scout")
CODER_TOKENS = ("coder", "codex", "sonnet", "opus", "gpt-5", "gpt-6", "deepseek-v4", "deepseek-v3", "devstral")


def _has_token(text: str, tokens: tuple[str, ...]) -> bool:
    """Match model-ID tokens on non-alphanumeric boundaries (avoids 'gemini' matching 'mini')."""
    low = text.lower()
    return any(re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", low) for t in tokens)


def _has_prefix_token(text: str, tokens: tuple[str, ...]) -> bool:
    low = text.lower()
    return any(re.search(rf"(?<![a-z0-9]){re.escape(t)}", low) for t in tokens)


def fetch_json(url: str, timeout: int = 15) -> dict[str, Any] | None:
    """Fetch JSON via curl with stdlib urllib fallback (no API keys sent)."""
    try:
        out = subprocess.check_output(
            ["curl", "-sfS", "--max-time", str(timeout), url],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        data = json.loads(out)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "synapsegate-sync-models/10"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        return None
    return None


def _to_float_or_none(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def infer_sovereignty(model_id: str, provider: str = "", upstream_url: str = "") -> str:
    prov = (provider or "").strip().lower()
    url = (upstream_url or "").strip().lower()
    mid = (model_id or "").strip().lower()
    prefix = mid.split("/", 1)[0] if "/" in mid else ""

    if prov in LOCAL_PROVIDERS or any(
        h in url for h in ("127.0.0.1", "localhost", "::1", ".svc.cluster.local")
    ):
        return "local"
    if prov in EU_PROVIDERS or prefix in EU_PROVIDERS or "api.mistral.ai" in url:
        return "eu"
    if prefix in US_PROVIDERS:
        return "us"
    return "global"


def infer_latency_tier(model_id: str, input_usd_per_1m: float, is_reasoning: bool) -> str:
    if _has_token(model_id, FAST_TOKENS):
        return "fast"
    if is_reasoning or input_usd_per_1m >= 2.0:
        return "deliberate"
    return "standard"


def infer_is_free(model_id: str, input_usd_per_1m: float, output_usd_per_1m: float) -> bool:
    return model_id.endswith(":free") or (input_usd_per_1m == 0.0 and output_usd_per_1m == 0.0)


def build_tags(
    *,
    model_id: str,
    context_window: int,
    supports_vision: bool,
    supports_json_schema: bool,
    supports_tools: bool,
    supports_prompt_caching: bool,
    is_reasoning: bool,
    is_open_weight: bool,
    is_free: bool,
    input_usd_per_1m: float,
    output_usd_per_1m: float,
    cold_start: bool = False,
) -> list[str]:
    low = model_id.lower()
    tags: list[str] = []

    is_frontier = (
        not is_free
        and (
            input_usd_per_1m >= 1.5
            or output_usd_per_1m >= 7.0
            or any(
                t in low
                for t in (
                    "opus",
                    "sonnet-5",
                    "gpt-5.5",
                    "gpt-6",
                    "gemini-4-neon",
                    "gemini-4-carbon",
                    "deepseek-v4-pro",
                    "qwen4-max",
                    "mistral-large-4",
                    "grok-4.7",
                )
            )
        )
    )
    if is_frontier:
        tags.append("frontier")
    if supports_tools and _has_prefix_token(low, CODER_TOKENS) and not is_free:
        tags.append("coding-tier1")
    if context_window >= 256_000:
        tags.append("long-context")
    if supports_vision:
        tags.append("vision")
    if supports_json_schema:
        tags.append("json-schema")
    if is_reasoning:
        tags.append("reasoning")
    if is_open_weight:
        tags.append("openweight")
    if is_free:
        tags.append("free")
    if supports_prompt_caching:
        tags.append("prompt-cache")
    if _has_token(low, FAST_TOKENS):
        tags.append("fast")
    if cold_start:
        tags.append("cold-start-estimate")
    return tags


def estimate_cold_start_capabilities(
    *,
    model_id: str,
    input_usd_per_1m: float,
    output_usd_per_1m: float,
    context_window: int,
    is_reasoning: bool,
    is_free: bool,
    is_open_weight: bool,
    supports_tools: bool,
) -> tuple[float, dict[str, float]]:
    """Heuristic cold-start prior from catalog metadata ONLY.

    These are intentionally conservative placeholders for unseen models (tagged
    ``cold-start-estimate``) — NOT measured benchmark scores. Run
    ``synapsegate probe`` to calibrate real per-domain quality.
    """
    low = model_id.lower()
    blended = 0.6 * max(0.0, input_usd_per_1m) + 0.4 * max(0.0, output_usd_per_1m)

    if is_free:
        base = 0.77
    elif blended >= 8.0:
        base = 0.92
    elif blended >= 3.0:
        base = 0.89
    elif blended >= 1.0:
        base = 0.86
    elif blended >= 0.35:
        base = 0.83
    else:
        base = 0.79

    if is_open_weight and not is_free:
        base = min(0.90, base + 0.01)
    if _has_token(low, ("flash", "mini", "nano", "haiku", "lite", "small")) and base > 0.82:
        base -= 0.02

    base = round(max(0.70, min(0.93, base)), 2)

    caps = {
        "coding": base + (0.02 if any(t in low for t in ("coder", "codex", "sonnet", "opus", "deepseek")) else 0.0),
        "cli_itops": base + (0.01 if supports_tools else -0.04),
        "science_math": base + (0.03 if is_reasoning else -0.01),
        "reasoning": base + (0.03 if is_reasoning else -0.01),
        "general_qa": base,
        "long_context": base + (0.02 if context_window >= 500_000 else (0.0 if context_window >= 128_000 else -0.05)),
    }
    caps = {k: round(max(0.60, min(0.95, v)), 2) for k, v in caps.items()}
    return base, caps


def parse_openrouter_entry(info: dict[str, Any]) -> dict[str, Any] | None:
    mid = info.get("id")
    if not isinstance(mid, str) or not mid:
        return None
    pr = info.get("pricing") or {}
    p_in_raw = _to_float_or_none(pr.get("prompt"))
    p_out_raw = _to_float_or_none(pr.get("completion"))
    if p_in_raw is None or p_out_raw is None or p_in_raw < 0 or p_out_raw < 0:
        return None
    pi = round(p_in_raw * 1e6, 5)
    po = round(p_out_raw * 1e6, 5)
    cr_raw = _to_float_or_none(pr.get("input_cache_read"))
    cr_1m = round(cr_raw * 1e6, 5) if (cr_raw is not None and cr_raw >= 0) else None
    ctx = int(info.get("context_length") or 131_072)
    arch = info.get("architecture") or {}
    in_mods = [str(x).lower() for x in (arch.get("input_modalities") or [])]
    out_mods = [str(x).lower() for x in (arch.get("output_modalities") or ["text"])]
    sp = {str(x).lower() for x in (info.get("supported_parameters") or [])}

    supports_vision = any(m.startswith("image") for m in in_mods)
    supports_json_schema = "structured_outputs" in sp or "response_format" in sp
    supports_tools = "tools" in sp
    supports_prompt_caching = cr_1m is not None
    is_reasoning = "reasoning" in sp
    is_open_weight = bool(info.get("is_open_weight"))
    is_free = infer_is_free(mid, pi, po)
    sovereignty = infer_sovereignty(mid, "open_router", OPENROUTER_BASE_URL)
    exp = info.get("expiration_date")

    return {
        "id": mid,
        "provider": "open_router",
        "upstream_url": OPENROUTER_BASE_URL,
        "api_key_env": "OPENROUTER_API_KEY",
        "input_usd_per_1m": pi,
        "output_usd_per_1m": po,
        "cache_read_usd_per_1m": cr_1m,
        "context_window": ctx,
        "supports_vision": supports_vision,
        "supports_json_schema": supports_json_schema,
        "supports_tools": supports_tools,
        "supports_prompt_caching": supports_prompt_caching,
        "is_reasoning": is_reasoning,
        "is_open_weight": is_open_weight,
        "is_free": is_free,
        "sovereignty": sovereignty,
        "out_modalities": out_mods,
        "created": int(info.get("created") or 0),
        "expiration_date": str(exp) if exp else None,
        "license": "open-weight" if is_open_weight else "proprietary",
    }


def parse_opencode_entry(info: dict[str, Any]) -> dict[str, Any] | None:
    mid = info.get("id")
    if not isinstance(mid, str) or not mid:
        return None
    if info.get("type") not in (None, "chat"):
        return None
    cost_text = (info.get("cost") or {}).get("text") or {}
    in_cost = cost_text.get("input") or {}
    out_cost = cost_text.get("output") or {}
    pi_raw = _to_float_or_none(in_cost.get("price"))
    po_raw = _to_float_or_none(out_cost.get("price"))
    if pi_raw is None or po_raw is None or pi_raw < 0 or po_raw < 0:
        return None
    pi = round(pi_raw, 5)
    po = round(po_raw, 5)
    cache_obj = in_cost.get("cache") or {}
    cr_raw = _to_float_or_none(cache_obj.get("read")) if isinstance(cache_obj, dict) else None
    cr_1m = round(cr_raw, 5) if (cr_raw is not None and cr_raw >= 0) else None

    ctx = int((info.get("limit") or {}).get("context") or 0)
    if ctx <= 0:
        return None
    mods = info.get("modalities") or {}
    in_mods = [str(x).lower() for x in (mods.get("input") or [])]
    out_mods = [str(x).lower() for x in (mods.get("output") or ["text"])]
    caps = info.get("capabilities") or {}
    tools_obj = caps.get("tools")
    reas_obj = caps.get("reasoning")
    supports_vision = any(m.startswith("image") for m in in_mods)
    supports_tools = bool(tools_obj.get("supported")) if isinstance(tools_obj, dict) else bool(tools_obj)
    supports_json_schema = bool(caps.get("structured_output"))
    is_reasoning = bool(reas_obj.get("supported")) if isinstance(reas_obj, dict) else bool(reas_obj)
    supports_prompt_caching = cr_1m is not None or bool((caps.get("cache") or {}).get("implicit"))
    is_open_weight = bool(info.get("open_weights"))
    is_free = infer_is_free(mid, pi, po)
    rel = str(info.get("release_date") or "")
    created_score = 0
    if len(rel) >= 10:
        try:
            created_score = int(dt.date.fromisoformat(rel[:10]).strftime("%Y%m%d"))
        except ValueError:
            created_score = 0

    return {
        "id": f"opencode/{mid}",
        "upstream_model": mid,
        "provider": "open_code",
        "upstream_url": OPENCODE_BASE_URL,
        "api_key_env": "OPENCODE_API_KEY",
        "input_usd_per_1m": pi,
        "output_usd_per_1m": po,
        "cache_read_usd_per_1m": cr_1m,
        "context_window": ctx,
        "supports_vision": supports_vision,
        "supports_json_schema": supports_json_schema,
        "supports_tools": supports_tools,
        "supports_prompt_caching": supports_prompt_caching,
        "is_reasoning": is_reasoning,
        "is_open_weight": is_open_weight,
        "is_free": is_free,
        "sovereignty": "global",
        "out_modalities": out_mods,
        "created": created_score,
        "expiration_date": None,
        "license": "open-weight" if is_open_weight else ("opencode-free" if is_free else "proprietary"),
    }


def _apply_live_metadata(model: dict[str, Any], parsed: dict[str, Any]) -> bool:
    changed = False
    for key in (
        "input_usd_per_1m",
        "output_usd_per_1m",
        "context_window",
        "supports_vision",
        "supports_json_schema",
        "supports_tools",
        "supports_prompt_caching",
        "is_free",
        "sovereignty",
    ):
        new_val = parsed[key]
        if model.get(key) != new_val:
            model[key] = new_val
            changed = True

    if parsed.get("cache_read_usd_per_1m") is not None:
        if model.get("cache_read_usd_per_1m") != parsed["cache_read_usd_per_1m"]:
            model["cache_read_usd_per_1m"] = parsed["cache_read_usd_per_1m"]
            changed = True

    if "latency_tier" not in model:
        model["latency_tier"] = infer_latency_tier(
            model["id"], float(model["input_usd_per_1m"]), bool(model.get("is_reasoning", False))
        )
        changed = True

    existing_tags = set(model.get("tags") or [])
    new_tags = build_tags(
        model_id=model["id"],
        context_window=int(model["context_window"]),
        supports_vision=bool(model["supports_vision"]),
        supports_json_schema=bool(model["supports_json_schema"]),
        supports_tools=bool(model["supports_tools"]),
        supports_prompt_caching=bool(model["supports_prompt_caching"]),
        is_reasoning=bool(model.get("is_reasoning", False)),
        is_open_weight=bool(parsed.get("is_open_weight"))
        or "open" in str(model.get("license", "")).lower()
        or str(model.get("license", "")).lower() in ("apache-2.0", "mit"),
        is_free=bool(model["is_free"]),
        input_usd_per_1m=float(model["input_usd_per_1m"]),
        output_usd_per_1m=float(model["output_usd_per_1m"]),
        cold_start="cold-start-estimate" in existing_tags,
    )
    if model.get("tags") != new_tags:
        model["tags"] = new_tags
        changed = True
    return changed


def _is_discoverable(parsed: dict[str, Any], exclude_free: bool) -> bool:
    mid = parsed.get("upstream_model") or parsed["id"]
    low = mid.lower()
    if mid.startswith("~") or mid.startswith("openrouter/"):
        return False
    if any(low.endswith(s) for s in SKIP_VARIANT_SUFFIXES):
        return False
    if any(tok in low for tok in SKIP_NAME_TOKENS):
        return False
    if "text" not in (parsed.get("out_modalities") or ["text"]):
        return False
    if parsed.get("expiration_date"):
        return False
    if parsed["context_window"] < 32_768:
        return False
    if exclude_free and parsed["is_free"]:
        return False
    return True


def _candidate_to_profile(parsed: dict[str, Any]) -> dict[str, Any]:
    up = parsed.get("upstream_model") or parsed["id"]
    pq, caps = estimate_cold_start_capabilities(
        model_id=parsed["id"],
        input_usd_per_1m=parsed["input_usd_per_1m"],
        output_usd_per_1m=parsed["output_usd_per_1m"],
        context_window=parsed["context_window"],
        is_reasoning=parsed["is_reasoning"],
        is_free=parsed["is_free"],
        is_open_weight=parsed["is_open_weight"],
        supports_tools=parsed["supports_tools"],
    )
    tags = build_tags(
        model_id=parsed["id"],
        context_window=parsed["context_window"],
        supports_vision=parsed["supports_vision"],
        supports_json_schema=parsed["supports_json_schema"],
        supports_tools=parsed["supports_tools"],
        supports_prompt_caching=parsed["supports_prompt_caching"],
        is_reasoning=parsed["is_reasoning"],
        is_open_weight=parsed["is_open_weight"],
        is_free=parsed["is_free"],
        input_usd_per_1m=parsed["input_usd_per_1m"],
        output_usd_per_1m=parsed["output_usd_per_1m"],
        cold_start=True,
    )
    prof: dict[str, Any] = {
        "id": parsed["id"],
        "upstream_model": up,
        "upstream_url": parsed["upstream_url"],
        "provider": parsed["provider"],
        "thinking_style": "reasoning_effort" if parsed["is_reasoning"] else "none",
        "context_window": parsed["context_window"],
        "supports_tools": parsed["supports_tools"],
        "supports_vision": parsed["supports_vision"],
        "supports_json_schema": parsed["supports_json_schema"],
        "supports_prompt_caching": parsed["supports_prompt_caching"],
        "input_usd_per_1m": parsed["input_usd_per_1m"],
        "output_usd_per_1m": parsed["output_usd_per_1m"],
        "license": parsed["license"],
        "sovereignty": parsed["sovereignty"],
        "is_free": parsed["is_free"],
        "latency_tier": infer_latency_tier(
            parsed["id"], parsed["input_usd_per_1m"], parsed["is_reasoning"]
        ),
        "tags": tags,
        "probe_quality": pq,
        "capability_scores": caps,
        "is_reasoning": parsed["is_reasoning"],
        "api_key_env": parsed["api_key_env"],
        "enabled": True,
    }
    if parsed.get("cache_read_usd_per_1m") is not None:
        prof["cache_read_usd_per_1m"] = parsed["cache_read_usd_per_1m"]
    if parsed["is_reasoning"]:
        prof["min_reasoning_max_tokens"] = 1024
    return prof


def discover_models(
    *,
    or_parsed: dict[str, dict[str, Any]],
    oc_parsed: dict[str, dict[str, Any]],
    existing_ids: set[str],
    source: str,
    max_discovered: int,
    exclude_free: bool,
) -> list[dict[str, Any]]:
    """Select balanced top latest frontier & open-weight models across providers."""
    if max_discovered <= 0:
        return []

    buckets: list[list[dict[str, Any]]] = []
    if source in ("all", "openrouter") and or_parsed:
        for prov in DISCOVERY_PROVIDERS:
            cands = [
                p
                for mid, p in or_parsed.items()
                if mid.startswith(f"{prov}/")
                and mid not in existing_ids
                and _is_discoverable(p, exclude_free)
            ]
            # Prefer tool-capable, recent, high-context models (with free models only if allowed).
            cands.sort(
                key=lambda x: (
                    1 if x["supports_tools"] else 0,
                    x["created"],
                    x["context_window"],
                ),
                reverse=True,
            )
            if cands:
                buckets.append(cands)

    if source in ("all", "opencode") and oc_parsed:
        oc_cands = [
            p
            for p in oc_parsed.values()
            if p["id"] not in existing_ids and _is_discoverable(p, exclude_free)
        ]
        oc_cands.sort(
            key=lambda x: (
                1 if x["supports_tools"] else 0,
                1 if x["is_free"] and not exclude_free else 0,
                x["created"],
                x["context_window"],
            ),
            reverse=True,
        )
        if oc_cands:
            buckets.append(oc_cands)

    # Round-robin across provider buckets so discovery never gets dominated by one vendor.
    selected: list[dict[str, Any]] = []
    seen = set(existing_ids)
    depth = 0
    while len(selected) < max_discovered:
        added_round = False
        for bucket in buckets:
            if depth < len(bucket):
                cand = bucket[depth]
                if cand["id"] not in seen:
                    seen.add(cand["id"])
                    selected.append(_candidate_to_profile(cand))
                    added_round = True
                    if len(selected) >= max_discovered:
                        break
        if not added_round:
            break
        depth += 1
    return selected


def check_deprecated_models(
    models: list[dict[str, Any]],
    or_parsed: dict[str, dict[str, Any]],
    oc_parsed: dict[str, dict[str, Any]],
) -> list[str]:
    warnings: list[str] = []
    for m in models:
        prov = m.get("provider", "")
        up = m.get("upstream_model") or m["id"]
        if prov == "open_router" and or_parsed:
            hit = or_parsed.get(up)
            if hit is None:
                warnings.append(f"MISSING  [open_router] {m['id']} (upstream={up})")
            elif hit.get("expiration_date"):
                warnings.append(
                    f"EXPIRING [open_router] {m['id']} (expiration_date={hit['expiration_date']})"
                )
        elif prov == "open_code" and oc_parsed:
            if up not in oc_parsed:
                warnings.append(f"MISSING  [open_code]   {m['id']} (upstream={up})")
    return warnings


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Refresh live model prices, v10 capabilities, metadata, discovery, and local Ollama "
            "models in a SynapseGate config or profile."
        )
    )
    ap.add_argument(
        "--config",
        type=Path,
        default=Path.home() / ".config/synapsegate/config.json",
        help="Path to SynapseGate JSON config (default: ~/.config/synapsegate/config.json)",
    )
    ap.add_argument(
        "--profile",
        type=Path,
        default=None,
        help="Alias for --config; overrides --config when provided.",
    )
    ap.add_argument(
        "--source",
        choices=("all", "openrouter", "opencode"),
        default="all",
        help="Remote catalog source(s) to query (default: all).",
    )
    ap.add_argument(
        "--discover",
        action="store_true",
        help="Auto-discover top latest frontier & open-weight models across providers.",
    )
    ap.add_argument(
        "--max-discovered",
        type=int,
        default=30,
        help="Maximum number of models to add with --discover (default: 30).",
    )
    ap.add_argument(
        "--exclude-free",
        action="store_true",
        help="Exclude free-tier (:free or $0/$0) models during --discover.",
    )
    ap.add_argument(
        "--check-deprecated",
        action="store_true",
        help="Flag configured models missing from or expiring in live catalogs.",
    )
    ap.add_argument(
        "--include-ollama",
        action="store_true",
        help=f"Discover local models from {OLLAMA_TAGS_URL}.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned updates/discoveries without writing the config file.",
    )
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg_path: Path = args.profile if args.profile is not None else args.config
    if not cfg_path.is_file():
        print(f"ERROR: config file not found: {cfg_path}", file=sys.stderr)
        sys.exit(2)

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    models: list[dict[str, Any]] = cfg.setdefault("models", [])

    or_parsed: dict[str, dict[str, Any]] = {}
    if args.source in ("all", "openrouter"):
        or_data = fetch_json(OPENROUTER_CATALOG_URL)
        for item in (or_data or {}).get("data", []):
            p = parse_openrouter_entry(item)
            if p is not None:
                or_parsed[p["id"]] = p

    oc_parsed: dict[str, dict[str, Any]] = {}
    if args.source in ("all", "opencode"):
        oc_data = fetch_json(OPENCODE_CATALOG_URL)
        for item in (oc_data or {}).get("data", []):
            p = parse_opencode_entry(item)
            if p is not None:
                oc_parsed[p["upstream_model"]] = p

    updated = 0
    for m in models:
        prov = m.get("provider", "")
        up = m.get("upstream_model") or m["id"]
        if prov == "open_router" and up in or_parsed:
            if _apply_live_metadata(m, or_parsed[up]):
                updated += 1
        elif prov == "open_code" and up in oc_parsed:
            if _apply_live_metadata(m, oc_parsed[up]):
                updated += 1

    discovered: list[dict[str, Any]] = []
    if args.discover:
        existing_ids = {m["id"] for m in models}
        discovered = discover_models(
            or_parsed=or_parsed,
            oc_parsed=oc_parsed,
            existing_ids=existing_ids,
            source=args.source,
            max_discovered=args.max_discovered,
            exclude_free=args.exclude_free,
        )
        models.extend(discovered)

    added_ollama = 0
    if args.include_ollama:
        ol = fetch_json(OLLAMA_TAGS_URL, timeout=3)
        existing_ids = {m["id"] for m in models}
        for item in (ol or {}).get("models", []):
            name = item.get("name")
            if not name:
                continue
            mid = f"ollama/{name}"
            if mid not in existing_ids:
                is_reas = "r1" in name.lower() or "thinking" in name.lower()
                is_vis = any(k in name.lower() for k in ("vl", "vision", "llava", "gemma3"))
                pq, caps = estimate_cold_start_capabilities(
                    model_id=mid,
                    input_usd_per_1m=0.0,
                    output_usd_per_1m=0.0,
                    context_window=32_768,
                    is_reasoning=is_reas,
                    is_free=True,
                    is_open_weight=True,
                    supports_tools=True,
                )
                tags = build_tags(
                    model_id=mid,
                    context_window=32_768,
                    supports_vision=is_vis,
                    supports_json_schema=True,
                    supports_tools=True,
                    supports_prompt_caching=False,
                    is_reasoning=is_reas,
                    is_open_weight=True,
                    is_free=True,
                    input_usd_per_1m=0.0,
                    output_usd_per_1m=0.0,
                    cold_start=True,
                )
                models.append(
                    {
                        "id": mid,
                        "upstream_model": name,
                        "upstream_url": OLLAMA_BASE_URL,
                        "provider": "ollama",
                        "thinking_style": "none",
                        "context_window": 32_768,
                        "supports_tools": True,
                        "supports_vision": is_vis,
                        "supports_json_schema": True,
                        "supports_prompt_caching": False,
                        "input_usd_per_1m": 0.0,
                        "output_usd_per_1m": 0.0,
                        "license": "local-openweight",
                        "sovereignty": "local",
                        "is_free": True,
                        "latency_tier": "fast",
                        "tags": tags,
                        "probe_quality": pq,
                        "capability_scores": caps,
                        "is_reasoning": is_reas,
                        "enabled": True,
                    }
                )
                existing_ids.add(mid)
                added_ollama += 1

    print(
        f"Catalogs: OpenRouter={len(or_parsed)} models | OpenCode={len(oc_parsed)} models "
        f"(source={args.source})"
    )
    print(
        f"Updated existing: {updated} | Discovered: {len(discovered)} | "
        f"Local Ollama added: {added_ollama}"
    )

    if discovered:
        print("Discovered models (probe_quality/capability_scores are heuristic cold-start estimates):")
        for m in discovered:
            cr = m.get("cache_read_usd_per_1m")
            cr_str = f" cache=${cr}/1M" if cr is not None else ""
            print(
                f"  + {m['id']:42s} [{m['provider']}/{m['sovereignty']}] "
                f"ctx={m['context_window']:>7d} ${m['input_usd_per_1m']}/{m['output_usd_per_1m']}{cr_str} "
                f"tags={m['tags']}"
            )

    if args.check_deprecated:
        warnings = check_deprecated_models(models, or_parsed, oc_parsed)
        if warnings:
            print(f"Deprecation / availability warnings ({len(warnings)}):")
            for w in warnings:
                print(f"  ! {w}")
        else:
            print("Deprecation check: 0 missing or expiring models in queried catalogs.")

    if not args.dry_run:
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {cfg_path}")
    else:
        print("Dry-run: no files modified.")


if __name__ == "__main__":
    main()
