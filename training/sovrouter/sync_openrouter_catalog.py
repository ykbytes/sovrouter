"""Sync public model pricing, context limits & tool support from OpenRouter into sovrouter.model_profiles.v4.

Zero user prompts ever leave your cluster! Preserves existing measured benchmark/probe skills and
online EMA statistics; marks newly discovered models as `openrouter_catalog_sync_unprobed` until
scored by a 400-query `BULLPEN`-style probe run.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import Dict, List

DEFAULT_URL = "https://openrouter.ai/api/v1/models"


def _blended_per_m(pricing: dict) -> float:
    try:
        p = float(pricing.get("prompt") or 0.0) * 1e6
        c = float(pricing.get("completion") or 0.0) * 1e6
        if p < 0 or c < 0:
            return 0.0
        return round(0.75 * p + 0.25 * c, 6)
    except Exception:
        return 0.0


def _tier_for_cost(cost_per_m: float) -> str:
    if cost_per_m <= 0.15:
        return "tier0_cpu_nano"
    if cost_per_m <= 0.60:
        return "tier1_fast"
    if cost_per_m <= 2.50:
        return "tier2_mid"
    return "tier3_frontier"


def _eu_license_hint(model_id: str) -> bool:
    """Conservative default flag — operators MUST verify exact license before enabling in EU prod."""
    low = model_id.lower()
    if any(x in low for x in ("llama-4", "codestral", "openai/", "anthropic/", "google/gemini", "x-ai/")):
        return False
    return any(x in low for x in ("qwen/", "mistralai/", "deepseek/", "nvidia/", "ibm-", "allenai/", "microsoft/phi"))


def sync_openrouter_into_registry(
    registry_path: Path | None,
    out_path: Path,
    *,
    max_new: int = 200,
    only_eu_candidates: bool = False,
    dry_run_url: str = DEFAULT_URL,
) -> dict:
    req = urllib.request.Request(dry_run_url, headers={"User-Agent": "sovrouter-catalog-sync/4.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    data: List[dict] = payload.get("data") or []

    if registry_path and registry_path.is_file():
        reg = json.loads(registry_path.read_text(encoding="utf-8"))
    else:
        reg = {
            "schema": "sovrouter.model_profiles.v4",
            "version": "v4.0-openrouter-sync",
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
    for item in data:
        mid = str(item.get("id") or "").strip()
        if not mid:
            continue
        cost = _blended_per_m(item.get("pricing") or {})
        ctx = int(item.get("context_length") or 0)
        if ctx <= 0:
            continue
        params = set(item.get("supported_parameters") or [])
        supports_thinking = "reasoning" in params or "include_reasoning" in params or "thinking" in mid.lower() or "r1" in mid.lower()
        eu_ok = _eu_license_hint(mid)
        if only_eu_candidates and not eu_ok:
            continue
        if mid in by_id:
            # Refresh live price & ctx ONLY — preserve measured skills and online EMA stats!
            if cost > 0:
                by_id[mid]["cost_blended_per_m"] = cost
            by_id[mid]["max_ctx_tokens"] = ctx
            by_id[mid]["supports_thinking"] = bool(by_id[mid].get("supports_thinking") or supports_thinking)
            by_id[mid]["last_updated_epoch_s"] = now
            updated += 1
        elif added < max_new:
            default_skills = {
                "coding": 0.5,
                "science_math": 0.5,
                "reasoning": 0.5,
                "long_context": 0.7 if ctx >= 65536 else 0.4,
                "cli_itops": 0.5,
                "general_qa": 0.5,
            }
            by_id[mid] = {
                "model_id": mid,
                "tier": _tier_for_cost(cost),
                "quant": "fp8",
                "max_ctx_tokens": ctx,
                "cost_blended_per_m": cost,
                "joules_per_query": 50.0,
                "eu_license_ok": eu_ok,
                "supports_thinking": supports_thinking,
                "profile_source": "openrouter_catalog_sync_unprobed",
                "skills": default_skills,
                "bias": 0.0,
                "obs_count": 0,
                "emp_pass_ema": 0.5,
                "skill_ema": default_skills,
                "last_updated_epoch_s": now,
            }
            added += 1

    reg["models"] = list(by_id.values())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    return {"catalog_seen": len(data), "updated_existing": updated, "added_new": added, "total_models": len(reg["models"]), "out": str(out_path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-registry", type=str, default=None)
    ap.add_argument("--out", type=str, default="artifacts/models/model_profiles_openrouter_synced.json")
    ap.add_argument("--max-new", type=int, default=50)
    ap.add_argument("--eu-only", action="store_true")
    args = ap.parse_args()
    res = sync_openrouter_into_registry(
        Path(args.in_registry) if args.in_registry else None,
        Path(args.out),
        max_new=args.max_new,
        only_eu_candidates=args.eu_only,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
