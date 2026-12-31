#!/usr/bin/env python3
"""Sync live per-token prices, context windows, and local Ollama models into a SynapseGate config.

Works with zero API keys required (uses public OpenRouter & OpenCode model catalogs and optional
local Ollama `/api/tags`). Never touches secrets or removes custom models.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def fetch_json_curl(url: str, timeout: int = 12) -> dict | None:
    try:
        out = subprocess.check_output(
            ["curl", "-sfS", "--max-time", str(timeout), url],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return json.loads(out)
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Refresh live model prices & local Ollama models in SynapseGate config.")
    ap.add_argument("--config", type=Path, default=Path.home() / ".config/synapsegate/config.json")
    ap.add_argument("--include-ollama", action="store_true", help="Discover local models from http://127.0.0.1:11434/api/tags")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text())
    updated = 0

    or_data = fetch_json_curl("https://openrouter.ai/api/v1/models")
    or_map = {m["id"]: m for m in (or_data or {}).get("data", []) if "id" in m}

    oc_data = fetch_json_curl("https://opencode.ai/zen/v1/models")
    oc_map = {m["id"]: m for m in (oc_data or {}).get("data", []) if "id" in m}

    for m in cfg.get("models", []):
        prov = m.get("provider", "")
        up = m.get("upstream_model") or m["id"]
        if prov == "open_router" and up in or_map:
            info = or_map[up]
            pr = info.get("pricing") or {}
            pi = round(float(pr.get("prompt", m["input_usd_per_1m"] / 1e6) or 0) * 1e6, 5)
            po = round(float(pr.get("completion", m["output_usd_per_1m"] / 1e6) or 0) * 1e6, 5)
            ctx = info.get("context_length") or m.get("context_window", 131072)
            if (pi, po, ctx) != (m["input_usd_per_1m"], m["output_usd_per_1m"], m["context_window"]):
                m["input_usd_per_1m"] = pi
                m["output_usd_per_1m"] = po
                m["context_window"] = int(ctx)
                updated += 1
        elif prov == "open_code" and up in oc_map:
            info = oc_map[up]
            cost = (info.get("cost") or {}).get("text") or {}
            pi = cost.get("input", {}).get("price")
            po = cost.get("output", {}).get("price")
            ctx = (info.get("limit") or {}).get("context") or m.get("context_window", 131072)
            if pi is not None and po is not None:
                pi, po = float(pi), float(po)
                if (pi, po, int(ctx)) != (m["input_usd_per_1m"], m["output_usd_per_1m"], m["context_window"]):
                    m["input_usd_per_1m"] = pi
                    m["output_usd_per_1m"] = po
                    m["context_window"] = int(ctx)
                    updated += 1

    added_ollama = 0
    if args.include_ollama:
        ol = fetch_json_curl("http://127.0.0.1:11434/api/tags", timeout=3)
        existing_ids = {m["id"] for m in cfg.get("models", [])}
        for item in (ol or {}).get("models", []):
            name = item.get("name")
            if not name:
                continue
            mid = f"ollama/{name}"
            if mid not in existing_ids:
                cfg["models"].append(
                    {
                        "id": mid,
                        "upstream_model": name,
                        "upstream_url": "http://127.0.0.1:11434/v1",
                        "provider": "ollama",
                        "thinking_style": "none",
                        "context_window": 32768,
                        "supports_tools": True,
                        "input_usd_per_1m": 0.0,
                        "output_usd_per_1m": 0.0,
                        "license": "local-openweight",
                        "probe_quality": 0.75,
                        "is_reasoning": "r1" in name.lower() or "thinking" in name.lower(),
                        "enabled": True,
                    }
                )
                added_ollama += 1

    print(f"OpenRouter catalog: {len(or_map)} models | OpenCode catalog: {len(oc_map)} models")
    print(f"Price/context updates: {updated} | Local Ollama models added: {added_ollama}")
    if not args.dry_run:
        args.config.write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"Saved {args.config}")


if __name__ == "__main__":
    main()
