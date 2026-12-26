#!/usr/bin/env python3
"""Zero-dependency demo showing SovRouter routing across Dec 2026 open-weight models.

Supports:
  --mode offline  Loads models/model_profiles_openweight_2026.json locally (no server needed)
  --mode proxy    Calls a running sovrouter-cli HTTP proxy (/v1/route, /admin/models/profile)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SKILL_KEYS = ("coding", "science_math", "reasoning", "long_context", "cli_itops", "general_qa")
TIER_RANK = {"tier0_cpu_nano": 0, "tier1_fast": 1, "tier2_mid": 2, "tier3_frontier": 3}

DEMO_PROMPTS = [
    ("Code Patch", "Fix this Python traceback in FastAPI: asyncpg connection pool exhausted. Return valid JSON patch.", 1_200, True),
    ("K8s SEV-1", "SEV-1 critical outage: ingress 502 spike across prod cluster, kubectl pods CrashLoopBackOff.", 6_000, True),
    ("500K Log Dump", "Analyze this 500K-token Kubernetes incident dump and explain why pods OOMKilled after rollout.", 480_000, False),
    ("Math / Science", "Prove convergence of this integral and derive the Bayes posterior variance for the likelihood.", 1_800, False),
    ("Simple IT Ticket", "Summarize in one sentence what a Kubernetes ConfigMap is for a new junior operator.", 300, False),
    ("Secret Leak", "Debug curl with Authorization: Bearer sk-demo1234567890abcdef123456 returning HTTP 401.", 400, False),
]


def infer_skills(text: str, est_tokens: int) -> Dict[str, float]:
    t = text.lower()
    raw = {
        "coding": min(1.0, len(re.findall(r"```|traceback|python|fastapi|asyncpg|json|yaml|sql|bug|patch|def ", t)) / 2.5),
        "science_math": min(1.0, len(re.findall(r"proof|prove|theorem|integral|quantum|bayes|equation|physics|derivative", t)) / 2.0),
        "reasoning": min(1.0, len(re.findall(r"explain why|compare|trade-off|diagnose|root cause|analyze|exhausted", t)) / 2.0),
        "long_context": max(0.0, min(1.0, (est_tokens - 512) / 15_872.0)),
        "cli_itops": min(1.0, len(re.findall(r"kubectl|systemd|nginx|promql|sev-1|oomkill|outage|incident|terraform|helm|configmap|bash", t)) / 2.0),
    }
    raw["general_qa"] = max(0.15, 1.0 - min(0.85, 0.35 * sum(raw[k] for k in ("coding", "science_math", "reasoning", "cli_itops"))))
    total = sum(raw.values()) or 1.0
    return {k: raw[k] / total for k in SKILL_KEYS}


def route_offline(
    models: List[dict],
    prompt: str,
    est_tokens: int,
    strict: bool,
    license_policy: str,
    lam_cost: float,
    lam_joules: float = 0.0005,
) -> Tuple[Optional[dict], float, bool, bool]:
    low = prompt.lower()
    sev1 = bool(re.search(r"sev-1|sev1|critical outage|production down", low))
    secret = bool(re.search(r"sk-[a-z0-9]{10,}|aws_secret|begin rsa private key", low))
    floor = 2 if sev1 else (1 if strict else 0)
    skills = infer_skills(prompt, est_tokens)
    p_hard = min(0.96, max(0.12, 0.25 + (0.65 if sev1 else 0.0) + 0.45 * skills["science_math"] + 0.35 * skills["reasoning"] + 0.25 * skills["long_context"]))
    max_cost = max((float(m.get("cost_blended_per_m") or 0.01) for m in models), default=1.0)
    max_joules = max((float(m.get("joules_per_query") or 1.0) for m in models), default=1.0)
    beta = (p_hard - 0.5) * 2.2

    best = None
    for m in models:
        lt = str(m.get("license_tier") or ("permissive_eu" if m.get("eu_license_ok") else "review_required"))
        if lt == "eu_blocked":
            continue
        if license_policy == "permissive" and lt != "permissive_eu":
            continue
        if int(m.get("max_ctx_tokens") or 0) < est_tokens:
            continue
        if strict and str(m.get("quant") or "fp8") not in {"q5_km", "q8", "fp8", "fp16", "bf16"}:
            continue
        if TIER_RANK.get(str(m.get("tier") or "tier1_fast"), 1) < floor:
            continue
        ms = m.get("skills") or {}
        dot = sum(skills[k] * float(ms.get(k, 0.5)) for k in SKILL_KEYS)
        logit = 3.5 * (dot - 0.5) - beta * (1.0 - dot)
        p_pass = 1.0 / (1.0 + math.exp(-logit))
        cost_norm = float(m.get("cost_blended_per_m") or 0.0) / max_cost
        joules_norm = float(m.get("joules_per_query") or 50.0) / max_joules
        # Matches Rust sovrouter-decision::joint_utility (p_pass, lambda_cost*cost_norm, lambda_joules*1000*joules_norm)
        util = math.log(max(p_pass, 1e-4)) - lam_cost * cost_norm - 0.5 * (lam_joules * 1000.0 * joules_norm)
        if best is None or util > best[0]:
            best = (util, m, p_pass)

    if best is None:
        return None, 0.0, sev1, secret
    return best[1], best[2], sev1, secret


def run_offline(registry_path: Path, license_policy: str, lam_cost: float) -> None:
    reg = json.loads(registry_path.read_text(encoding="utf-8"))
    models = reg["models"]
    print(f"Loaded {len(models)} models from {registry_path} (policy={license_policy}, lambda_cost={lam_cost})")
    print(f"{'Scenario':18s} {'Decision':12s} {'Selected Model':40s} {'License':18s} {'$/M':>7s} {'Ctx':>6s} {'P(pass)':>8s}")
    print("-" * 116)
    for name, prompt, tok, strict in DEMO_PROMPTS:
        m, p_pass, sev1, secret = route_offline(models, prompt, tok, strict, license_policy, lam_cost)
        status = "403 BLOCK" if secret else ("SEV-1 PIN" if sev1 else "ALLOW")
        if m is None:
            print(f"{name:18s} {status:12s} {'<none_feasible>':40s}")
            continue
        ctx_k = f"{int(m['max_ctx_tokens']) // 1024}K"
        print(f"{name:18s} {status:12s} {m['model_id']:40s} {m.get('license_tier',''):18s} {m['cost_blended_per_m']:7.4f} {ctx_k:>6s} {p_pass*100:7.1f}%")

    # Demonstrate zero-retraining hot onboarding of a hypothetical new open-weight model.
    print("\n--- Zero-Retrain Hot Onboarding Demo ---")
    custom = {
        "model_id": "custom/eu-itops-coder-24b-vllm",
        "family": "custom",
        "license_spdx": "Apache-2.0",
        "license_tier": "permissive_eu",
        "tier": "tier1_fast",
        "quant": "fp8",
        "max_ctx_tokens": 524288,
        "cost_blended_per_m": 0.04,
        "joules_per_query": 28.0,
        "eu_license_ok": True,
        "supports_thinking": True,
        "skills": {"coding": 0.96, "science_math": 0.78, "reasoning": 0.88, "long_context": 0.94, "cli_itops": 0.95, "general_qa": 0.85},
    }
    models.append(custom)
    m_after, p_after, _, _ = route_offline(models, DEMO_PROMPTS[0][1], DEMO_PROMPTS[0][2], True, license_policy, lam_cost)
    print(f"After adding {custom['model_id']}: Code Patch now routes to -> {m_after['model_id']} (P(pass)={p_after*100:.1f}%, 0 restarts, 0 retraining)")


def run_proxy(base_url: str) -> None:
    token = os.environ.get("SOVROUTER_ADMIN_TOKEN", "").strip()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    for name, prompt, _tok, _strict in DEMO_PROMPTS:
        req = urllib.request.Request(
            base_url.rstrip("/") + "/v1/route",
            data=json.dumps({"prompt": prompt}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                d = json.loads(r.read().decode("utf-8"))
                print(f"{name:18s} 200  tier={d.get('tier'):15s} model={d.get('model_id')} think={d.get('enable_thinking')}")
        except urllib.error.HTTPError as e:
            print(f"{name:18s} {e.code}  blocked/error={e.read().decode('utf-8','replace')[:120]}")


def main() -> None:
    ap = argparse.ArgumentParser(description="SovRouter modern open-weight routing demo")
    ap.add_argument("--mode", choices=("offline", "proxy"), default="offline")
    ap.add_argument("--registry", type=str, default="models/model_profiles_openweight_2026.json")
    ap.add_argument("--license-policy", choices=("permissive", "self_hostable"), default="permissive")
    ap.add_argument("--lambda-cost", type=float, default=0.35)
    ap.add_argument("--url", type=str, default="http://127.0.0.1:8088")
    args = ap.parse_args()
    if args.mode == "offline":
        run_offline(Path(args.registry), args.license_policy, args.lambda_cost)
    else:
        run_proxy(args.url)


if __name__ == "__main__":
    main()
