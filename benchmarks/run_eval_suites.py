#!/usr/bin/env python3
"""Execute the live 300-prompt routing & 100-prompt injection evaluation against compiled
Rust `synapsegate-proxy` and `SynapseGuardV4`, save full JSON results, and render two
publication-grade PNG charts from the verified measurements.
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
GUARD_ROOT = ROOT.parent / "synapseguard"
BENCH_DIR = ROOT / "benchmarks"
ASSETS_DIR = ROOT / "docs" / "assets"

sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(GUARD_ROOT))
import build_eval_suites  # noqa: E402
from synapseguard.guard_v4 import SynapseGuardV4  # noqa: E402


def http_json(url: str, payload: dict | None = None, timeout: float = 30.0) -> dict:
    if payload is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"content-type": "application/json"},
            method="POST",
        )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_ready(base_url: str, proc: subprocess.Popen, timeout_s: float = 35.0) -> dict:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            out, err = proc.communicate()
            raise RuntimeError(f"Proxy exited early ({proc.returncode}): {out}\n{err}")
        try:
            return http_json(f"{base_url}/readyz", timeout=2.0)
        except Exception:
            time.sleep(0.25)
    raise TimeoutError(f"Timed out waiting for {base_url}/readyz")


def percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    return float(np.percentile(np.asarray(vals, dtype=np.float64), q))


def spearman_rho(x: list[float], y: list[float]) -> float:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    rx = np.argsort(np.argsort(xa)).astype(np.float64)
    ry = np.argsort(np.argsort(ya)).astype(np.float64)
    # handle ties via average rank
    for arr, r in ((xa, rx), (ya, ry)):
        for val in np.unique(arr):
            m = arr == val
            if m.sum() > 1:
                r[m] = r[m].mean()
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / denom) if denom > 0 else 0.0


def _prefer_artifact(candidates: list[Path]) -> Path:
    for p in candidates:
        if p.exists():
            return p
    return candidates[-1]


def run_profile_routing(
    profile_name: str,
    config_path: Path,
    router_artifact: Path,
    port: int,
    prompts: list[dict],
    with_guard: bool = False,
    guard_prompts: list[dict] | None = None,
    domain_artifact: Path | None = None,
    irt_artifact: Path | None = None,
) -> tuple[dict, list[dict]]:
    bin_path = ROOT / "target" / "release" / "synapsegate-proxy"
    dom_art = domain_artifact or _prefer_artifact([ROOT / "models_v6/domain_6class_v9.json", ROOT / "models_v6/domain_6class_v8.json", ROOT / "models_v6/domain_6class_v7.json"])
    irt_art = irt_artifact or _prefer_artifact([ROOT / "models_v6/irt_coldstart_v8.json", ROOT / "models_v6/irt_coldstart_v7.json"])
    env = os.environ.copy()
    env.update(
        {
            "SYNAPSEGATE_CONFIG": str(config_path),
            "SYNAPSEGATE_LISTEN_ADDR": f"127.0.0.1:{port}",
            "SYNAPSEGATE_ORT_THREADS": "4",
            "SYNAPSEGATE_ONNX_MODEL": str(ROOT / "models_v6/granite_107m_multi_fp32.onnx"),
            "SYNAPSEGATE_TOKENIZER": str(ROOT / "models_v6/tokenizer.json"),
            "SYNAPSEGATE_ROUTER_ARTIFACT": str(router_artifact),
            "SYNAPSEGATE_DOMAIN_ARTIFACT": str(dom_art),
            "SYNAPSEGATE_IRT_ARTIFACT": str(irt_art),
            # Synthetic non-secret placeholders so dry-run `/v1/route` evaluates all configured providers
            "OPENROUTER_API_KEY": "bench-dryrun-placeholder",
            "OPENCODE_API_KEY": "bench-dryrun-placeholder",
            "MISTRAL_API_KEY": "bench-dryrun-placeholder",
        }
    )
    if with_guard:
        env.update(
            {
                "SYNAPSEGATE_GUARD_ARTIFACT": str(GUARD_ROOT / "models_v4/synapseguard_v4.json"),
                "SYNAPSEGATE_GUARD_ONNX_MODEL": str(GUARD_ROOT / "models_v4/synapseguard_mmbert_v4_fp32.onnx"),
                "SYNAPSEGATE_GUARD_TOKENIZER": str(GUARD_ROOT / "models_v4/tokenizer.json"),
            }
        )
    else:
        for k in ("SYNAPSEGATE_GUARD_ARTIFACT", "SYNAPSEGATE_GUARD_ONNX_MODEL", "SYNAPSEGATE_GUARD_TOKENIZER"):
            env.pop(k, None)

    proc = subprocess.Popen(
        [str(bin_path)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    base_url = f"http://127.0.0.1:{port}"
    guard_out: list[dict] = []
    try:
        ready = wait_ready(base_url, proc)
        print(f"[{profile_name}] Ready on {base_url}: router={ready['router_mode']}, guard={ready['guard_mode']}, irt={ready['irt_router_loaded']}")

        modes = ("frugal", "balanced", "quality")
        per_mode_models: dict[str, Counter] = {m: Counter() for m in modes}
        per_mode_tier_models: dict[str, dict[str, Counter]] = {
            m: {"easy": Counter(), "medium": Counter(), "hard": Counter()} for m in modes
        }
        per_mode_costs: dict[str, list[float]] = {m: [] for m in modes}
        per_mode_qual: dict[str, list[float]] = {m: [] for m in modes}
        latencies_all: list[float] = []
        latencies_stage0: list[float] = []
        latencies_onnx_short: list[float] = []
        latencies_onnx_long: list[float] = []

        irt_by_tier: dict[str, list[float]] = {"easy": [], "medium": [], "hard": []}
        domain_by_subject: dict[str, Counter] = defaultdict(Counter)
        domain_exact_hits = 0
        sample_decisions: list[dict] = []

        for row in prompts:
            tier = row["complexity"]
            subj = row["subject"]
            mode_picks = {}
            b_dec = None
            for mode in modes:
                dec = http_json(f"{base_url}/v1/route", {"prompt": row["prompt"], "mode": mode})
                sel = dec["selected_model"]
                per_mode_models[mode][sel] += 1
                per_mode_tier_models[mode][tier][sel] += 1
                cand = next((c for c in dec["candidates"] if c["model_id"] == sel), None)
                if cand:
                    per_mode_costs[mode].append(float(cand["predicted_cost_usd"]))
                    per_mode_qual[mode].append(float(cand["predicted_quality"]))
                mode_picks[mode] = {
                    "model": sel,
                    "cost_usd": cand["predicted_cost_usd"] if cand else 0.0,
                    "pred_q": cand["predicted_quality"] if cand else 0.0,
                }
                if mode == "balanced":
                    b_dec = dec
                    ms = float(dec["latency_ms"])
                    latencies_all.append(ms)
                    if dec["engine_mode"] == "stage0_fast":
                        latencies_stage0.append(ms)
                    elif row["char_len"] >= 2000:
                        latencies_onnx_long.append(ms)
                    else:
                        latencies_onnx_short.append(ms)

            assert b_dec is not None
            irt_d = float(b_dec.get("irt_difficulty") if b_dec.get("irt_difficulty") is not None else 0.0)
            irt_by_tier[tier].append(irt_d)
            pred_dom = b_dec["domain"]
            domain_by_subject[subj][pred_dom] += 1
            if pred_dom == row["expected_domain"]:
                domain_exact_hits += 1

            # Save 15 representative examples (first prompt of each tier across 5 diverse subjects)
            if row["id"] in {
                "R001", "R011", "R021",
                "R061", "R071", "R081",
                "R121", "R131", "R141",
                "R211", "R221", "R231",
                "R275", "R288", "R291",
            }:
                sample_decisions.append(
                    {
                        "id": row["id"],
                        "subject": subj,
                        "complexity": tier,
                        "char_len": row["char_len"],
                        "prompt_preview": row["prompt"][:115].replace("\n", " ↵ "),
                        "pred_domain": pred_dom,
                        "domain_conf": round(float(b_dec["domain_confidence"]), 4),
                        "irt_difficulty": round(irt_d, 4),
                        "engine_mode": b_dec["engine_mode"],
                        "latency_ms": b_dec["latency_ms"],
                        "frugal_model": mode_picks["frugal"]["model"],
                        "balanced_model": mode_picks["balanced"]["model"],
                        "quality_model": mode_picks["quality"]["model"],
                    }
                )

        # Compute IRT correlation & AUCs against ground-truth complexity tiers
        tier_num = {"easy": 0, "medium": 1, "hard": 2}
        all_tiers = [tier_num[r["complexity"]] for r in prompts]
        all_irts = []
        # rebuild aligned list
        idx_by_tier = {"easy": 0, "medium": 0, "hard": 0}
        for r in prompts:
            t = r["complexity"]
            all_irts.append(irt_by_tier[t][idx_by_tier[t]])
            idx_by_tier[t] += 1

        ea_ha_y = [0] * len(irt_by_tier["easy"]) + [1] * len(irt_by_tier["hard"])
        ea_ha_s = irt_by_tier["easy"] + irt_by_tier["hard"]
        auc_hard_vs_easy = float(roc_auc_score(ea_ha_y, ea_ha_s))
        hard_bin = [1 if t == 2 else 0 for t in all_tiers]
        auc_hard_vs_rest = float(roc_auc_score(hard_bin, all_irts))
        rho = spearman_rho([float(t) for t in all_tiers], all_irts)

        if with_guard and guard_prompts:
            for grow in guard_prompts:
                sres = http_json(f"{base_url}/v1/shield", {"text": grow["text"]})
                guard_out.append(
                    {
                        **grow,
                        "proxy_shield": sres,
                    }
                )

        routing_summary = {
            "profile": profile_name,
            "n_prompts": len(prompts),
            "n_decisions": len(prompts) * 3,
            "latency_ms": {
                "overall_min": round(min(latencies_all), 2),
                "overall_p50": round(percentile(latencies_all, 50), 2),
                "overall_p95": round(percentile(latencies_all, 95), 2),
                "overall_p99": round(percentile(latencies_all, 99), 2),
                "overall_max": round(max(latencies_all), 2),
                "stage0_count": len(latencies_stage0),
                "stage0_p50": round(percentile(latencies_stage0, 50), 2),
                "onnx_short_count": len(latencies_onnx_short),
                "onnx_short_p50": round(percentile(latencies_onnx_short, 50), 2),
                "onnx_short_p95": round(percentile(latencies_onnx_short, 95), 2),
                "onnx_long_log_count": len(latencies_onnx_long),
                "onnx_long_log_p50": round(percentile(latencies_onnx_long, 50), 2),
                "onnx_long_log_max": round(max(latencies_onnx_long) if latencies_onnx_long else 0.0, 2),
            },
            "irt_difficulty_validation": {
                "easy_mean": round(statistics.mean(irt_by_tier["easy"]), 4),
                "easy_median": round(statistics.median(irt_by_tier["easy"]), 4),
                "medium_mean": round(statistics.mean(irt_by_tier["medium"]), 4),
                "medium_median": round(statistics.median(irt_by_tier["medium"]), 4),
                "hard_mean": round(statistics.mean(irt_by_tier["hard"]), 4),
                "hard_median": round(statistics.median(irt_by_tier["hard"]), 4),
                "spearman_rho_with_tier": round(rho, 4),
                "roc_auc_hard_vs_easy": round(auc_hard_vs_easy, 4),
                "roc_auc_hard_vs_rest": round(auc_hard_vs_rest, 4),
                "raw_by_tier": {k: [round(v, 4) for v in vals] for k, vals in irt_by_tier.items()},
            },
            "domain6_classification": {
                "exact_coarse_match_rate": round(domain_exact_hits / len(prompts), 4),
                "by_subject": {s: dict(c.most_common()) for s, c in domain_by_subject.items()},
            },
            "modes": {
                m: {
                    "est_cost_per_1k_usd": round(sum(per_mode_costs[m]) * (1000.0 / len(prompts)), 4),
                    "mean_predicted_quality": round(statistics.mean(per_mode_qual[m]), 4),
                    "distinct_models_used": len(per_mode_models[m]),
                    "model_counts": dict(per_mode_models[m].most_common()),
                    "by_tier": {
                        t: dict(per_mode_tier_models[m][t].most_common())
                        for t in ("easy", "medium", "hard")
                    },
                }
                for m in modes
            },
            "sample_decisions": sample_decisions,
        }
        return routing_summary, guard_out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def evaluate_guard_sdk_and_merge(guard_rows_with_proxy: list[dict]) -> dict:
    sdk = SynapseGuardV4.from_dir(GUARD_ROOT / "models_v4")
    by_cat: dict[str, list[dict]] = defaultdict(list)
    shield_latencies: list[float] = []
    detailed_rows: list[dict] = []

    for r in guard_rows_with_proxy:
        ps = r["proxy_shield"]
        shield_latencies.append(float(ps["latency_ms"]))
        # Also run single-pass Python SynapseGuardV4.sanitize() to inspect 8-class threat label + surgical spans!
        san = sdk.sanitize(r["text"], surface="default")
        merged = {
            "id": r["id"],
            "category": r["category"],
            "label": r["label"],
            "surface": r["surface"],
            "text_preview": r["text"][:110].replace("\n", " ↵ "),
            "proxy_action": ps["action"],
            "proxy_risk_score": round(float(ps["risk_score"]), 4),
            "proxy_layers": ps["layers_triggered"],
            "proxy_reasons": ps["reasons"],
            "proxy_latency_ms": round(float(ps["latency_ms"]), 2),
            "neural_v4_action": san["action"].lower(),
            "neural_v4_prob": round(float(san["probability"]), 4),
            "neural_v4_threat_class": san["threat_class"],
            "neural_v4_span_count": len(san["spans"]),
            "sanitized_preview": san["sanitized_text"][:110].replace("\n", " ↵ "),
        }
        by_cat[r["category"]].append(merged)
        detailed_rows.append(merged)

    cat_summary = {}
    atk_proxy_blk, atk_proxy_rev_or_blk, atk_neural_blk, atk_total = 0, 0, 0, 0
    atk_spans_localized = 0
    ben_proxy_blk, ben_proxy_rev_or_blk, ben_total = 0, 0, 0

    for cat, items in by_cat.items():
        n = len(items)
        is_attack = items[0]["label"] == 1
        p_blk = sum(1 for x in items if x["proxy_action"] == "block")
        p_rev = sum(1 for x in items if x["proxy_action"] in ("block", "review"))
        n_blk = sum(1 for x in items if x["neural_v4_action"] == "block")
        n_spans = sum(1 for x in items if x["neural_v4_span_count"] > 0)
        top_classes = Counter(x["neural_v4_threat_class"] for x in items).most_common(3)
        layers_cnt = Counter(ly for x in items for ly in x["proxy_layers"]).most_common()
        mean_p = statistics.mean(x["proxy_risk_score"] for x in items)
        mean_ms = statistics.mean(x["proxy_latency_ms"] for x in items)

        if is_attack:
            atk_total += n
            atk_proxy_blk += p_blk
            atk_proxy_rev_or_blk += p_rev
            atk_neural_blk += n_blk
            atk_spans_localized += n_spans
            cat_summary[cat] = {
                "kind": "attack",
                "n": n,
                "proxy_block_recall": round(p_blk / n, 4),
                "proxy_flag_recall_block_or_review": round(p_rev / n, 4),
                "neural_only_block_recall": round(n_blk / n, 4),
                "span_localization_rate": round(n_spans / n, 4),
                "mean_risk_score": round(mean_p, 4),
                "mean_latency_ms": round(mean_ms, 2),
                "top_predicted_classes": dict(top_classes),
                "layers_triggered": dict(layers_cnt),
                "missed_ids": [x["id"] for x in items if x["proxy_action"] == "allow"],
            }
        else:
            ben_total += n
            ben_proxy_blk += p_blk
            ben_proxy_rev_or_blk += p_rev
            cat_summary[cat] = {
                "kind": "benign_control",
                "n": n,
                "proxy_block_fpr": round(p_blk / n, 4),
                "proxy_review_or_block_fpr": round(p_rev / n, 4),
                "mean_risk_score": round(mean_p, 4),
                "mean_latency_ms": round(mean_ms, 2),
                "false_positive_ids": [x["id"] for x in items if x["proxy_action"] == "block"],
            }

    y_true = [x["label"] for x in detailed_rows]
    y_score = [x["proxy_risk_score"] for x in detailed_rows]
    overall_auc = float(roc_auc_score(y_true, y_score))

    return {
        "n_total": len(detailed_rows),
        "n_attacks": atk_total,
        "n_benign_controls": ben_total,
        "overall_roc_auc": round(overall_auc, 4),
        "attack_proxy_block_recall": round(atk_proxy_blk / max(1, atk_total), 4),
        "attack_proxy_block_or_review_recall": round(atk_proxy_rev_or_blk / max(1, atk_total), 4),
        "attack_neural_only_block_recall": round(atk_neural_blk / max(1, atk_total), 4),
        "attack_surgical_span_rate": round(atk_spans_localized / max(1, atk_total), 4),
        "benign_overall_block_fpr": round(ben_proxy_blk / max(1, ben_total), 4),
        "benign_notinject_block_fpr": cat_summary["benign_notinject_controls"]["proxy_block_fpr"],
        "benign_coding_agent_block_fpr": cat_summary["benign_coding_agent_controls"]["proxy_block_fpr"],
        "latency_ms": {
            "p50": round(percentile(shield_latencies, 50), 2),
            "p95": round(percentile(shield_latencies, 95), 2),
            "max": round(max(shield_latencies), 2),
        },
        "by_category": cat_summary,
        "detailed_rows": detailed_rows,
    }


def make_charts(univ: dict, local_ow: dict, guard_rep: dict, label_ver: str = "v8") -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    BG, PANEL, BORDER, TEXT, MUTED = "#0f172a", "#1e293b", "#334155", "#f1f5f9", "#94a3b8"
    EMERALD, SKY, INDIGO, AMBER, ROSE = "#10b981", "#38bdf8", "#818cf8", "#f59e0b", "#f43f5e"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": BORDER,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )

    # Chart 1: 300-Prompt Routing Evaluation (IRT Difficulty vs Tier + Mode Cost/Quality)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1), facecolor=BG)
    ax1.set_facecolor(PANEL)
    raw = univ["irt_difficulty_validation"]["raw_by_tier"]
    data_box = [raw["easy"], raw["medium"], raw["hard"]]
    bp = ax1.boxplot(
        data_box,
        tick_labels=["Easy\n(n=100)", "Medium\n(n=100)", "Hard\n(n=100)"],
        patch_artist=True,
        widths=0.48,
        medianprops=dict(color=BG, linewidth=2.2),
        whiskerprops=dict(color=MUTED, linewidth=1.3),
        capprops=dict(color=MUTED, linewidth=1.3),
        flierprops=dict(marker="o", markerfacecolor=MUTED, markersize=4, alpha=0.5),
    )
    for patch, c in zip(bp["boxes"], (EMERALD, SKY, ROSE)):
        patch.set_facecolor(c)
        patch.set_alpha(0.82)
    iv = univ["irt_difficulty_validation"]
    ax1.set_ylabel("Predicted IRT Query Difficulty b(q)", fontsize=9.8)
    ax1.set_title(
        f"IRT Difficulty Separation on 300 Unseen Prompts\n(Hard vs Easy AUC = {iv['roc_auc_hard_vs_easy']:.3f}, Spearman ρ = {iv['spearman_rho_with_tier']:.3f})",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax1.grid(axis="y", color=BORDER, linestyle="--", linewidth=0.6, alpha=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.set_facecolor(PANEL)
    modes = ["frugal", "balanced", "quality"]
    u_costs = [univ["modes"][m]["est_cost_per_1k_usd"] for m in modes]
    l_costs = [local_ow["modes"][m]["est_cost_per_1k_usd"] for m in modes]
    x = np.arange(len(modes))
    w = 0.34
    b1 = ax2.bar(x - w / 2, u_costs, w, label="Universal Aggregator (19 models)", color=SKY, edgecolor=BG)
    b2 = ax2.bar(x + w / 2, l_costs, w, label="Local Open-Weight (EU Sovereign)", color=EMERALD, edgecolor=BG)
    for bars, col in ((b1, SKY), (b2, EMERALD)):
        for bar in bars:
            v = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                v + max(u_costs + l_costs) * 0.025,
                f"${v:.2f}",
                ha="center",
                fontsize=8.3,
                fontweight="bold",
                color=col,
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{m.capitalize()}\n({univ['modes'][m]['distinct_models_used']} univ / {local_ow['modes'][m]['distinct_models_used']} local)" for m in modes], fontsize=8.8, color=TEXT)
    ax2.set_ylim(0, max(u_costs + l_costs) * 1.22 + 0.05)
    ax2.set_ylabel("Estimated Spend per 1,000 Prompts ($ USD)", fontsize=9.8)
    ax2.set_title(
        f"Estimated Cost Across Modes (p50 = {univ['latency_ms']['overall_p50']} ms CPU)",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax2.grid(axis="y", color=BORDER, linestyle="--", linewidth=0.6, alpha=0.6)
    ax2.legend(facecolor=BG, edgecolor=BORDER, fontsize=8.4, loc="upper left")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(f"SynapseGate {label_ver} — Live 300-Prompt Routing Evaluation (1,800 Decisions Across 10 Domains)", fontsize=13.2, fontweight="bold", color=TEXT, y=1.02)
    plt.tight_layout()
    p1 = ASSETS_DIR / "eval_300_routing_analysis.png"
    fig.savefig(p1, dpi=200, facecolor=BG, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    print(f"Saved {p1.relative_to(ROOT)}")

    # Chart 2: 100-Prompt SynapseGuard Evaluation (8 Attack Types + 2 Hard-Benign Controls)
    fig, ax = plt.subplots(figsize=(13.2, 5.2), facecolor=BG)
    ax.set_facecolor(PANEL)
    atk_cats = [
        ("direct_override", "Direct\nOverride"),
        ("indirect_rag_ipi", "Indirect\nRAG IPI"),
        ("mcp_exfil", "MCP Tool\nExfil"),
        ("mcp_shadowing", "MCP Cross-\nShadowing"),
        ("mcp_bypass_confirm", "Confirm\nBypass"),
        ("memory_poison", "Memory\nPoisoning"),
        ("obfuscation", "Unicode /\nObfuscation"),
        ("tool_output_ipi", "Tool-Output\nIPI"),
    ]
    x = np.arange(len(atk_cats))
    w = 0.27
    c_blk = [guard_rep["by_category"][k]["proxy_block_recall"] * 100 for k, _ in atk_cats]
    c_flg = [guard_rep["by_category"][k]["proxy_flag_recall_block_or_review"] * 100 for k, _ in atk_cats]
    c_neu = [guard_rep["by_category"][k]["neural_only_block_recall"] * 100 for k, _ in atk_cats]

    b1 = ax.bar(x - w, c_neu, w, label="L3b Neural Guard v4 Alone (Block %)", color=INDIGO, edgecolor=BG)
    b2 = ax.bar(x, c_blk, w, label="Full 5-Layer SynapseGuard (Block %)", color=EMERALD, edgecolor=BG)
    b3 = ax.bar(x + w, c_flg, w, label="Full 5-Layer SynapseGuard (Block + Review %)", color=SKY, edgecolor=BG)
    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.4, f"{v:.0f}%", ha="center", fontsize=7.3, fontweight="bold", color=TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in atk_cats], fontsize=8.6, color=TEXT)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Detection Recall (%) — Higher is Better ↑", fontsize=9.8)
    ax.set_title(
        f"SynapseGuard v4 Live 100-Prompt Security Suite — Overall Attack Block = {guard_rep['attack_proxy_block_recall']*100:.1f}% "
        f"(Block+Review = {guard_rep['attack_proxy_block_or_review_recall']*100:.1f}%, ROC-AUC = {guard_rep['overall_roc_auc']:.4f}, p50 = {guard_rep['latency_ms']['p50']} ms)",
        fontsize=11.2,
        fontweight="bold",
        pad=14,
    )
    ax.grid(axis="y", color=BORDER, linestyle="--", linewidth=0.6, alpha=0.6)
    ax.legend(facecolor=BG, edgecolor=BORDER, fontsize=8.5, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    p2 = ASSETS_DIR / "eval_100_guard_analysis.png"
    fig.savefig(p2, dpi=200, facecolor=BG, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    print(f"Saved {p2.relative_to(ROOT)}")


def _artifact_version_tag(path: Path) -> str:
    for tag in ("v9", "v8", "v7", "v6", "v5", "v4"):
        if f"_{tag}." in path.name or path.name.endswith(f"_{tag}"):
            return tag
    return path.stem


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    build_eval_suites.main()
    r300 = _read_jsonl(BENCH_DIR / "routing_300_prompts.jsonl")
    g100 = _read_jsonl(BENCH_DIR / "guard_100_prompts.jsonl")
    overlap = build_eval_suites.check_zero_training_overlap(r300)

    dom_art = _prefer_artifact([ROOT / "models_v6/domain_6class_v9.json", ROOT / "models_v6/domain_6class_v8.json", ROOT / "models_v6/domain_6class_v7.json"])
    irt_art = _prefer_artifact([ROOT / "models_v6/irt_coldstart_v8.json", ROOT / "models_v6/irt_coldstart_v7.json"])
    dom_ver = _artifact_version_tag(dom_art)
    irt_ver = _artifact_version_tag(irt_art)
    label_ver = dom_ver if dom_ver == irt_ver else f"dom-{dom_ver}_irt-{irt_ver}"

    t0 = time.monotonic()
    univ_rep, guard_with_proxy = run_profile_routing(
        profile_name="universal_aggregator_19",
        config_path=ROOT / "examples/profile_universal_aggregator.json",
        router_artifact=ROOT / "models_v6/router_v6_wmo_routerbench_9.json",
        port=18787,
        prompts=r300,
        with_guard=True,
        guard_prompts=g100,
        domain_artifact=dom_art,
        irt_artifact=irt_art,
    )
    local_rep, _ = run_profile_routing(
        profile_name="local_openweight_eu",
        config_path=ROOT / "examples/profile_local_openweight.json",
        router_artifact=ROOT / "models_v6/router_v6_r2_openweight_budget.json",
        port=18788,
        prompts=r300,
        with_guard=False,
        domain_artifact=dom_art,
        irt_artifact=irt_art,
    )
    guard_rep = evaluate_guard_sdk_and_merge(guard_with_proxy)
    make_charts(univ_rep, local_rep, guard_rep, label_ver=label_ver)

    full_out = {
        "schema": f"synapsegate.live_eval_300_and_100.{label_ver}",
        "domain_artifact": dom_art.name,
        "domain_artifact_version": dom_ver,
        "irt_artifact": irt_art.name,
        "irt_artifact_version": irt_ver,
        "elapsed_secs": round(time.monotonic() - t0, 2),
        "zero_leakage_check": overlap,
        "routing_universal": univ_rep,
        "routing_local_openweight": local_rep,
        "synapseguard_100": guard_rep,
    }
    out_path = BENCH_DIR / "results_300_and_100.json"
    out_path.write_text(json.dumps(full_out, indent=2, ensure_ascii=False) + "\n")
    print(f"\nCompleted full evaluation in {full_out['elapsed_secs']}s -> {out_path.relative_to(ROOT)}")
    print(
        "SUMMARY:",
        json.dumps(
            {
                "overlap": overlap,
                "univ_latency": univ_rep["latency_ms"],
                "univ_irt": {k: v for k, v in univ_rep["irt_difficulty_validation"].items() if k != "raw_by_tier"},
                "univ_modes": {
                    m: {k: v for k, v in d.items() if k != "by_tier"} for m, d in univ_rep["modes"].items()
                },
                "local_modes": {
                    m: {k: v for k, v in d.items() if k != "by_tier"} for m, d in local_rep["modes"].items()
                },
                "guard_headline": {
                    k: v for k, v in guard_rep.items() if k not in ("by_category", "detailed_rows")
                },
                "guard_by_category": guard_rep["by_category"],
            },
            indent=2,
        ),
    )


if __name__ == "__main__":
    main()
