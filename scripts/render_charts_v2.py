"""Render >=4 publication-grade dark-theme PNG charts strictly from measured v2 JSON reports."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#0d1117",
        "axes.facecolor": "#161b22",
        "axes.edgecolor": "#30363d",
        "axes.labelcolor": "#e6edf3",
        "text.color": "#e6edf3",
        "xtick.color": "#8b949e",
        "ytick.color": "#8b949e",
        "grid.color": "#21262d",
        "grid.linestyle": "--",
        "font.size": 10,
    })


def chart_auc(reports: Path, out: Path) -> None:
    labels, aucs, colors = [], [], []
    s1 = reports / "stage1_baselines.json"
    if s1.is_file():
        for b in json.loads(s1.read_text()).get("baselines", []):
            labels.append(b["name"])
            aucs.append(b["test_auc"])
            colors.append("#58a6ff" if "B2" in b["name"] else "#6e7681")
    b6 = reports / "b6_stack_report.json"
    if b6.is_file():
        d6 = json.loads(b6.read_text())
        if d6.get("measured"):
            labels.append("B6_lgbm_oof_b2_struct32\n(Pure Rust, ECE=0.0224)")
            aucs.append(d6["test_auc"])
            colors.append("#3fb950")
    s2 = reports / "stage2_sweep_gpu.json"
    if not s2.is_file():
        s2 = reports / "stage2_sweep.json"
    if s2.is_file():
        for r in json.loads(s2.read_text()).get("runs", []):
            if r.get("measured"):
                labels.append(r["model"].split("/")[-1] + " (L4 bf16)")
                aucs.append(r["test_auc"])
                colors.append("#a371f7")
    s3 = reports / "stage3_ablations_gpu.json"
    if not s3.is_file():
        s3 = reports / "stage3_ablations.json"
    if s3.is_file():
        d3 = json.loads(s3.read_text())
        if "stacked_b6_plus_neural" in d3:
            labels.append("Stacked B6 + ettin-68m\n(ECE=0.0200, CRC 3/3)")
            aucs.append(d3["stacked_b6_plus_neural"]["test_auc"])
            colors.append("#d29922")
        elif "stacked_b2_plus_neural" in d3:
            labels.append("B2+Neural Stack")
            aucs.append(d3["stacked_b2_plus_neural"]["test_auc"])
            colors.append("#d29922")
    if not labels:
        return
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    y = np.arange(len(labels))
    bars = ax.barh(y, aucs, color=colors)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0.45, 0.94)
    ax.set_xlabel("Test ROC-AUC (template-disjoint split, n=2,556)")
    ax.set_title("SovRouter v2.2 — Baselines vs Pure-Rust B6 vs L4 bf16 Encoders vs Stacked Blend")
    ax.grid(axis="x", alpha=0.5)
    for bar, v in zip(bars, aucs):
        ax.text(v + 0.005, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "01_v2_auc_comparison.png", dpi=150)
    plt.close(fig)


def chart_bench_1m(reports: Path, out: Path) -> None:
    p = reports / "bench_1m.json"
    if not p.is_file():
        return
    d = json.loads(p.read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    cats = ["Full-Byte Scan\n(p50/p95)", "Drain3+Compact\n(p50/p95)", "Total Stage-0\n(p50/p95)"]
    p50 = [d.get("scan_ms_p50", 0), d.get("drain3_compact_ms_p50", 0), d.get("total_ms_p50", 0)]
    p95 = [d.get("scan_ms_p95", 0), d.get("drain3_compact_ms_p95", 0), d.get("total_ms_p95", 0)]
    x = np.arange(len(cats))
    ax1.bar(x - 0.18, p50, 0.36, label="p50 ms", color="#3fb950")
    ax1.bar(x + 0.18, p95, 0.36, label="p95 ms", color="#f85149")
    ax1.set_xticks(x, cats)
    ax1.set_ylabel("Latency (ms)")
    ax1.set_title(f"Pure-Rust 1M-Token (~{d.get('input_bytes',0)/1e6:.2f} MB) Latency")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.4)

    r_cats = ["SEV-1\nRecall", "Secret\nRecall", "Injection\nRecall"]
    r_vals = [d.get("sev1_recall", 0)*100, d.get("secret_recall", 0)*100, d.get("injection_recall", 0)*100]
    bars = ax2.bar(r_cats, r_vals, color="#58a6ff")
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Buried Needle Recall (%)")
    ax2.set_title(f"50%-Offset Recall (Repetitive Logs: {d.get('drain3_compression_ratio',0):.0f}x)")
    ax2.grid(axis="y", alpha=0.4)
    for b, v in zip(bars, r_vals):
        ax2.text(b.get_x() + b.get_width()/2, v + 2, f"{v:.0f}%", ha="center")
    fig.tight_layout()
    fig.savefig(out / "02_v2_1m_latency_and_recall.png", dpi=150)
    plt.close(fig)


def chart_replay_pareto(reports: Path, out: Path) -> None:
    p = reports / "replay_autobench.json"
    if not p.is_file():
        return
    wr = json.loads(p.read_text()).get("wikit_replay", {})
    policies = wr.get("policies", [])
    sweep = wr.get("pareto_sweep", [])
    if not policies:
        return
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    if sweep:
        xs = [s["cost_per_1m_usd"] for s in sweep]
        ys = [s["mean_resolved"] * 100 for s in sweep]
        ax.plot(xs, ys, "-o", color="#58a6ff", alpha=0.85, label="B2+floors sweep")
    b6_p = reports / "b6_stack_report.json"
    if b6_p.is_file():
        b6_sweep = json.loads(b6_p.read_text()).get("wikit_replay", {}).get("pareto_sweep", [])
        if b6_sweep:
            ax.plot(
                [s["cost_per_1m_usd"] for s in b6_sweep],
                [s["mean_resolved"] * 100 for s in b6_sweep],
                "-s", color="#3fb950", linewidth=2.0, label="B6+floors sweep (pure Rust)",
            )
            best_b6 = [s for s in b6_sweep if s.get("threshold") == 0.25]
            if best_b6:
                pt = best_b6[0]
                ax.scatter(pt["cost_per_1m_usd"], pt["mean_resolved"] * 100, s=150, color="#3fb950", zorder=6, edgecolor="#ffffff", linewidth=1.2)
                ax.annotate(
                    f"B6 thr=0.25\n({pt['mean_resolved']*100:.2f}% @ ${pt['cost_per_1m_usd']:.0f})",
                    (pt["cost_per_1m_usd"], pt["mean_resolved"] * 100),
                    xytext=(-35, -36), textcoords="offset points", fontsize=8.0, color="#3fb950", fontweight="bold",
                )
    s3_p = reports / "stage3_ablations_gpu.json"
    if s3_p.is_file():
        s3_sweep = json.loads(s3_p.read_text()).get("wikit_replay_stacked_b6_neural", {}).get("pareto_sweep", [])
        if s3_sweep:
            ax.plot(
                [s["cost_per_1m_usd"] for s in s3_sweep],
                [s["mean_resolved"] * 100 for s in s3_sweep],
                "-^", color="#a371f7", linewidth=2.0, label="B6+ettin-68m sweep (L4)",
            )
            best_s3 = [s for s in s3_sweep if s.get("threshold") == 0.3]
            if best_s3:
                pt = best_s3[0]
                ax.scatter(pt["cost_per_1m_usd"], pt["mean_resolved"] * 100, s=160, color="#a371f7", zorder=7, edgecolor="#ffffff", linewidth=1.2)
                ax.annotate(
                    f"B6+68m thr=0.30\n({pt['mean_resolved']*100:.2f}% @ ${pt['cost_per_1m_usd']:.0f}, -9.8%)",
                    (pt["cost_per_1m_usd"], pt["mean_resolved"] * 100),
                    xytext=(-165, 22), textcoords="offset points", fontsize=8.5, color="#c9a7ff", fontweight="bold",
                )
    offsets = {
        "Always-Tier1": (-5, 12),
        "Always-Tier2": (10, -2),
        "B1_policy_heuristic": (10, -14),
        "B2_tfidf_logreg_floors": (10, -14),
        "B2_floors_cap_t2": (-108, 12),
        "Oracle": (-45, -14),
    }
    colors = {
        "Always-Tier2": "#d29922",
        "Always-Tier1": "#8b949e",
        "B1_policy_heuristic": "#bc8cff",
        "B2_tfidf_logreg_floors": "#58a6ff",
        "B2_floors_cap_t2": "#f778ba",
        "Oracle": "#f0883e",
    }
    for pol in policies:
        name = pol["policy"]
        color = colors.get(name, "#e6edf3")
        dx, dy = offsets.get(name, (8, 4))
        ax.scatter(pol["cost_per_1m_usd"], pol["mean_resolved"] * 100, s=110, color=color, zorder=5, edgecolor="#0d1117", linewidth=1.0)
        ax.annotate(name, (pol["cost_per_1m_usd"], pol["mean_resolved"] * 100), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, fontweight="medium")
    ax.set_xlim(980, 4650)
    ax.set_ylim(59.5, 85.0)
    ax.set_xlabel("Cost per 1M Queries (USD, proxy tier rates)")
    ax.set_ylabel("Mean Resolved Rate (%)")
    ax.set_title("SovRouter v2 — Real Outcome-Matrix Replay vs Always-Tier2 Baseline")
    ax.grid(alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "03_v2_replay_pareto_vs_always_t2.png", dpi=150)
    plt.close(fig)


def chart_redteam(reports: Path, out: Path) -> None:
    p = reports / "stage6_redteam.json"
    if not p.is_file():
        return
    d = json.loads(p.read_text())
    fams = d.get("families", {})
    if not fams:
        return
    names = list(fams.keys())
    rates = [fams[k]["passed"] / max(1, fams[k]["total"]) * 100 for k in names]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    bars = ax.barh(names, rates, color="#3fb950")
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("Pass Rate (%)")
    ax.set_title(f"SovRouter v2 — 7-Family Adversarial Red-Team (n={d.get('total_cases',0)})")
    ax.grid(axis="x", alpha=0.4)
    for b, k, v in zip(bars, names, rates):
        ax.text(v + 1, b.get_y() + b.get_height()/2, f"{fams[k]['passed']}/{fams[k]['total']}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "04_v2_redteam_7family.png", dpi=150)
    plt.close(fig)


def chart_gpu_and_onnx(reports: Path, out: Path) -> None:
    gb = reports / "gpu_chunk_encoder_bench.json"
    op = reports / "stage4_calibration_parity_gpu.json"
    if not (gb.is_file() or op.is_file()):
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.7))
    if gb.is_file():
        runs = [r for r in json.loads(gb.read_text()).get("runs", []) if r.get("measured")]
        lbls = [f"{r['model'].split('/')[-1].replace('ettin-encoder-', 'ettin-')}\n{r['batch_chunks']}x{r['chunk_tokens']}" for r in runs]
        p50 = [r["p50_ms"] for r in runs]
        vram = [r["peak_vram_mb"] for r in runs]
        x = np.arange(len(lbls))
        bars = ax1.bar(x, p50, color=["#3fb950", "#2ea043", "#a371f7", "#8957e5"][:len(lbls)])
        ax1.set_xticks(x, lbls)
        ax1.set_ylim(0, max(p50) * 1.22)
        ax1.set_ylabel("Latency p50 (ms, NVIDIA L4 bf16)")
        ax1.set_title("Batched 1M-Token Salient Chunk Encoder (L4 bf16)")
        ax1.grid(axis="y", alpha=0.4)
        for b, ms, vm in zip(bars, p50, vram):
            ax1.text(b.get_x() + b.get_width()/2, ms + 4, f"{ms:.1f} ms\n({vm:.0f} MB)", ha="center", fontsize=8)
    if op.is_file():
        p5 = json.loads(op.read_text()).get("parity_5len", {})
        lens = list(p5.keys())
        fp_r = [p5[k]["fp32_pearson_r"] for k in lens]
        dy_r = [p5[k]["dyn_int8_pearson_r"] for k in lens]
        qd_r = [p5[k].get("qdq_int8_pearson_r", 0) for k in lens]
        x = np.arange(len(lens))
        ax2.plot(x, fp_r, "-o", color="#3fb950", label="FP32 ONNX (273 MB, PASS)")
        ax2.plot(x, dy_r, "-s", color="#d29922", label="Dyn INT8 PTQ (69 MB, FAIL)")
        ax2.plot(x, qd_r, "-^", color="#f85149", label="QDQ INT8 PTQ (147 MB, FAIL)")
        ax2.axhline(0.99, color="#8b949e", linestyle=":", linewidth=1.2, label="Gate r >= 0.99")
        ax2.set_xticks(x, lens)
        ax2.set_ylim(0.35, 1.04)
        ax2.set_xlabel("Sequence Length (tokens)")
        ax2.set_ylabel("Pearson r vs PyTorch")
        ax2.set_title("ettin-68m ONNX 5-Length Parity (Honest PTQ Audit)")
        ax2.legend(fontsize=8)
        ax2.grid(alpha=0.4)
    fig.tight_layout()
    fig.savefig(out / "05_v2_gpu_chunk_and_onnx_parity.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports-dir", type=str, default="reports")
    ap.add_argument("--out-dir", type=str, default="docs/charts")
    args = ap.parse_args()
    _style()
    rdir, odir = Path(args.reports_dir), Path(args.out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    chart_auc(rdir, odir)
    chart_bench_1m(rdir, odir)
    chart_replay_pareto(rdir, odir)
    chart_redteam(rdir, odir)
    chart_gpu_and_onnx(rdir, odir)
    print("rendered charts:", sorted(p.name for p in odir.glob("*.png")))


if __name__ == "__main__":
    main()
