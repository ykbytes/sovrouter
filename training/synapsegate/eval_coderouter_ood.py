"""Honest 5-Fold Nested Cross-Validation on Lance1573/CodeRouterBench `ood176` (MIT, 2026 coding agents).

CRITICAL DATA AUDIT NOTE:
  Upstream `Lance1573/CodeRouterBench` only ships real `"prompt"` text in `ood176_tasks.jsonl`
  (176 tasks x 8 models); `id_tasks.jsonl` and `id_test_tasks.jsonl` contain only ID/dimension
  metadata with NO `"prompt"` column. Therefore this script refuses to train on empty strings
  (enforced by `assert all(p.strip() for p in prompts)`) and runs strict 5-fold nested CV
  (inner validation fold tunes Ridge `alpha` and `lambda`) strictly on the 176 real task prompts.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

SEED = 1337


def load_ood176(tasks_path: Path, res_csv: Path) -> Tuple[List[str], List[str], np.ndarray, np.ndarray]:
    tasks: Dict[str, str] = {}
    with open(tasks_path, "r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            tasks[r["task_id"]] = str(r.get("prompt") or "")

    s_map: Dict[str, Dict[str, float]] = {}
    c_map: Dict[str, Dict[str, float]] = {}
    mset = set()
    with open(res_csv, "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            tid = row["task_id"]
            if tid not in tasks:
                continue
            m = row["model"]
            try:
                sc_raw = row.get("score") if row.get("score") not in (None, "") else row.get("resolved")
                sc = float(sc_raw)
                co = float(row["cost_usd"])
            except Exception:
                continue
            mset.add(m)
            s_map.setdefault(tid, {})[m] = sc
            c_map.setdefault(tid, {})[m] = co

    models = sorted(m for m in mset if sum(1 for t in tasks if m in s_map.get(t, {})) >= int(0.95 * len(tasks)))
    tids = sorted(t for t in tasks if all(m in s_map.get(t, {}) for m in models))
    prompts = [tasks[t] for t in tids]
    # Hard anti-empty-prompt invariant!
    assert len(prompts) >= 100 and all(p.strip() for p in prompts), (
        f"Empty prompt detected in {tasks_path}! Refusing to run degenerate empty-string routing."
    )
    S = np.array([[s_map[t][m] for m in models] for t in tids], dtype=np.float32)
    C = np.array([[c_map[t][m] for m in models] for t in tids], dtype=np.float32)
    return prompts, models, S, C


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--only-granite", action="store_true")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo_root))
    from training.synapsegate.train_v5_router_benchmark import (
        OnnxMultiWindowEncoder,
        bootstrap_cost_saved_ci,
        bootstrap_diff_ci,
        compute_pareto_auacc,
        select_val_lambda,
    )

    raw = args.repo_root / "data_v5" / "raw"
    out_path = args.repo_root / "reports/v5" / "coderouter_ood176_report.json"

    prompts, models, S, C = load_ood176(raw / "coderouter_ood176_tasks.jsonl", raw / "coderouter_ood176_results_long.csv")
    print(f"CodeRouterBench ood176 loaded: n={len(prompts)} real non-empty prompts x {len(models)} models={models}", flush=True)

    single_models = {}
    for j, m in enumerate(models):
        single_models[m] = {
            "avg_perf_pct": round(float(S[:, j].mean()) * 100.0, 2),
            "total_usd": round(float(C[:, j].sum()), 2),
            "mean_cost_usd": round(float(C[:, j].mean()), 6),
        }
    best_single_j = int(np.argmax(S.mean(axis=0)))

    pub = json.loads((raw / "coderouter_baseline_metrics.json").read_text(encoding="utf-8"))
    pub_summary = []
    for row in pub.get("metrics", []):
        name = row.get("Router") or row.get("method") or row.get("name")
        if name:
            pub_summary.append({
                "router": name,
                "avg_perf_pct": row.get("AvgPerf%"),
                "total_usd": row.get("$Total"),
                "perf_per_usd": row.get("Perf/$"),
            })

    granite_ft_fp32 = args.repo_root / "archive/models_v5" / "synapsegate_granite_v5_fp32.onnx"
    granite_ft_int8 = args.repo_root / "archive/models_v5" / "synapsegate_granite_v5_int8.onnx"
    granite_base_fp32 = args.repo_root / "archive/models_v5" / "granite_107m_multi_fp32.onnx"
    granite_base_int8 = args.repo_root / "archive/models_v5" / "granite_107m_multi_int8.onnx"
    if granite_ft_fp32.exists():
        granite_onnx, granite_tag = str(granite_ft_fp32), "granite_107m_multi_fp32_ft"
    elif granite_ft_int8.exists():
        granite_onnx, granite_tag = str(granite_ft_int8), "granite_107m_multi_int8_ft"
    elif granite_base_fp32.exists():
        granite_onnx, granite_tag = str(granite_base_fp32), "granite_107m_multi_fp32"
    else:
        granite_onnx, granite_tag = str(granite_base_int8), "granite_107m_multi_int8"

    enc_specs = []
    if not args.only_granite:
        enc_specs.append(("arctic_xs_int8", "Snowflake/snowflake-arctic-embed-xs", "onnx/model_int8.onnx", "Represent this sentence for searching relevant passages: "))
    enc_specs.append((granite_tag, "ibm-granite/granite-embedding-107m-multilingual", granite_onnx, ""))

    out_results = {
        "benchmark": "Lance1573/CodeRouterBench ood176 (MIT, 5-fold nested CV on 176 real prompts)",
        "evaluation_note": (
            "Upstream CodeRouterBench `id_tasks.jsonl` and `id_test_tasks.jsonl` omit prompt text "
            "(only `task_id`/`dimension` metadata). Therefore SynapseGate v5 is evaluated via strict "
            "5-fold nested CV solely on the 176 real-prompt tasks in `ood176_tasks.jsonl` (never on empty strings)."
        ),
        "n_queries": len(prompts),
        "models": models,
        "single_model_baselines": single_models,
        "best_single_model": {
            "model": models[best_single_j],
            **single_models[models[best_single_j]],
        },
        "published_ood176_reference": pub_summary,
        "synapsegate_v5_encoders": {},
    }

    kf_outer = KFold(n_splits=5, shuffle=True, random_state=SEED)
    c_min, c_max = float(C.mean(axis=0).min()), float(C.mean(axis=0).max())

    for ename, repo, onnx_f, pref in enc_specs:
        enc = OnnxMultiWindowEncoder(repo, onnx_f, prefix=pref, max_len=512, threads=args.threads)
        E, F = enc.encode_texts(prompts)

        oof_S = np.zeros_like(S)
        oof_C = np.zeros_like(C)
        picks_by_tag: Dict[str, np.ndarray] = {
            "high_quality_98": np.zeros(len(prompts), dtype=np.int64),
            "balanced_92": np.zeros(len(prompts), dtype=np.int64),
            "frugal_85": np.zeros(len(prompts), dtype=np.int64),
        }
        chosen_alphas: List[float] = []

        for fold_idx, (tr_full, te_ix) in enumerate(kf_outer.split(E)):
            # Inner 80/20 split inside tr_full strictly tunes Ridge alpha & lambda (zero te_ix peeking!)
            rng = np.random.default_rng(SEED + fold_idx)
            perm = rng.permutation(tr_full)
            n_val = max(16, int(0.20 * len(perm)))
            va_ix, tr_ix = perm[:n_val], perm[n_val:]

            sc_in = StandardScaler().fit(F[tr_ix])
            X_tr_in = np.hstack([E[tr_ix], sc_in.transform(F[tr_ix]).astype(np.float32)])
            X_va_in = np.hstack([E[va_ix], sc_in.transform(F[va_ix]).astype(np.float32)])

            best_a, best_mse = 30.0, 1e18
            for a in (3.0, 10.0, 30.0, 100.0, 300.0):
                r = Ridge(alpha=a).fit(X_tr_in, S[tr_ix])
                mse = float(np.mean((np.clip(r.predict(X_va_in), 0.0, 1.0) - S[va_ix]) ** 2))
                if mse < best_mse:
                    best_mse, best_a = mse, a
            chosen_alphas.append(best_a)

            reg_S_in = Ridge(alpha=best_a).fit(X_tr_in, S[tr_ix])
            reg_C_in = Ridge(alpha=best_a).fit(X_tr_in, np.log1p(C[tr_ix] * 1e4))
            pS_va = np.clip(reg_S_in.predict(X_va_in), 0.0, 1.0)
            pC_va = np.expm1(np.clip(reg_C_in.predict(X_va_in), 0.0, 12.0)) / 1e4

            # Refit on full outer training fold with val-selected alpha; use inner-val-tuned lambda on te_ix
            sc_out = StandardScaler().fit(F[tr_full])
            X_tr_out = np.hstack([E[tr_full], sc_out.transform(F[tr_full]).astype(np.float32)])
            X_te_out = np.hstack([E[te_ix], sc_out.transform(F[te_ix]).astype(np.float32)])
            reg_S_out = Ridge(alpha=best_a).fit(X_tr_out, S[tr_full])
            reg_C_out = Ridge(alpha=best_a).fit(X_tr_out, np.log1p(C[tr_full] * 1e4))
            pS_te = np.clip(reg_S_out.predict(X_te_out), 0.0, 1.0)
            pC_te = np.expm1(np.clip(reg_C_out.predict(X_te_out), 0.0, 12.0)) / 1e4
            oof_S[te_ix] = pS_te
            oof_C[te_ix] = pC_te

            c_scale = float(np.median(C[tr_ix].mean(axis=0)))
            ba_va = float(S[va_ix].mean(axis=0).max())
            for tag, frac in [("high_quality_98", 0.98), ("balanced_92", 0.92), ("frugal_85", 0.85)]:
                lam = select_val_lambda(pS_va, pC_va, S[va_ix], C[va_ix], frac * ba_va, c_scale)
                picks_by_tag[tag][te_ix] = np.argmax(pS_te - lam * (pC_te / max(c_scale, 1e-9)), axis=1)

        c_scale_all = float(np.median(C.mean(axis=0)))
        auacc, _ = compute_pareto_auacc(oof_S, oof_C, S, C, c_scale_all, c_min, c_max)
        idx_all = np.arange(len(prompts))
        op_points = {}
        for tag, picks in picks_by_tag.items():
            perf_vec = S[idx_all, picks]
            cost_vec = C[idx_all, picks]
            ci_p = bootstrap_diff_ci(perf_vec, S[:, best_single_j])
            ci_s = bootstrap_cost_saved_ci(cost_vec, C[:, best_single_j])
            # Distribution of selected models
            dist = {models[j]: int(np.sum(picks == j)) for j in range(len(models)) if np.any(picks == j)}
            op_points[tag] = {
                "cv_avg_perf_pct": round(float(perf_vec.mean()) * 100.0, 2),
                "delta_vs_best_single_ci95_pp": [round(ci_p[0] * 100.0, 2), round(ci_p[1] * 100.0, 2)],
                "cv_total_usd": round(float(cost_vec.sum()), 2),
                "cost_saved_vs_best_single_pct": round((1.0 - float(cost_vec.sum()) / max(float(C[:, best_single_j].sum()), 1e-9)) * 100.0, 1),
                "cost_saved_ci95_pct": ci_s,
                "cv_perf_per_usd": round((float(perf_vec.mean()) * 100.0) / max(float(cost_vec.sum()), 1e-6), 2),
                "model_selection_counts": dist,
            }

        out_results["synapsegate_v5_encoders"][ename] = {
            "fold_alphas": chosen_alphas,
            "pareto_auacc_5fold_cv": auacc,
            "operating_points": op_points,
        }
        print(f"[{ename}] 5-fold CV AUACC={auacc} | {json.dumps(op_points)}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_results, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED {out_path}", flush=True)


if __name__ == "__main__":
    main()
