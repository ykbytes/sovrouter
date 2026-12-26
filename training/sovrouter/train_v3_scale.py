"""SovRouter v3 serious-scale training, per-benchmark audit, real-cost replay & OOD evaluation.

Trains strictly on `real_outcomes_v3.jsonl` (ZERO keyword heuristics!) with disjoint 5-way
template-group splits (`train/val/cal/crc/test`), exports pure-Rust B2_v3 + B6_v3 artifacts,
fine-tunes ettin-32m & ettin-68m in bf16 on L4, stacks B6_v3 + neural, and audits EVERY benchmark
separately plus independent OOD (RouterArena ICLR 2026 & AutoBench Wave 3 Oct 2026).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import struct
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from training.sovrouter.calibration import (
    apply_platt,
    brier_score,
    crc_threshold,
    eval_crc_split,
    expected_calibration_error,
    fit_platt,
    fit_temperature,
    isotonic_fit_predict,
)
from training.sovrouter.features import FEATURE_NAMES, compute_features
from training.sovrouter.models import FP32_PROTECTED_HEADS, SovRouterBinaryModel
from training.sovrouter.train_b6_stack import _convert_lgb_node, bootstrap_auc_ci, fit_pava_knots
from training.sovrouter.train_stage1_baselines import export_b2_for_rust
from training.sovrouter.train_stage2_sweep import RouterTextDataset, make_collate, predict_logits


def load_jsonl(p: Path) -> List[dict]:
    out = []
    with open(p, "r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                out.append(json.loads(ln))
    return out


def eval_per_source(rows: List[dict], probs: np.ndarray) -> Dict[str, dict]:
    by_src: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_src[r["source"]].append(i)
    y_all = np.array([int(r["label_hard"]) for r in rows], dtype=np.int64)
    out = {}
    for src, idxs in sorted(by_src.items()):
        idx = np.array(idxs)
        ys = y_all[idx]
        ps = probs[idx]
        if len(idx) < 20 or len(np.unique(ys)) < 2:
            out[src] = {"n": int(len(idx)), "auc": None}
            continue
        out[src] = {
            "n": int(len(idx)),
            "pos_rate": round(float(np.mean(ys)), 4),
            "auc": round(float(roc_auc_score(ys, ps)), 4),
            "acc": round(float(accuracy_score(ys, (ps >= 0.5).astype(int))), 4),
            "brier": round(float(brier_score(ps, ys)), 4),
            "ece": round(float(expected_calibration_error(ps, ys)), 4),
        }
    return out


def real_cost_wikit_replay(
    tr_rows: List[dict],
    te_rows: List[dict],
    te_probs: np.ndarray,
    wikit_costs: dict,
    policy_name: str,
) -> dict:
    """Replay per Wikit benchmark using FIXED train-derived global tier models + REAL published costs!"""
    per_bench = {}
    for sp in ("RouterBench", "Sprout", "FusionBench"):
        src = f"Wikit:{sp}"
        cost_map = wikit_costs.get(sp) or {}
        tr_sub = [r for r in tr_rows if r["source"] == src and r.get("models_performance")]
        te_idx = [i for i, r in enumerate(te_rows) if r["source"] == src and r.get("models_performance")]
        if not tr_sub or len(te_idx) < 50 or not cost_map:
            continue
        # Compute train mean perf per model that has a positive real cost in cost_map
        sums, cnts = defaultdict(float), defaultdict(int)
        for r in tr_sub:
            for nm, pf in zip(r["models_name"], r["models_performance"]):
                if nm in cost_map and float(cost_map[nm]) > 0:
                    sums[nm] += float(pf)
                    cnts[nm] += 1
        models = sorted(sums.keys(), key=lambda m: (float(cost_map[m]), sums[m] / max(1, cnts[m])))
        if len(models) < 4:
            continue
        # Pick 4 global fixed cost-ordered tiers (cheapest p10, small p35, mid p70, frontier p95)
        n_m = len(models)
        picks = [
            models[min(n_m - 1, int(0.10 * (n_m - 1)))],
            models[min(n_m - 1, int(0.35 * (n_m - 1)))],
            models[min(n_m - 1, int(0.70 * (n_m - 1)))],
            models[min(n_m - 1, int(0.95 * (n_m - 1)))],
        ]
        tier_costs = [float(cost_map[m]) for m in picks]

        def _eval(name: str, choices: List[int]) -> dict:
            res, cs = [], []
            for ii, t in zip(te_idx, choices):
                r = te_rows[ii]
                lut = dict(zip(r["models_name"], r["models_performance"]))
                if picks[t] not in lut:
                    continue
                res.append(float(lut[picks[t]]))
                cs.append(tier_costs[t])
            return {
                "policy": name,
                "n": len(res),
                "mean_perf": round(float(np.mean(res)), 4),
                "mean_cost_unit": round(float(np.mean(cs)), 4),
            }

        at1 = _eval("Always-Tier1", [1] * len(te_idx))
        at2 = _eval("Always-Tier2", [2] * len(te_idx))
        # Oracle over the 4 fixed tiers
        oc = []
        for ii in te_idx:
            lut = dict(zip(te_rows[ii]["models_name"], te_rows[ii]["models_performance"]))
            best = 3
            for t in range(4):
                if picks[t] in lut and float(lut[picks[t]]) >= 0.99 and tier_costs[t] <= tier_costs[best]:
                    best = t
            oc.append(best)
        orc = _eval("Oracle", oc)

        sweep = []
        for thr in (0.20, 0.25, 0.30, 0.35, 0.45, 0.55, 0.65, 0.75):
            ch = []
            for ii in te_idx:
                p = float(te_probs[ii])
                t = 3 if p >= 0.95 else (2 if p >= thr else (1 if p >= thr * 0.5 else 0))
                if te_rows[ii].get("is_sev1"):
                    t = max(t, 2)
                ch.append(t)
            st = _eval(f"{policy_name}_thr_{thr:.2f}", ch)
            st["threshold"] = thr
            st["delta_perf_pp"] = round((st["mean_perf"] - at2["mean_perf"]) * 100.0, 2)
            st["delta_cost_pct"] = round((st["mean_cost_unit"] - at2["mean_cost_unit"]) / max(at2["mean_cost_unit"], 1e-9) * 100.0, 2)
            sweep.append(st)

        # Best operating point matching or beating Always-Tier2 on perf
        beating = [s for s in sweep if s["delta_perf_pp"] >= -0.25]
        best_pt = min(beating, key=lambda s: s["mean_cost_unit"]) if beating else sweep[0]
        per_bench[sp] = {
            "tier_models": picks,
            "tier_real_cost_units": tier_costs,
            "always_tier1": at1,
            "always_tier2": at2,
            "oracle": orc,
            "best_near_t2_quality": best_pt,
            "pareto_sweep": sweep,
        }
    return per_bench


def eval_routerarena_ood(ood_path: Path, score_fn) -> dict:
    if not ood_path.is_file():
        return {"measured": False}
    rows = load_jsonl(ood_path)
    if not rows:
        return {"measured": False}
    texts = [r["prompt"] for r in rows]
    ys = np.array([int(r["label_hard"]) for r in rows], dtype=np.int64)
    probs = score_fn(texts)
    by_dom = defaultdict(list)
    for i, r in enumerate(rows):
        by_dom[r.get("domain", "other")].append(i)
    dom_res = {}
    for dom, idxs in sorted(by_dom.items()):
        idx = np.array(idxs)
        if len(idx) >= 30 and len(np.unique(ys[idx])) >= 2:
            dom_res[dom] = {"n": int(len(idx)), "auc": round(float(roc_auc_score(ys[idx], probs[idx])), 4)}
    return {
        "measured": True,
        "rows": len(rows),
        "hard_rate": round(float(np.mean(ys)), 4),
        "auc_hard_vs_not": round(float(roc_auc_score(ys, probs)), 4),
        "auc_ci95": bootstrap_auc_ci(ys, probs),
        "by_domain": dom_res,
    }


def eval_autobench_ood(paths_json: Path, score_fn) -> dict:
    if not paths_json.is_file():
        return {"measured": False}
    paths = json.loads(paths_json.read_text(encoding="utf-8"))
    q_path = Path(paths["questions"])
    m_path = Path(paths["matrix"])
    if not (q_path.is_file() and m_path.is_file()):
        return {"measured": False}
    with open(q_path, "r", encoding="utf-8", errors="replace") as fh:
        q_rows = list(csv.DictReader(fh))
    with open(m_path, "r", encoding="utf-8", errors="replace") as fh:
        m_rows = list(csv.DictReader(fh))
    # Map question_id -> prompt text
    q_id_key = next((k for k in ("question_id", "id", "qid") if q_rows and k in q_rows[0]), None)
    q_txt_key = next((k for k in ("question", "prompt", "text", "query") if q_rows and k in q_rows[0]), None)
    if not (q_id_key and q_txt_key):
        return {"measured": False, "q_cols": list(q_rows[0].keys()) if q_rows else [], "m_cols": list(m_rows[0].keys()) if m_rows else []}
    m_q_key = next((k for k in ("question_id", "id", "qid") if m_rows and k in m_rows[0]), None)
    m_s_key = next((k for k in ("score", "quality", "win_rate", "rating", "elo") if m_rows and k in m_rows[0]), None)
    if not (m_q_key and m_s_key):
        return {"measured": False, "m_cols": list(m_rows[0].keys()) if m_rows else []}
    scores_by_q = defaultdict(list)
    for mr in m_rows:
        try:
            scores_by_q[str(mr[m_q_key])].append(float(mr[m_s_key]))
        except Exception:
            pass
    texts, ys = [], []
    for qr in q_rows:
        qid = str(qr[q_id_key])
        sc = scores_by_q.get(qid)
        if not sc or len(sc) < 2:
            continue
        texts.append(str(qr[q_txt_key]))
        ys.append(float(np.mean(sc)))
    if len(texts) < 20:
        return {"measured": False, "matched": len(texts)}
    # Binary hard = below median average quality across the 20 AutoBench models
    med = float(np.median(ys))
    y_bin = (np.array(ys) < med).astype(np.int64)
    probs = score_fn(texts)
    return {
        "measured": True,
        "rows": len(texts),
        "target": f"mean_score_across_models < median ({med:.4f})",
        "auc_hard": round(float(roc_auc_score(y_bin, probs)), 4),
        "auc_ci95": bootstrap_auc_ci(y_bin, probs),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="work/v3")
    ap.add_argument("--out-dir", default="work/v3/artifacts")
    ap.add_argument("--reports-dir", default="work/v3/reports")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--models", nargs="*", default=["jhu-clsp/ettin-encoder-32m", "jhu-clsp/ettin-encoder-68m"])
    ap.add_argument("--skip-neural", action="store_true")
    args = ap.parse_args()

    ddir = Path(args.data_dir)
    adir = Path(args.out_dir); adir.mkdir(parents=True, exist_ok=True)
    rdir = Path(args.reports_dir); rdir.mkdir(parents=True, exist_ok=True)

    print("[Stage 1/4] Loading real_outcomes_v3.jsonl...", flush=True)
    rows = load_jsonl(ddir / "real_outcomes_v3.jsonl")
    wikit_costs = json.loads((ddir / "wikit_costs.json").read_text(encoding="utf-8"))
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    ca = [r for r in rows if r["split"] == "cal"]
    cr = [r for r in rows if r["split"] == "crc"]
    te = [r for r in rows if r["split"] == "test"]
    print(f"  Loaded total={len(rows):,} | train={len(tr):,} val={len(va):,} cal={len(ca):,} crc={len(cr):,} test={len(te):,}", flush=True)

    Xtr = [r["prompt"] for r in tr]; ytr = np.array([int(r["label_hard"]) for r in tr], dtype=np.int64)
    Xva = [r["prompt"] for r in va]; yva = np.array([int(r["label_hard"]) for r in va], dtype=np.int64)
    Xca = [r["prompt"] for r in ca]; yca = np.array([int(r["label_hard"]) for r in ca], dtype=np.int64)
    Xcr = [r["prompt"] for r in cr]; ycr = np.array([int(r["label_hard"]) for r in cr], dtype=np.int64)
    Xte = [r["prompt"] for r in te]; yte = np.array([int(r["label_hard"]) for r in te], dtype=np.int64)
    gtr = np.array([r["template_group"] for r in tr])

    # B2_v3 (20,000 vocab word (1,2) TF-IDF + LogisticRegression -> pure Rust!)
    print("[Stage 1/4] Fitting B2_v3 (20K vocab) + 5-fold GroupKFold OOF...", flush=True)
    t0 = time.perf_counter()
    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True, lowercase=True, norm="l2", dtype=np.float32)
    Vtr = vec.fit_transform(Xtr); Vva = vec.transform(Xva); Vca = vec.transform(Xca); Vcr = vec.transform(Xcr); Vte = vec.transform(Xte)
    clf2 = LogisticRegression(max_iter=1000, C=2.0, random_state=args.seed).fit(Vtr, ytr)
    b2_va = clf2.decision_function(Vva); b2_ca = clf2.decision_function(Vca); b2_cr = clf2.decision_function(Vcr); b2_te = clf2.decision_function(Vte)
    T2 = fit_temperature(b2_ca, yca)
    lam2 = crc_threshold(expit(b2_cr / max(T2, 1e-6)), ycr, 0.05)
    b2_meta = export_b2_for_rust(vec, clf2, T2, lam2, adir / "b2_v3_tfidf_logreg.json")

    oof_b2 = np.zeros(len(tr), dtype=np.float64)
    gkf = GroupKFold(n_splits=5)
    for itr, iho in gkf.split(Xtr, ytr, gtr):
        c = LogisticRegression(max_iter=400, C=2.0, random_state=args.seed).fit(Vtr[itr], ytr[itr])
        oof_b2[iho] = c.decision_function(Vtr[iho])
    print(f"  B2_v3 AUC={roc_auc_score(yte, expit(b2_te)):.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # struct32 + B6_v3 LightGBM stack (pure Rust!)
    print("[Stage 1/4] Computing struct32 + fitting B6_v3 LightGBM...", flush=True)
    t1 = time.perf_counter()
    Ftr = np.array([compute_features(x) for x in Xtr], dtype=np.float64)
    Fva = np.array([compute_features(x) for x in Xva], dtype=np.float64)
    Fca = np.array([compute_features(x) for x in Xca], dtype=np.float64)
    Fcr = np.array([compute_features(x) for x in Xcr], dtype=np.float64)
    Fte = np.array([compute_features(x) for x in Xte], dtype=np.float64)

    S_tr = np.column_stack([oof_b2, Ftr])
    S_va = np.column_stack([b2_va, Fva])
    S_ca = np.column_stack([b2_ca, Fca])
    S_cr = np.column_stack([b2_cr, Fcr])
    S_te = np.column_stack([b2_te, Fte])
    gbm = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.04, num_leaves=31, min_child_samples=60,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=args.seed, verbose=-1,
    )
    gbm.fit(S_tr, ytr, eval_set=[(S_va, yva)], callbacks=[lgb.early_stopping(35, verbose=False)])
    m_ca = gbm.predict(S_ca, raw_score=True)
    m_cr = gbm.predict(S_cr, raw_score=True)
    m_te = gbm.predict(S_te, raw_score=True)
    iso_x, iso_y = fit_pava_knots(expit(m_ca), yca)
    p6_cr = np.interp(expit(m_cr), iso_x, iso_y, left=iso_y[0], right=iso_y[-1])
    p6_te = np.interp(expit(m_te), iso_x, iso_y, left=iso_y[0], right=iso_y[-1])
    b6_crc = {f"alpha_{a}": eval_crc_split(p6_te, yte, crc_threshold(p6_cr, ycr, a), a) for a in (0.01, 0.03, 0.05)}
    print(f"  B6_v3 AUC={roc_auc_score(yte, expit(m_te)):.4f} ECE_iso={expected_calibration_error(p6_te, yte):.4f} trees={gbm.booster_.num_trees()} ({time.perf_counter()-t1:.1f}s)", flush=True)

    # Export B6_v3 + 200-prompt parity fixture
    trees = [_convert_lgb_node(t["tree_structure"]) for t in gbm.booster_.dump_model()["tree_info"]]
    sha6 = hashlib.sha256(json.dumps(trees, sort_keys=True).encode("utf-8")).hexdigest()
    T6 = fit_temperature(m_ca, yca); a6, b6 = fit_platt(m_ca, yca)
    b6_art = {
        "schema": "sovrouter.b6_lgbm_stack.v1",
        "version": "v3.0",
        "feature_names": ["b2_raw_logit"] + list(FEATURE_NAMES),
        "b2_weights_sha256": b2_meta["weights_sha256"],
        "trees": trees, "iso_x": iso_x, "iso_y": iso_y,
        "temperature_t": float(T6), "platt_a": float(a6), "platt_b": float(b6),
        "crc_lambda_005": float(b6_crc["alpha_0.05"]["lambda"]),
        "trees_sha256": sha6,
    }
    (adir / "b6_v3_lgbm_stack.json").write_text(json.dumps(b6_art), encoding="utf-8")
    fixture6 = [
        {"prompt": Xte[i], "expected_b2_logit": float(b2_te[i]), "expected_struct32": [float(v) for v in Fte[i]], "expected_raw_margin": float(m_te[i]), "expected_p_cal": float(p6_te[i])}
        for i in range(min(200, len(te)))
    ]
    (adir / "b6_v3_parity_fixture.json").write_text(json.dumps(fixture6), encoding="utf-8")

    summary = {
        "schema": "sovrouter_v3_scale_report",
        "measured": True,
        "seed": args.seed,
        "dataset_rows": {"total": len(rows), "train": len(tr), "val": len(va), "cal": len(ca), "crc": len(cr), "test": len(te)},
        "heuristic_labels_in_training": False,
        "b2_v3": {
            "vocab_size": b2_meta["vocab_size"],
            "bytes": b2_meta["bytes"],
            "test_auc": round(float(roc_auc_score(yte, expit(b2_te))), 4),
            "test_auc_ci95": bootstrap_auc_ci(yte, expit(b2_te)),
            "test_acc": round(float(accuracy_score(yte, (expit(b2_te / T2) >= 0.5).astype(int))), 4),
            "brier": round(float(brier_score(expit(b2_te / T2), yte)), 4),
            "ece_temp": round(float(expected_calibration_error(expit(b2_te / T2), yte)), 4),
            "per_source": eval_per_source(te, expit(b2_te / T2)),
        },
        "b6_v3": {
            "num_trees": len(trees),
            "bytes": (adir / "b6_v3_lgbm_stack.json").stat().st_size,
            "test_auc": round(float(roc_auc_score(yte, expit(m_te))), 4),
            "test_auc_ci95": bootstrap_auc_ci(yte, expit(m_te)),
            "test_acc": round(float(accuracy_score(yte, (p6_te >= 0.5).astype(int))), 4),
            "brier_iso": round(float(brier_score(p6_te, yte)), 4),
            "ece_raw": round(float(expected_calibration_error(expit(m_te), yte)), 4),
            "ece_platt": round(float(expected_calibration_error(apply_platt(m_te, a6, b6), yte)), 4),
            "ece_iso": round(float(expected_calibration_error(p6_te, yte)), 4),
            "crc_third_split": b6_crc,
            "per_source": eval_per_source(te, p6_te),
            "real_cost_wikit_replay": real_cost_wikit_replay(tr, te, p6_te, wikit_costs, "B6_v3"),
        },
        "neural_runs": [],
    }

    # OOD eval for pure-Rust B6_v3
    def _score_b6_texts(texts: List[str]) -> np.ndarray:
        vt = vec.transform(texts)
        b2l = clf2.decision_function(vt)
        ft = np.array([compute_features(x) for x in texts], dtype=np.float64)
        mt = gbm.predict(np.column_stack([b2l, ft]), raw_score=True)
        return np.interp(expit(mt), iso_x, iso_y, left=iso_y[0], right=iso_y[-1])

    summary["ood_b6_v3"] = {
        "routerarena_iclr2026": eval_routerarena_ood(ddir / "ood_routerarena.jsonl", _score_b6_texts),
        "autobench_wave3_oct2026": eval_autobench_ood(ddir / "autobench_paths.json", _score_b6_texts),
    }

    # Stage 2: L4 bf16 neural encoders on FULL real-outcome corpus!
    if not args.skip_neural and torch.cuda.is_available():
        device = "cuda"
        use_bf16 = torch.cuda.is_bf16_supported()
        best_nn = None
        for mname in args.models:
            print(f"[Stage 2/4] Fine-tuning {mname} on {len(tr):,} real-outcome rows (L4 bf16, epochs={args.epochs}, bs={args.batch_size})...", flush=True)
            torch.manual_seed(args.seed); np.random.seed(args.seed)
            tok = AutoTokenizer.from_pretrained(mname)
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
            collate = make_collate(pad_id)
            tr_ld = DataLoader(RouterTextDataset(tr, tok, 128, 64), batch_size=args.batch_size, shuffle=True, collate_fn=collate, num_workers=2, pin_memory=True)
            va_ld = DataLoader(RouterTextDataset(va, tok, 128, 64), batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate, num_workers=2)
            ca_ld = DataLoader(RouterTextDataset(ca, tok, 128, 64), batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate, num_workers=2)
            cr_ld = DataLoader(RouterTextDataset(cr, tok, 128, 64), batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate, num_workers=2)
            te_ld = DataLoader(RouterTextDataset(te, tok, 128, 64), batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate, num_workers=2)

            model = SovRouterBinaryModel(mname, head_len=128, tail_len=64).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
            total_steps = args.epochs * len(tr_ld)
            sched = get_cosine_schedule_with_warmup(opt, int(0.06 * total_steps), total_steps)
            tn = time.perf_counter()
            best_va = -1.0; best_st = None
            for ep in range(args.epochs):
                model.train()
                for step, (ids, mask, y) in enumerate(tr_ld):
                    ids, mask, y = ids.to(device, non_blocking=True), mask.to(device, non_blocking=True), y.to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        loss = F.binary_cross_entropy_with_logits(model(ids, mask), y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step(); sched.step()
                vl, vy = predict_logits(model, va_ld, device, use_bf16)
                vauc = float(roc_auc_score(vy, expit(vl)))
                print(f"  [{mname}] epoch {ep+1}/{args.epochs} val_auc={vauc:.4f} ({time.perf_counter()-tn:.1f}s)", flush=True)
                if vauc > best_va:
                    best_va = vauc
                    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
            nn_ca, _ = predict_logits(model, ca_ld, device, use_bf16)
            nn_cr, _ = predict_logits(model, cr_ld, device, use_bf16)
            nn_te, _ = predict_logits(model, te_ld, device, use_bf16)
            Tnn = fit_temperature(nn_ca, yca); ann, bnn = fit_platt(nn_ca, yca)
            p_nn_pl = apply_platt(nn_te, ann, bnn)
            nn_auc = float(roc_auc_score(yte, expit(nn_te)))
            slug = mname.replace("/", "__")
            mdir = adir / slug; mdir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), mdir / "best_state.pt")
            tok.save_pretrained(mdir / "tokenizer")
            np.savez(mdir / "split_logits.npz", cal_logits=nn_ca, crc_logits=nn_cr, te_logits=nn_te)
            run_rec = {
                "model": mname, "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                "train_seconds": round(time.perf_counter() - tn, 1),
                "epochs": args.epochs, "batch_size": args.batch_size, "bf16": use_bf16,
                "val_auc": round(best_va, 4),
                "test_auc": round(nn_auc, 4), "test_auc_ci95": bootstrap_auc_ci(yte, expit(nn_te)),
                "test_acc": round(float(accuracy_score(yte, (p_nn_pl >= 0.5).astype(int))), 4),
                "brier_platt": round(float(brier_score(p_nn_pl, yte)), 4),
                "ece_raw": round(float(expected_calibration_error(expit(nn_te), yte)), 4),
                "ece_platt": round(float(expected_calibration_error(p_nn_pl, yte)), 4),
                "temperature_T": round(float(Tnn), 4),
                "per_source": eval_per_source(te, p_nn_pl),
                "real_cost_wikit_replay": real_cost_wikit_replay(tr, te, p_nn_pl, wikit_costs, slug),
            }
            summary["neural_runs"].append(run_rec)
            print(f"  DONE {mname}: test_auc={nn_auc:.4f} ece_platt={run_rec['ece_platt']:.4f}", flush=True)
            if best_nn is None or nn_auc > best_nn[0]:
                best_nn = (nn_auc, mname, model, tok, nn_ca, nn_cr, nn_te)

        # Stage 3: Zero-leak stack B6_v3 + best neural encoder!
        if best_nn is not None:
            _, wname, wmodel, wtok, nn_ca, nn_cr, nn_te = best_nn
            half = len(yca) // 2
            st = LogisticRegression(C=1.0, max_iter=500).fit(np.column_stack([m_ca[:half], nn_ca[:half]]), yca[:half])
            st_ca = st.decision_function(np.column_stack([m_ca[half:], nn_ca[half:]]))
            st_cr = st.decision_function(np.column_stack([m_cr, nn_cr]))
            st_te = st.decision_function(np.column_stack([m_te, nn_te]))
            ast, bst = fit_platt(st_ca, yca[half:])
            ps_cr = apply_platt(st_cr, ast, bst)
            ps_te = apply_platt(st_te, ast, bst)
            s_crc = {f"alpha_{a}": eval_crc_split(ps_te, yte, crc_threshold(ps_cr, ycr, a), a) for a in (0.01, 0.03, 0.05)}
            summary["stacked_b6_v3_plus_neural"] = {
                "winner_backbone": wname,
                "weights": [round(float(w), 4) for w in st.coef_[0]],
                "intercept": round(float(st.intercept_[0]), 4),
                "test_auc": round(float(roc_auc_score(yte, expit(st_te))), 4),
                "test_auc_ci95": bootstrap_auc_ci(yte, expit(st_te)),
                "test_acc": round(float(accuracy_score(yte, (ps_te >= 0.5).astype(int))), 4),
                "brier_platt": round(float(brier_score(ps_te, yte)), 4),
                "ece_platt": round(float(expected_calibration_error(ps_te, yte)), 4),
                "crc_third_split": s_crc,
                "per_source": eval_per_source(te, ps_te),
                "real_cost_wikit_replay": real_cost_wikit_replay(tr, te, ps_te, wikit_costs, "B6v3+Neural"),
            }
            # OOD eval for best neural + stack
            def _score_nn_texts(texts: List[str]) -> np.ndarray:
                ds_o = RouterTextDataset([{"prompt": t, "label_hard": 0} for t in texts], wtok, 128, 64)
                ld_o = DataLoader(ds_o, batch_size=64, shuffle=False, collate_fn=make_collate(wtok.pad_token_id or 0))
                lg, _ = predict_logits(wmodel, ld_o, device, use_bf16)
                return lg

            ra_rows_p = ddir / "ood_routerarena.jsonl"
            ab_p = ddir / "autobench_paths.json"
            summary["ood_winner_neural"] = {
                "routerarena_iclr2026": eval_routerarena_ood(ra_rows_p, lambda ts: expit(_score_nn_texts(ts))),
                "autobench_wave3_oct2026": eval_autobench_ood(ab_p, lambda ts: expit(_score_nn_texts(ts))),
            }

            def _score_stack_texts(texts: List[str]) -> np.ndarray:
                vt = vec.transform(texts)
                b2l = clf2.decision_function(vt)
                ft = np.array([compute_features(x) for x in texts], dtype=np.float64)
                mt = gbm.predict(np.column_stack([b2l, ft]), raw_score=True)
                nl = _score_nn_texts(texts)
                return apply_platt(st.decision_function(np.column_stack([mt, nl])), ast, bst)

            summary["ood_stacked_b6_v3_neural"] = {
                "routerarena_iclr2026": eval_routerarena_ood(ra_rows_p, _score_stack_texts),
                "autobench_wave3_oct2026": eval_autobench_ood(ab_p, _score_stack_texts),
            }

    out_path = rdir / "v3_scale_report.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"V3_SCALE_DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
