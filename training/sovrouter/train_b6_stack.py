"""Train & export reproducible B6_lgbm_oof_b2_struct32 (OOF B2 logit + 32 struct features -> LightGBM + PAVA Isotonic + CRC)."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from training.sovrouter.calibration import (
    apply_platt,
    brier_score,
    crc_threshold,
    eval_crc_split,
    expected_calibration_error,
    fit_platt,
    fit_temperature,
    safe_logit,
)
from training.sovrouter.data_loader import load_splits_jsonl
from training.sovrouter.features import FEATURE_NAMES, compute_features
from training.sovrouter.replay_autobench import replay_wikit_matrix

SEED = 1337


def bootstrap_auc_ci(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 1000, seed: int = SEED) -> List[float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        vals.append(roc_auc_score(yt, y_prob[idx]))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def fit_pava_knots(scores: np.ndarray, labels: np.ndarray) -> Tuple[List[float], List[float]]:
    x = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    order = np.argsort(x)
    x_s, y_s = x[order], y[order]
    blocks: List[List[float]] = []
    for xi, yi in zip(x_s, y_s):
        blocks.append([float(yi), 1.0, float(xi)])
        while len(blocks) >= 2:
            m1 = blocks[-2][0] / blocks[-2][1]
            m2 = blocks[-1][0] / blocks[-1][1]
            if m1 > m2:
                b2 = blocks.pop()
                blocks[-1][0] += b2[0]
                blocks[-1][1] += b2[1]
                blocks[-1][2] = b2[2]
            else:
                break
    # Ensure strictly increasing xs for deterministic piecewise linear interp in Rust
    xs: List[float] = []
    ys: List[float] = []
    for s_y, cnt, xmax in blocks:
        val = float(s_y / cnt)
        if xs and xmax <= xs[-1]:
            ys[-1] = val
        else:
            xs.append(float(xmax))
            ys.append(val)
    return xs, ys


def _convert_lgb_node(node: dict) -> dict:
    if "leaf_value" in node:
        return {"leaf": float(node["leaf_value"])}
    return {
        "feature": int(node["split_feature"]),
        "threshold": float(node["threshold"]),
        "left": _convert_lgb_node(node["left_child"]),
        "right": _convert_lgb_node(node["right_child"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-jsonl", type=str, required=True)
    ap.add_argument("--replay-matrix", type=str, required=True)
    ap.add_argument("--b2-in", type=str, required=True)
    ap.add_argument("--out-model", type=str, default="artifacts/models/b6_lgbm_stack.json")
    ap.add_argument("--out-fixture", type=str, default="artifacts/models/b6_parity_fixture.json")
    ap.add_argument("--out-report", type=str, default="experiments/reports/b6_stack_report.json")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    rows = load_splits_jsonl(Path(args.splits_jsonl))
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    cal = [r for r in rows if r["split"] == "cal"]
    crc = [r for r in rows if r["split"] == "crc"]
    te = [r for r in rows if r["split"] == "test"]

    def ex(rs: List[dict]):
        return (
            [r["prompt"] for r in rs],
            np.array([int(r["label_hard"]) for r in rs], dtype=np.int64),
            np.array([bool(r.get("has_real_per_model_matrix")) for r in rs]),
            np.array([r["template_group"] for r in rs]),
        )

    Xtr, ytr, _wtr, gtr = ex(tr)
    Xva, yva, _wva, _ = ex(va)
    Xcal, ycal, wcal, _ = ex(cal)
    Xcrc, ycrc, wcrc, _ = ex(crc)
    Xte, yte, wte, _ = ex(te)

    # Re-fit identical B2 vectorizer + GroupKFold(5) OOF logits (zero in-sample leakage!)
    vec = TfidfVectorizer(max_features=12000, ngram_range=(1, 2), sublinear_tf=True, lowercase=True, norm="l2", dtype=np.float32)
    Vtr = vec.fit_transform(Xtr)
    Vva = vec.transform(Xva)
    Vcal = vec.transform(Xcal)
    Vcrc = vec.transform(Xcrc)
    Vte = vec.transform(Xte)
    clf2 = LogisticRegression(max_iter=1000, C=2.0, random_state=args.seed).fit(Vtr, ytr)

    oof_b2 = np.zeros(len(tr), dtype=np.float64)
    gkf = GroupKFold(n_splits=5)
    for i_tr, i_ho in gkf.split(Xtr, ytr, gtr):
        c = LogisticRegression(max_iter=500, C=2.0, random_state=args.seed).fit(Vtr[i_tr], ytr[i_tr])
        oof_b2[i_ho] = c.decision_function(Vtr[i_ho])

    Ftr = np.array([compute_features(x) for x in Xtr], dtype=np.float64)
    Fva = np.array([compute_features(x) for x in Xva], dtype=np.float64)
    Fcal = np.array([compute_features(x) for x in Xcal], dtype=np.float64)
    Fcrc = np.array([compute_features(x) for x in Xcrc], dtype=np.float64)
    Fte = np.array([compute_features(x) for x in Xte], dtype=np.float64)

    S_tr = np.column_stack([oof_b2, Ftr])
    S_va = np.column_stack([clf2.decision_function(Vva), Fva])
    S_cal = np.column_stack([clf2.decision_function(Vcal), Fcal])
    S_crc = np.column_stack([clf2.decision_function(Vcrc), Fcrc])
    S_te = np.column_stack([clf2.decision_function(Vte), Fte])

    gbm = lgb.LGBMClassifier(
        n_estimators=220,
        learning_rate=0.04,
        num_leaves=15,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        random_state=args.seed,
        verbose=-1,
    )
    gbm.fit(S_tr, ytr, eval_set=[(S_va, yva)], callbacks=[lgb.early_stopping(25, verbose=False)])

    # Raw margin logits from LightGBM directly (exact sum of trees)
    m_cal = gbm.predict(S_cal, raw_score=True)
    m_crc = gbm.predict(S_crc, raw_score=True)
    t0 = time.perf_counter()
    m_te = gbm.predict(S_te, raw_score=True)
    lgb_ms = (time.perf_counter() - t0) * 1000.0 / len(te)

    p_raw_cal = expit(m_cal)
    p_raw_crc = expit(m_crc)
    p_raw_te = expit(m_te)

    T = fit_temperature(m_cal, ycal)
    p_temp_te = expit(m_te / T)
    a, b = fit_platt(m_cal, ycal)
    p_platt_te = apply_platt(m_te, a, b)

    iso_x, iso_y = fit_pava_knots(p_raw_cal, ycal)
    p_iso_crc = np.interp(p_raw_crc, iso_x, iso_y, left=iso_y[0], right=iso_y[-1])
    p_iso_te = np.interp(p_raw_te, iso_x, iso_y, left=iso_y[0], right=iso_y[-1])

    crc_out = {}
    for alpha in (0.01, 0.03, 0.05):
        lam = crc_threshold(p_iso_crc, ycrc, alpha)
        crc_out[f"alpha_{alpha}"] = eval_crc_split(p_iso_te, yte, lam, alpha)

    # Wikit real-outcome-only metrics & replay vs Always-Tier2
    wikit_auc = round(float(roc_auc_score(yte[wte], p_raw_te[wte])), 4)
    wikit_ci = bootstrap_auc_ci(yte[wte], p_raw_te[wte])
    wikit_ece_iso = round(float(expected_calibration_error(p_iso_te[wte], yte[wte])), 4)

    replay_rows = [json.loads(ln) for ln in Path(args.replay_matrix).read_text(encoding="utf-8").splitlines() if ln.strip()]
    real_mask = [bool(r.get("has_real_per_model_matrix")) for r in replay_rows]
    real_rows = [r for r, m in zip(replay_rows, real_mask) if m]
    real_probs = p_iso_te[np.array(real_mask)] if len(replay_rows) == len(p_iso_te) else np.array([])
    wikit_replay = replay_wikit_matrix(real_rows, real_probs, lambdas=[0.20, 0.25, 0.30, 0.35, 0.45, 0.55, 0.65, 0.75]) if len(real_rows) == len(real_probs) else {"measured": False}
    all_replay = replay_wikit_matrix(replay_rows, p_iso_te, lambdas=[0.20, 0.25, 0.30, 0.35, 0.45, 0.55, 0.65, 0.75]) if len(replay_rows) == len(p_iso_te) else {"measured": False}

    # Export pure-Rust JSON tree artifact (reuses verified b2_tfidf_logreg.json SHA-256!)
    b2_art = json.loads(Path(args.b2_in).read_text(encoding="utf-8"))
    dump = gbm.booster_.dump_model()
    trees = [_convert_lgb_node(t["tree_structure"]) for t in dump["tree_info"]]
    artifact = {
        "schema": "sovrouter.b6_lgbm_stack.v1",
        "version": "v2.1",
        "feature_names": ["b2_raw_logit"] + list(FEATURE_NAMES),
        "b2_weights_sha256": b2_art.get("weights_sha256", ""),
        "trees": trees,
        "iso_x": iso_x,
        "iso_y": iso_y,
        "temperature_t": float(T),
        "platt_a": float(a),
        "platt_b": float(b),
        "crc_lambda_005": float(crc_out["alpha_0.05"]["lambda"]),
    }
    blob = json.dumps(artifact)
    sha = hashlib.sha256(json.dumps(trees, sort_keys=True).encode("utf-8")).hexdigest()
    artifact["trees_sha256"] = sha
    Path(args.out_model).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_model).write_text(json.dumps(artifact), encoding="utf-8")

    # Export 200-prompt parity fixture (includes exact struct32 + raw_margin + p_iso)
    fixture = []
    b2_te_logits = clf2.decision_function(Vte)
    for i in range(min(200, len(te))):
        fixture.append({
            "prompt": Xte[i],
            "expected_b2_logit": float(b2_te_logits[i]),
            "expected_struct32": [float(v) for v in Fte[i]],
            "expected_raw_margin": float(m_te[i]),
            "expected_p_cal": float(p_iso_te[i]),
        })
    Path(args.out_fixture).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_fixture).write_text(json.dumps(fixture, indent=2), encoding="utf-8")

    report = {
        "schema": "b6_stack_report_v2",
        "measured": True,
        "seed": args.seed,
        "num_trees": len(trees),
        "model_bytes": Path(args.out_model).stat().st_size,
        "trees_sha256": sha,
        "b2_weights_sha256": b2_art.get("weights_sha256", ""),
        "iso_knots": len(iso_x),
        "test_rows": len(te),
        "wikit_rows": int(np.sum(wte)),
        "test_auc": round(float(roc_auc_score(yte, p_raw_te)), 4),
        "test_auc_ci95": bootstrap_auc_ci(yte, p_raw_te),
        "test_auc_calibrated_iso": round(float(roc_auc_score(yte, p_iso_te)), 4),
        "test_acc_iso": round(float(accuracy_score(yte, (p_iso_te >= 0.5).astype(int))), 4),
        "brier_raw": round(float(brier_score(p_raw_te, yte)), 4),
        "brier_temp": round(float(brier_score(p_temp_te, yte)), 4),
        "brier_platt": round(float(brier_score(p_platt_te, yte)), 4),
        "brier_iso": round(float(brier_score(p_iso_te, yte)), 4),
        "ece_raw": round(float(expected_calibration_error(p_raw_te, yte)), 4),
        "ece_temp": round(float(expected_calibration_error(p_temp_te, yte)), 4),
        "ece_platt": round(float(expected_calibration_error(p_platt_te, yte)), 4),
        "ece_iso": round(float(expected_calibration_error(p_iso_te, yte)), 4),
        "wikit_auc": wikit_auc,
        "wikit_auc_ci95": wikit_ci,
        "wikit_ece_iso": wikit_ece_iso,
        "crc_third_split": crc_out,
        "python_lgb_ms_per_query": round(lgb_ms, 6),
        "wikit_replay": wikit_replay,
        "all_test_proxy_replay": all_replay,
    }
    Path(args.out_report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
