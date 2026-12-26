"""Real disjoint calibration (Temp vs Platt vs PAVA Isotonic) & third-split Clopper-Pearson CRC CLI."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from training.sovrouter.calibration import (
    apply_platt,
    brier_score,
    crc_threshold,
    eval_crc_split,
    expected_calibration_error,
    fit_platt,
    fit_temperature,
    isotonic_fit_predict,
    reliability_bins,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits-npz", type=str, required=True)
    ap.add_argument("--alphas", type=str, default="0.01,0.03,0.05")
    ap.add_argument("--out", type=str, default="experiments/reports/stage4_calibration.json")
    args = ap.parse_args()

    npz = np.load(args.logits_npz)
    cal_z, cal_y = npz["cal_logits"], npz["cal_y"].astype(np.int64)
    crc_z, crc_y = npz["crc_logits"], npz["crc_y"].astype(np.int64)
    te_z, te_y = npz["te_logits"], npz["te_y"].astype(np.int64)

    p_raw = expit(te_z)
    t_opt = fit_temperature(cal_z, cal_y)
    p_temp = expit(te_z / max(t_opt, 1e-6))

    a_platt, b_platt = fit_platt(cal_z, cal_y)
    p_platt = apply_platt(te_z, a_platt, b_platt)

    p_iso = isotonic_fit_predict(expit(cal_z), cal_y, p_raw)

    methods = {
        "raw": {"ece": round(expected_calibration_error(p_raw, te_y), 4), "brier": round(brier_score(p_raw, te_y), 4)},
        "temperature": {
            "T": round(t_opt, 4),
            "ece": round(expected_calibration_error(p_temp, te_y), 4),
            "brier": round(brier_score(p_temp, te_y), 4),
        },
        "platt": {
            "a": round(a_platt, 4),
            "b": round(b_platt, 4),
            "ece": round(expected_calibration_error(p_platt, te_y), 4),
            "brier": round(brier_score(p_platt, te_y), 4),
        },
        "isotonic_pava": {
            "ece": round(expected_calibration_error(p_iso, te_y), 4),
            "brier": round(brier_score(p_iso, te_y), 4),
        },
    }
    best_method = min(("temperature", "platt", "isotonic_pava"), key=lambda k: methods[k]["ece"])
    best_cal_probs = (
        expit(cal_z / max(t_opt, 1e-6))
        if best_method == "temperature"
        else apply_platt(cal_z, a_platt, b_platt)
        if best_method == "platt"
        else isotonic_fit_predict(expit(cal_z), cal_y, expit(cal_z))
    )
    best_crc_probs = (
        expit(crc_z / max(t_opt, 1e-6))
        if best_method == "temperature"
        else apply_platt(crc_z, a_platt, b_platt)
        if best_method == "platt"
        else isotonic_fit_predict(expit(cal_z), cal_y, expit(crc_z))
    )
    best_te_probs = {"temperature": p_temp, "platt": p_platt, "isotonic_pava": p_iso}[best_method]

    crc_out = {}
    for a_str in args.alphas.split(","):
        alpha = float(a_str.strip())
        lam = crc_threshold(best_cal_probs, cal_y, alpha)
        crc_out[str(alpha)] = eval_crc_split(best_crc_probs, crc_y, lam, alpha)

    report = {
        "schema": "stage4_calibration_v2",
        "measured": True,
        "methods": methods,
        "best_method": best_method,
        "test_ece_raw": methods["raw"]["ece"],
        "test_ece_best": methods[best_method]["ece"],
        "k2_ece_pass_le_003": bool(methods[best_method]["ece"] <= 0.03),
        "reliability_bins_raw": reliability_bins(p_raw, te_y),
        "reliability_bins_best": reliability_bins(best_te_probs, te_y),
        "crc_third_split": crc_out,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
