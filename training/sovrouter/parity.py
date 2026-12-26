"""Real numerical parity metrics for PyTorch <-> ONNX (FP32 / QDQ / dynamic INT8) <-> Rust."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def compute_parity_metrics(ref: np.ndarray, cand: np.ndarray, *, tol: float = 5e-3) -> dict:
    a = np.asarray(ref, dtype=np.float64).ravel()
    b = np.asarray(cand, dtype=np.float64).ravel()
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"Shape mismatch or empty arrays: {a.shape} vs {b.shape}")
    max_abs = float(np.max(np.abs(a - b)))
    mean_abs = float(np.mean(np.abs(a - b)))
    r = float(np.corrcoef(a, b)[0, 1]) if (np.std(a) > 0 and np.std(b) > 0) else 1.0 if max_abs <= tol else 0.0
    top1 = float(np.mean((a >= 0.0) == (b >= 0.0)))
    return {
        "n": int(a.size),
        "max_abs_diff": round(max_abs, 6),
        "mean_abs_diff": round(mean_abs, 6),
        "pearson_r": round(r, 6),
        "top1_agree": round(top1, 4),
        "pass": bool(max_abs <= tol and r >= 0.99 and top1 >= 0.98),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", type=str, required=True)
    ap.add_argument("--tol", type=float, default=1e-5)
    args = ap.parse_args()
    data = json.loads(Path(args.fixture).read_text(encoding="utf-8"))
    ref = np.array([row["ref"] for row in data], dtype=np.float64)
    cand = np.array([row["cand"] for row in data], dtype=np.float64)
    print(json.dumps(compute_parity_metrics(ref, cand, tol=args.tol), indent=2))


if __name__ == "__main__":
    main()
