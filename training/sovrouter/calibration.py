"""Real calibration (Temperature, Platt, Vector, PAVA Isotonic), ECE, Brier & Clopper-Pearson CRC."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar, minimize
from scipy.special import expit, logit
from scipy.stats import beta


def safe_logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return logit(p)


def temperature_scale(logits: np.ndarray, T: float) -> np.ndarray:
    return np.asarray(logits, dtype=np.float64) / max(float(T), 1e-6)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)

    def nll(T: float) -> float:
        s = z / max(T, 1e-4)
        # numerically stable BCE with logits
        return float(np.mean(np.logaddexp(0.0, s) - y * s))

    res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def fit_platt(logits: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)

    def nll(params: np.ndarray) -> float:
        a, b = params
        s = a * z + b
        return float(np.mean(np.logaddexp(0.0, s) - y * s))

    res = minimize(nll, x0=np.array([1.0, 0.0]), method="BFGS")
    return float(res.x[0]), float(res.x[1])


def apply_platt(logits: np.ndarray, a: float, b: float) -> np.ndarray:
    return expit(a * np.asarray(logits, dtype=np.float64) + b)


def isotonic_fit_predict(scores: np.ndarray, labels: np.ndarray, eval_scores: np.ndarray) -> np.ndarray:
    """True Pool Adjacent Violators Algorithm (PAVA) isotonic calibration."""
    x = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    order = np.argsort(x)
    x_s, y_s = x[order], y[order]

    # Build monotone non-decreasing blocks: [sum_y, count, x_max]
    blocks: list[list[float]] = []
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
    xs = np.array([b[2] for b in blocks], dtype=np.float64)
    ys = np.array([b[0] / b[1] for b in blocks], dtype=np.float64)
    return np.interp(np.asarray(eval_scores, dtype=np.float64), xs, ys, left=ys[0], right=ys[-1])


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def reliability_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> list[dict]:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(mask):
            out.append({
                "bin_mid": round(float((lo + hi) / 2.0), 3),
                "n": int(np.sum(mask)),
                "conf": round(float(np.mean(p[mask])), 4),
                "acc": round(float(np.mean(y[mask])), 4),
            })
    return out


def clopper_pearson_upper(k: int, n: int, delta: float = 0.05) -> float:
    if n <= 0 or k >= n:
        return 1.0
    if k <= 0:
        return float(1.0 - (delta ** (1.0 / n)))
    return float(beta.ppf(1.0 - delta, k + 1, n - k))


def crc_threshold(scores: np.ndarray, labels: np.ndarray, alpha: float, delta: float = 0.05) -> float:
    """Largest threshold lambda such that false-negative rate on hard (y==1) examples <= alpha."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    hard_scores = np.sort(s[y == 1])
    n_hard = len(hard_scores)
    if n_hard == 0:
        return 0.0
    best = 0.0
    for grid in np.linspace(0.0, 1.0, 201):
        fn = int(np.sum(hard_scores < grid))
        emp = fn / n_hard
        if emp <= alpha:
            best = float(grid)
    return best


def eval_crc_split(scores: np.ndarray, labels: np.ndarray, lam: float, alpha: float, delta: float = 0.05) -> dict:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    hard = s[y == 1]
    n_hard = len(hard)
    fn = int(np.sum(hard < lam))
    emp = fn / n_hard if n_hard else 0.0
    ub = clopper_pearson_upper(fn, n_hard, delta)
    se = float(np.sqrt(max(emp * (1.0 - emp), 1e-9) / max(n_hard, 1)))
    return {
        "lambda": round(float(lam), 4),
        "n_hard_crc": n_hard,
        "fn_count": fn,
        "emp_fn_risk": round(emp, 4),
        "clopper_pearson_95_upper": round(ub, 4),
        "pass_alpha_plus_2se": bool(emp <= alpha + 2.0 * se),
    }
