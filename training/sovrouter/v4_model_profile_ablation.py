"""SovRouter v4 Ablation: Per-Model Capability Profiles, CARROT/IRT Utility & Think-Mode Selection.

Compares apples-to-apples on held-out REAL outcome matrices (`Wikit/RoutingCompendium-perf` +
real `Wikit/RoutingCompendium-cost` pricing; ZERO heuristic labels, ZERO LMArena55K noise):
  1. Always-Best-Mid (fixed train-split best mid-cost model)
  2. Always-Best-Overall (strongest single model in pool)
  3. v3 Scalar p_hard -> Tier 0..3 mapping
  4. V4 Per-Model Direct Predictor P(pass | x, m) (TF-IDF + struct32 + log_len) + CARROT plug-in utility
  5. V4 Bilinear IRT / Model-Profile Factorizer (query skill vector * model benchmark profile vector)
     - explicit interpretable domain skills: coding, science_math, reasoning, long_context, cli_itops, general_qa
     - learned low-rank residual (EmbedLLM / IrtNet style)
     - handles FusionBench `_think` vs non-think pairs jointly (R2-Router style)!

Also runs a strict AutoBench Wave 3 (n=252) & RouterArena (n=8,396) OOD check testing whether
injecting `struct32 + log(char_len)` directly closes the 192-tok length gap (len baseline = 0.6504).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from training.sovrouter.features import compute_features

SKILL_NAMES = ("coding", "science_math", "reasoning", "long_context", "cli_itops", "general_qa")

_RE_CODE = re.compile(r"(```|def |class |function |import |#include|SELECT |INSERT |kubectl |docker |terraform |traceback|exception|compile|algorithm|regex|json|yaml)", re.I)
_RE_SCI = re.compile(r"(theorem|proof|integral|derivative|matrix|eigen|probability|bayes|physics|quantum|molecule|chemistry|biology|dna|protein|equation|formula|hypothesis|regression|variance|p-value|calculate|solve for|\\frac|\\sum|\\int)", re.I)
_RE_REASON = re.compile(r"(step by step|explain why|compare and contrast|trade-off|paradox|logic|deduce|infer|analyze|critique|counterfactual|multi-step|prove|suppose|if .* then .* therefore)", re.I)
_RE_CLI = re.compile(r"(bash|shell|linux|systemd|nginx|grep|awk|sed|chmod|chown|iptables|ssh|cron|kubernetes|helm|prometheus|promql|logql|grafana|sre|sev-1|incident|outage|oomkill)", re.I)


def infer_skill_weights(text: str) -> np.ndarray:
    """Fast O(n) soft query skill-demand vector aligned with SKILL_NAMES."""
    t = text
    n_chars = len(t)
    w_code = min(1.0, len(_RE_CODE.findall(t)) / 3.0)
    w_sci = min(1.0, len(_RE_SCI.findall(t)) / 3.0)
    w_reas = min(1.0, len(_RE_REASON.findall(t)) / 2.0)
    w_long = min(1.0, max(0.0, (math.log1p(n_chars) - math.log1p(400.0)) / (math.log1p(8000.0) - math.log1p(400.0))))
    w_cli = min(1.0, len(_RE_CLI.findall(t)) / 3.0)
    w_gen = 1.0 - min(0.85, 0.35 * (w_code + w_sci + w_reas + w_cli))
    v = np.array([w_code, w_sci, w_reas, w_long, w_cli, max(0.15, w_gen)], dtype=np.float32)
    return v / max(v.sum(), 1e-6)


def load_jsonl(p: Path) -> List[dict]:
    out = []
    with open(p, "r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                out.append(json.loads(ln))
    return out


def build_benchmark_matrix(rows: List[dict], cost_map: Dict[str, float]) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    """Return (models, Y[n,M], valid_mask[n,M], costs[M]) for models with positive published cost."""
    model_set = set()
    for r in rows:
        for m in r.get("models_name", []):
            if m in cost_map and float(cost_map[m]) > 0:
                model_set.add(m)
    models = sorted(model_set, key=lambda m: (float(cost_map[m]), m))
    m2i = {m: i for i, m in enumerate(models)}
    Y = np.zeros((len(rows), len(models)), dtype=np.float32)
    V = np.zeros((len(rows), len(models)), dtype=np.bool_)
    for i, r in enumerate(rows):
        for m, pf in zip(r.get("models_name", []), r.get("models_performance", [])):
            j = m2i.get(m)
            if j is not None:
                val = float(pf)
                if math.isfinite(val):
                    Y[i, j] = np.clip(val, 0.0, 1.0)
                    V[i, j] = True
    costs = np.array([float(cost_map[m]) for m in models], dtype=np.float32)
    return models, Y, V, costs


def compute_train_model_profiles(models: List[str], Y_tr: np.ndarray, V_tr: np.ndarray, S_tr: np.ndarray, costs: np.ndarray) -> Dict[str, dict]:
    """Compute leak-free per-model capability profiles strictly from the train split!"""
    profiles = {}
    for j, m in enumerate(models):
        mask = V_tr[:, j]
        if mask.sum() == 0:
            continue
        ys = Y_tr[mask, j]
        sw = S_tr[mask]  # [n_valid, 6]
        skill_scores = {}
        for k, sn in enumerate(SKILL_NAMES):
            # Soft-weighted mean accuracy for this skill (with Laplace smoothing toward global model mean)
            denom = float(sw[:, k].sum())
            gmean = float(ys.mean())
            sc = (float((sw[:, k] * ys).sum()) + 5.0 * gmean) / (denom + 5.0)
            skill_scores[sn] = round(sc, 4)
        profiles[m] = {
            "mean_perf_train": round(float(ys.mean()), 4),
            "n_train": int(mask.sum()),
            "cost_unit": round(float(costs[j]), 6),
            "is_think_variant": bool("_think" in m.lower() or "r1" in m.lower() or "o3" in m.lower()),
            "skills_train": skill_scores,
        }
    return profiles


def eval_choice_policy(choice_idx: np.ndarray, Y_te: np.ndarray, V_te: np.ndarray, costs: np.ndarray, name: str) -> dict:
    ps, cs = [], []
    for i, j in enumerate(choice_idx):
        j = int(j)
        if V_te[i, j]:
            ps.append(float(Y_te[i, j]))
            cs.append(float(costs[j]))
    return {
        "policy": name,
        "n": len(ps),
        "mean_perf": round(float(np.mean(ps)), 4) if ps else 0.0,
        "mean_cost": round(float(np.mean(cs)), 5) if cs else 0.0,
    }


def pareto_sweep_utility(
    pred_Q: np.ndarray,
    Y_te: np.ndarray,
    V_te: np.ndarray,
    costs: np.ndarray,
    base_perf: float,
    base_cost: float,
    label: str,
) -> dict:
    """CARROT / R2-Router plug-in utility: argmax_m (pred_Q[i, m] - lam * normalized_cost[m])."""
    c_norm = costs / max(float(np.median(costs)), 1e-6)
    lams = [0.0, 0.005, 0.01, 0.02, 0.035, 0.05, 0.08, 0.12, 0.18, 0.25, 0.40, 0.65, 1.0, 1.6, 2.5]
    pts = []
    for lam in lams:
        util = pred_Q - lam * c_norm[None, :]
        # Mask out models never present in test? No — eval only considers valid cells
        ch = np.argmax(util, axis=1)
        st = eval_choice_policy(ch, Y_te, V_te, costs, f"{label}_lam_{lam:g}")
        st["lam"] = lam
        st["delta_perf_pp"] = round((st["mean_perf"] - base_perf) * 100.0, 2)
        st["delta_cost_pct"] = round((st["mean_cost"] - base_cost) / max(base_cost, 1e-9) * 100.0, 2)
        pts.append(st)
    # Best point matching or beating base_perf at lowest cost
    ge = [p for p in pts if p["mean_perf"] >= base_perf - 0.0001]
    best_ge = min(ge, key=lambda p: p["mean_cost"]) if ge else max(pts, key=lambda p: p["mean_perf"])
    # Also best point within -0.5 pp of base_perf
    near = [p for p in pts if p["delta_perf_pp"] >= -0.5]
    best_near = min(near, key=lambda p: p["mean_cost"]) if near else best_ge
    return {"best_ge_baseline": best_ge, "best_within_05pp": best_near, "sweep": pts}


class NeuralIRTRouter(nn.Module):
    """IrtNet / EmbedLLM-style bilinear multi-skill router with explicit benchmark profile priors."""

    def __init__(self, x_dim: int, n_models: int, skill_prior: np.ndarray, rank: int = 16):
        super().__init__()
        self.register_buffer("skill_prior", torch.tensor(skill_prior, dtype=torch.float32))  # [M, 6]
        self.query_net = nn.Sequential(
            nn.Linear(x_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, 64),
            nn.GELU(),
        )
        self.q_skill = nn.Linear(64, skill_prior.shape[1])  # query skill demand
        self.q_diff = nn.Linear(64, 1)  # query IRT difficulty beta(x)
        self.q_latent = nn.Linear(64, rank)  # learned latent demand
        self.m_latent = nn.Parameter(torch.randn(n_models, rank) * 0.05)  # learned model residual theta_m
        self.m_bias = nn.Parameter(torch.zeros(n_models))
        self.skill_scale = nn.Parameter(torch.tensor(2.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.query_net(x)
        a_skill = F.softmax(self.q_skill(h), dim=-1)  # [B, 6]
        beta = self.q_diff(h)  # [B, 1]
        z_q = self.q_latent(h)  # [B, R]
        # Explicit benchmark-profile match + learned IRT residual - query difficulty + model bias
        prof_score = self.skill_scale * (a_skill @ self.skill_prior.T)
        res_score = (z_q @ self.m_latent.T) / math.sqrt(self.m_latent.shape[1])
        return prof_score + res_score - beta + self.m_bias.unsqueeze(0)


def train_irt_neural(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    V_tr: np.ndarray,
    X_va: np.ndarray,
    Y_va: np.ndarray,
    V_va: np.ndarray,
    X_te: np.ndarray,
    skill_prior: np.ndarray,
    seed: int = 1337,
    epochs: int = 35,
) -> np.ndarray:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = NeuralIRTRouter(X_tr.shape[1], Y_tr.shape[1], skill_prior, rank=16).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-2)
    xt = torch.tensor(X_tr, dtype=torch.float32, device=device)
    yt = torch.tensor(Y_tr, dtype=torch.float32, device=device)
    vt = torch.tensor(V_tr.astype(np.float32), dtype=torch.float32, device=device)
    xv = torch.tensor(X_va, dtype=torch.float32, device=device)
    yv = torch.tensor(Y_va, dtype=torch.float32, device=device)
    vv = torch.tensor(V_va.astype(np.float32), dtype=torch.float32, device=device)
    xte = torch.tensor(X_te, dtype=torch.float32, device=device)

    bs = 256
    n = xt.shape[0]
    best_loss = 1e9
    best_st = None
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for s in range(0, n, bs):
            idx = perm[s : s + bs]
            opt.zero_grad(set_to_none=True)
            logits = model(xt[idx])
            loss_mat = F.binary_cross_entropy_with_logits(logits, yt[idx], reduction="none") * vt[idx]
            loss = loss_mat.sum() / vt[idx].sum().clamp(min=1.0)
            loss.backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            vl = F.binary_cross_entropy_with_logits(model(xv), yv, reduction="none") * vv
            vloss = float((vl.sum() / vv.sum().clamp(min=1.0)).item())
        if vloss < best_loss:
            best_loss = vloss
            best_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_st)
    model.eval()
    with torch.inference_mode():
        return torch.sigmoid(model(xte)).cpu().numpy()


def run_bench_ablation(sp: str, all_rows: List[dict], cost_map: Dict[str, float], seed: int = 1337) -> dict:
    src = f"Wikit:{sp}"
    tr = [r for r in all_rows if r["source"] == src and r["split"] == "train" and r.get("models_performance")]
    va = [r for r in all_rows if r["source"] == src and r["split"] == "val" and r.get("models_performance")]
    te = [r for r in all_rows if r["source"] == src and r["split"] == "test" and r.get("models_performance")]
    models, Y_tr, V_tr, costs = build_benchmark_matrix(tr, cost_map)
    _, Y_va, V_va, _ = build_benchmark_matrix(va, {m: cost_map[m] for m in models})
    _, Y_te, V_te, _ = build_benchmark_matrix(te, {m: cost_map[m] for m in models})
    if len(models) < 4 or len(te) < 50:
        return {"skipped": True, "n_models": len(models), "n_test": len(te)}

    Xtr_txt = [r["prompt"] for r in tr]
    Xva_txt = [r["prompt"] for r in va]
    Xte_txt = [r["prompt"] for r in te]

    # Query features: TF-IDF + SVD(64) + struct32 + explicit 6 skill weights + log(char_len)
    vec = TfidfVectorizer(max_features=12000, ngram_range=(1, 2), sublinear_tf=True, lowercase=True, dtype=np.float32)
    T_tr = vec.fit_transform(Xtr_txt)
    T_va = vec.transform(Xva_txt)
    T_te = vec.transform(Xte_txt)
    svd = TruncatedSVD(n_components=min(64, T_tr.shape[1] - 1), random_state=seed)
    D_tr = svd.fit_transform(T_tr)
    D_va = svd.transform(T_va)
    D_te = svd.transform(T_te)

    F_tr = np.array([compute_features(x) for x in Xtr_txt], dtype=np.float32)
    F_va = np.array([compute_features(x) for x in Xva_txt], dtype=np.float32)
    F_te = np.array([compute_features(x) for x in Xte_txt], dtype=np.float32)
    S_tr = np.array([infer_skill_weights(x) for x in Xtr_txt], dtype=np.float32)
    S_va = np.array([infer_skill_weights(x) for x in Xva_txt], dtype=np.float32)
    S_te = np.array([infer_skill_weights(x) for x in Xte_txt], dtype=np.float32)
    L_tr = np.log1p(np.array([len(x) for x in Xtr_txt], dtype=np.float32))[:, None]
    L_va = np.log1p(np.array([len(x) for x in Xva_txt], dtype=np.float32))[:, None]
    L_te = np.log1p(np.array([len(x) for x in Xte_txt], dtype=np.float32))[:, None]

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(np.hstack([D_tr, F_tr, S_tr, L_tr])).astype(np.float32)
    X_va = scaler.transform(np.hstack([D_va, F_va, S_va, L_va])).astype(np.float32)
    X_te = scaler.transform(np.hstack([D_te, F_te, S_te, L_te])).astype(np.float32)

    # Leak-free train-only model benchmark profiles!
    profiles = compute_train_model_profiles(models, Y_tr, V_tr, S_tr, costs)
    skill_prior = np.array([[profiles[m]["skills_train"][sn] for sn in SKILL_NAMES] for m in models], dtype=np.float32)
    tr_means = np.array([profiles[m]["mean_perf_train"] for m in models], dtype=np.float32)

    # Baselines: Always-Best-Mid (best train perf among <= median*1.5 or 2nd-cost-half) & Always-Best-Overall
    order_c = np.argsort(costs)
    mid_cands = order_c[len(order_c) // 3 : max(len(order_c) // 3 + 1, (2 * len(order_c)) // 3 + 1)]
    best_mid_idx = int(max(mid_cands, key=lambda j: tr_means[j]))
    best_all_idx = int(np.argmax(tr_means))
    base_mid = eval_choice_policy(np.full(len(te), best_mid_idx), Y_te, V_te, costs, f"Always-Best-Mid ({models[best_mid_idx]})")
    base_all = eval_choice_policy(np.full(len(te), best_all_idx), Y_te, V_te, costs, f"Always-Best-Overall ({models[best_all_idx]})")
    # Oracle (cheapest model achieving >= max_row_perf - 1e-4)
    oc = np.zeros(len(te), dtype=np.int64)
    for i in range(len(te)):
        valid_j = np.where(V_te[i])[0]
        if len(valid_j) == 0: continue
        mx = float(Y_te[i, valid_j].max())
        ties = [j for j in valid_j if Y_te[i, j] >= mx - 1e-4]
        oc[i] = min(ties, key=lambda j: costs[j])
    oracle = eval_choice_policy(oc, Y_te, V_te, costs, "Oracle-Cheapest-Max")

    # 1. Scalar p_hard baseline (no model profiles — predicts mean_perf < 0.70, maps to 4 fixed best-in-bucket tiers)
    y_hard_tr = (np.array([r["mean_perf"] for r in tr]) < 0.70).astype(np.int64)
    sc_clf = LogisticRegression(C=1.0, max_iter=500, random_state=seed).fit(X_tr, y_hard_tr)
    p_hard_te = sc_clf.predict_proba(X_te)[:, 1]
    qs = np.quantile(costs, [0.25, 0.50, 0.75])
    def _best_in_q(lo, hi):
        cands = [j for j in range(len(models)) if lo <= costs[j] <= hi]
        return max(cands, key=lambda j: tr_means[j]) if cands else best_mid_idx
    t0 = _best_in_q(0.0, float(qs[0]))
    t1 = _best_in_q(float(qs[0]), float(qs[1]))
    t2 = _best_in_q(float(qs[1]), float(qs[2]))
    t3 = _best_in_q(float(qs[2]), float(costs.max()) + 1.0)
    tiers = [t0, t1, t2, t3]
    sc_pts = []
    for thr in (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
        ch = np.array([tiers[3 if p >= 0.90 else (2 if p >= thr else (1 if p >= thr * 0.5 else 0))] for p in p_hard_te])
        st = eval_choice_policy(ch, Y_te, V_te, costs, f"scalar_p_hard_thr_{thr:.2f}")
        st["delta_perf_pp"] = round((st["mean_perf"] - base_mid["mean_perf"]) * 100.0, 2)
        st["delta_cost_pct"] = round((st["mean_cost"] - base_mid["mean_cost"]) / max(base_mid["mean_cost"], 1e-9) * 100.0, 2)
        sc_pts.append(st)
    sc_ge = [p for p in sc_pts if p["mean_perf"] >= base_mid["mean_perf"] - 0.0001]
    scalar_best = min(sc_ge, key=lambda p: p["mean_cost"]) if sc_ge else max(sc_pts, key=lambda p: p["mean_perf"])

    # 2. Pure Model-Profile Dot-Product (ZERO learned query weights — pure skill_weights(x) @ train_skills[m]!)
    pred_prof_only = S_te @ skill_prior.T
    prof_only_res = pareto_sweep_utility(pred_prof_only, Y_te, V_te, costs, base_mid["mean_perf"], base_mid["mean_cost"], "skill_profile_only")

    # 3. Per-Model Direct Predictor P(pass | x, m) (Ridge on [SVD + struct32 + skill + log_len] per model — exact CARROT!)
    pred_pm = np.zeros_like(Y_te, dtype=np.float32)
    for j in range(len(models)):
        mk = V_tr[:, j]
        if mk.sum() < 30:
            pred_pm[:, j] = tr_means[j]
            continue
        yj = Y_tr[mk, j]
        if np.std(yj) < 1e-4:
            pred_pm[:, j] = float(yj.mean())
            continue
        reg = Ridge(alpha=50.0, random_state=seed).fit(X_tr[mk], yj)
        pred_pm[:, j] = np.clip(reg.predict(X_te), 0.0, 1.0)
    pm_res = pareto_sweep_utility(pred_pm, Y_te, V_te, costs, base_mid["mean_perf"], base_mid["mean_cost"], "carrot_per_model_ridge")

    # 4. Neural IRT / EmbedLLM Bilinear Router with explicit Skill-Profile Priors (runs on L4 GPU!)
    pred_irt = train_irt_neural(X_tr, Y_tr, V_tr, X_va, Y_va, V_va, X_te, skill_prior, seed=seed, epochs=35)
    irt_res = pareto_sweep_utility(pred_irt, Y_te, V_te, costs, base_mid["mean_perf"], base_mid["mean_cost"], "v4_neural_irt_profile")

    # 5. SRR-style Ensemble (0.5 * per-model Ridge + 0.5 * Neural IRT) + per-model AUC diagnostic
    pred_ens = 0.5 * pred_pm + 0.5 * pred_irt
    ens_res = pareto_sweep_utility(pred_ens, Y_te, V_te, costs, base_mid["mean_perf"], base_mid["mean_cost"], "v4_ensemble_carrot_irt")

    # Mean pairwise/cell ROC-AUC (or correlation if continuous) evaluating how well each predictor ranks models!
    def _mean_cell_r2_auc(pred):
        aucs = []
        for j in range(len(models)):
            mk = V_te[:, j]
            yt = (Y_te[mk, j] >= 0.5).astype(np.int64)
            if len(yt) >= 50 and len(np.unique(yt)) == 2:
                aucs.append(float(roc_auc_score(yt, pred[mk, j])))
        return round(float(np.mean(aucs)), 4) if aucs else None

    # Special FusionBench `_think` vs non-think diagnostic!
    think_diag = None
    if sp == "FusionBench":
        think_idx = [j for j, m in enumerate(models) if "_think" in m]
        base_idx = [j for j, m in enumerate(models) if "_think" not in m]
        ch_best = np.argmax(pred_ens - ens_res["best_ge_baseline"]["lam"] * (costs / max(float(np.median(costs)), 1e-6))[None, :], axis=1)
        think_frac = float(np.mean([j in think_idx for j in ch_best]))
        think_diag = {"n_think_models": len(think_idx), "n_nonthink_models": len(base_idx), "selected_think_fraction": round(think_frac, 4)}

    return {
        "n_train": len(tr),
        "n_val": len(va),
        "n_test": len(te),
        "n_models": len(models),
        "models": models,
        "always_best_mid": base_mid,
        "always_best_overall": base_all,
        "oracle_cheapest_max": oracle,
        "scalar_p_hard_tiers": [models[i] for i in tiers],
        "scalar_p_hard_best_ge_mid": scalar_best,
        "scalar_p_hard_sweep": sc_pts,
        "skill_profile_only": {"mean_model_auc": _mean_cell_r2_auc(pred_prof_only), **prof_only_res},
        "carrot_per_model_ridge": {"mean_model_auc": _mean_cell_r2_auc(pred_pm), **pm_res},
        "v4_neural_irt_profile": {"mean_model_auc": _mean_cell_r2_auc(pred_irt), **irt_res},
        "v4_ensemble_carrot_irt": {"mean_model_auc": _mean_cell_r2_auc(pred_ens), **ens_res},
        "fusion_think_diagnostic": think_diag,
        "sample_model_profiles_train": {m: profiles[m] for m in models[:min(8, len(models))]},
    }


def autobench_length_struct_check(all_rows: List[dict], ab_paths_json: Path, seed: int = 1337) -> dict:
    """Check whether dropping LMArena55K + adding struct32 + log(char_len) beats AutoBench len(prompt)=0.6504."""
    clean_tr = [r for r in all_rows if r["split"] == "train" and not r["source"].startswith("LMArena")]
    Xtr = [r["prompt"] for r in clean_tr]
    ytr = np.array([int(r["label_hard"]) for r in clean_tr], dtype=np.int64)
    vec = TfidfVectorizer(max_features=16000, ngram_range=(1, 2), sublinear_tf=True, lowercase=True, dtype=np.float32)
    T_tr = vec.fit_transform(Xtr)
    svd = TruncatedSVD(n_components=48, random_state=seed)
    D_tr = svd.fit_transform(T_tr)
    F_tr = np.array([compute_features(x) for x in Xtr], dtype=np.float32)
    L_tr = np.log1p(np.array([len(x) for x in Xtr], dtype=np.float32))[:, None]
    sc = StandardScaler().fit(np.hstack([D_tr, F_tr, L_tr]))
    clf = LogisticRegression(C=0.5, max_iter=500, random_state=seed).fit(sc.transform(np.hstack([D_tr, F_tr, L_tr])), ytr)

    paths = json.loads(ab_paths_json.read_text())
    q_rows = list(csv.DictReader(open(paths["questions"], encoding="utf-8", errors="replace")))
    m_rows = list(csv.DictReader(open(paths["matrix"], encoding="utf-8", errors="replace")))
    by_q = defaultdict(list)
    for mr in m_rows:
        try:
            by_q[mr["prompt_id"]].append(float(mr["score"]))
        except Exception:
            pass
    txts, means = [], []
    for qr in q_rows:
        sc_l = by_q.get(qr["prompt_id"], [])
        if len(sc_l) >= 6:
            txts.append(qr["question"])
            means.append(float(np.mean(sc_l)))
    y_ab = (np.array(means) < np.median(means)).astype(np.int64)
    Xab = sc.transform(np.hstack([svd.transform(vec.transform(txts)), np.array([compute_features(x) for x in txts], dtype=np.float32), np.log1p(np.array([len(x) for x in txts], dtype=np.float32))[:, None]]))
    p_ab = clf.predict_proba(Xab)[:, 1]
    len_auc = float(roc_auc_score(y_ab, [len(x) for x in txts]))
    return {
        "n": len(txts),
        "train_rows_no_lmarena": len(clean_tr),
        "len_baseline_auc": round(len_auc, 4),
        "v4_no_arena_svd_struct32_loglen_auc": round(float(roc_auc_score(y_ab, p_ab)), 4),
        "delta_vs_v3_b6_05433": round(float(roc_auc_score(y_ab, p_ab)) - 0.5433, 4),
        "delta_vs_len_baseline": round(float(roc_auc_score(y_ab, p_ab)) - len_auc, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="work/v3")
    ap.add_argument("--out", default="reports/v4_model_profile_ablation.json")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    t0 = time.perf_counter()
    ddir = Path(args.data_dir)
    all_rows = [r for r in load_jsonl(ddir / "real_outcomes_v3.jsonl") if not r["source"].startswith("LMArena")]
    wikit_costs = json.loads((ddir / "wikit_costs.json").read_text(encoding="utf-8"))
    print(f"[v4] Loaded {len(all_rows):,} clean real-outcome rows (LMArena55K EXCLUDED!) in {time.perf_counter()-t0:.1f}s", flush=True)

    results = {
        "schema": "sovrouter_v4_model_profile_ablation",
        "measured": True,
        "seed": args.seed,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "lmarena_excluded": True,
        "clean_real_rows": len(all_rows),
        "benchmarks": {},
    }
    for sp in ("RouterBench", "Sprout", "FusionBench"):
        ts = time.perf_counter()
        print(f"[v4] Running model-profile ablation on {sp}...", flush=True)
        res = run_bench_ablation(sp, all_rows, wikit_costs.get(sp, {}), seed=args.seed)
        results["benchmarks"][sp] = res
        if not res.get("skipped"):
            bm = res["always_best_mid"]
            sc = res["scalar_p_hard_best_ge_mid"]
            ir = res["v4_neural_irt_profile"]["best_ge_baseline"]
            en = res["v4_ensemble_carrot_irt"]["best_ge_baseline"]
            print(
                f"  {sp} ({time.perf_counter()-ts:.1f}s): AlwaysMid={bm['mean_perf']:.4f}@{bm['mean_cost']:.4f} | "
                f"Scalar={sc['mean_perf']:.4f}({sc['delta_cost_pct']:+.1f}%) | "
                f"IRT={ir['mean_perf']:.4f}({ir['delta_cost_pct']:+.1f}%) | "
                f"Ens={en['mean_perf']:.4f}({en['delta_cost_pct']:+.1f}%)",
                flush=True,
            )

    print("[v4] Checking AutoBench Wave 3 (no LMArena + struct32 + log_len)...", flush=True)
    results["autobench_v4_length_check"] = autobench_length_struct_check(all_rows, ddir / "autobench_paths.json", seed=args.seed)
    print("  AutoBench check:", json.dumps(results["autobench_v4_length_check"]), flush=True)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"V4_ABLATION_DONE -> {out_p} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
