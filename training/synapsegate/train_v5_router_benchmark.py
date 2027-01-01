"""SynapseGate v5: Real Per-Query Token/Cost Multi-Model Routing Benchmark & Rust Artifact Exporter.

Trains & benchmarks 6 routing policies head-to-head on dense, zero-missing-cell,
zero-leakage 2025-2026 benchmarks with REAL per-query tokens and REAL billed USD cost:
  - NPULH/LLMRouterBench `flagship_13` (12,566 x 13 models, incl. Qwen3-235B think-off vs think-on)
  - NPULH/LLMRouterBench `local_8b` (14,717 x 20 self-hostable 7B-9B open-weight models)
  - JiaqiXue/R2-Bench `r2_openweight_budget` (30,333 x 12 open-weight model x token-budget arms)
  - experiential-labs/wmo-routerbench-ours9 `wmo_routerbench_9` (1,199 x 9 2026 models)
  - AutoBench Wave 3 (252 long open-ended prompts x 20 2026 models, 5-fold in-domain CV)

Strict anti-leakage & fairness protocol:
  - ALL baselines (kNN, RoRF, RouteLLM MF, CARROT-Ridge, Ensemble) receive the SAME `[E, Fs]`
    feature set and tune hyperparameters (`alpha`, `k`, `max_depth`, MF early-stop, ensemble
    weights, AND `lambda`) strictly on `val`.
  - `test` is touched ONCE at the end with 1000x bootstrap 95% CIs on BOTH quality and cost savings.
  - Exports Rust-executable linear heads (basename-only `encoder_onnx`, zero private host paths)
    + 32 exact `batch_size=1` numerical parity fixtures verified to `< 1e-4` against Rust `ort`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data_v5"
OUT_DIR = REPO_ROOT / "reports/v5"
MODEL_DIR = REPO_ROOT / "archive/models_v5"
SEED = 1337


def load_jsonl(path: Path) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def cheap_struct8(text: str, tok_count: int) -> np.ndarray:
    """8 deterministic O(n) scalar features with exact Rust parity (zero regex, zero non-ASCII bug)."""
    n_chars = len(text)
    n_lines = text.count("\n") + 1
    code_fence = 1.0 if "```" in text else 0.0
    json_brace = 1.0 if ("{" in text and "}" in text) else 0.0
    has_q = 1.0 if "?" in text else 0.0
    n_digits = sum(1 for c in text if "0" <= c <= "9")
    raw_bytes = text.encode("utf-8", errors="ignore")
    n_non_ascii = sum(1 for b in raw_bytes if b >= 0x80)
    b_len = max(1, len(raw_bytes))
    return np.array(
        [
            math.log1p(n_chars),
            math.log1p(tok_count),
            math.log1p(n_lines),
            code_fence,
            json_brace,
            has_q,
            n_digits / max(1, n_chars),
            n_non_ascii / b_len,
        ],
        dtype=np.float32,
    )


def bounded_head_tail(text: str) -> str:
    """Mirror the Rust encoder's UTF-8 byte limit while preserving character boundaries."""
    raw = text.encode("utf-8")
    if len(raw) <= 65_536:
        return text
    head = raw[:32_768].decode("utf-8", errors="ignore")
    tail = raw[-32_768:].decode("utf-8", errors="ignore")
    return head + "\n...\n" + tail


class OnnxMultiWindowEncoder:
    """Exact multi-window ONNX encoder mirrored 1:1 by Rust `synapsegate-ml`."""

    def __init__(self, repo_id: str, onnx_file: str, prefix: str = "", max_len: int = 512, threads: int = 6):
        self.repo_id = repo_id
        self.onnx_file = Path(onnx_file).name
        self.prefix = prefix
        self.max_len = max_len
        self.model_path = onnx_file if Path(onnx_file).exists() else hf_hub_download(repo_id, onnx_file)
        self.tok_path = hf_hub_download(repo_id, "tokenizer.json")
        self.tok = Tokenizer.from_file(self.tok_path)
        self.tok.no_truncation()
        self.tok.no_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(self.model_path, opts, providers=["CPUExecutionProvider"])
        self.in_names = [i.name for i in self.sess.get_inputs()]
        self.cls_id = self.tok.token_to_id("[CLS]")
        if self.cls_id is None:
            self.cls_id = self.tok.token_to_id("<s>")
        self.sep_id = self.tok.token_to_id("[SEP]")
        if self.sep_id is None:
            self.sep_id = self.tok.token_to_id("</s>")
        pad = self.tok.token_to_id("[PAD]")
        if pad is None:
            pad = self.tok.token_to_id("<pad>")
        self.pad_id = int(pad) if pad is not None else 0

    def _run_batch(self, seqs: List[List[int]]) -> np.ndarray:
        bsz = len(seqs)
        ml = max(len(s) for s in seqs)
        ids = np.full((bsz, ml), self.pad_id, dtype=np.int64)
        mask = np.zeros((bsz, ml), dtype=np.int64)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = s
            mask[i, : len(s)] = 1
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.in_names:
            feed["token_type_ids"] = np.zeros_like(ids)
        out = self.sess.run(None, feed)[0]
        vec = out[:, 0, :] if out.ndim == 3 else out
        norms = np.linalg.norm(vec, axis=1, keepdims=True)
        return (vec / np.maximum(norms, 1e-12)).astype(np.float32)

    def encode_texts(self, texts: List[str], batch_size: int = 64) -> Tuple[np.ndarray, np.ndarray]:
        """Return (embeddings[N, D], struct8[N, 8]) using head+tail multi-window pooling for >512 tok."""
        windows: List[List[int]] = []
        mapping: List[Tuple[int, int]] = []
        structs = np.zeros((len(texts), 8), dtype=np.float32)
        inner_cap = self.max_len - 2
        for i, raw in enumerate(texts):
            enc = self.tok.encode(self.prefix + bounded_head_tail(raw), add_special_tokens=False)
            raw_ids = enc.ids
            structs[i] = cheap_struct8(raw, len(raw_ids))
            w_start = len(windows)
            if len(raw_ids) <= inner_cap:
                seq = ([self.cls_id] if self.cls_id is not None else []) + raw_ids + ([self.sep_id] if self.sep_id is not None else [])
                windows.append(seq)
                mapping.append((w_start, 1))
            else:
                h = ([self.cls_id] if self.cls_id is not None else []) + raw_ids[:inner_cap] + ([self.sep_id] if self.sep_id is not None else [])
                t = ([self.cls_id] if self.cls_id is not None else []) + raw_ids[-inner_cap:] + ([self.sep_id] if self.sep_id is not None else [])
                windows.append(h)
                windows.append(t)
                mapping.append((w_start, 2))

        order = sorted(range(len(windows)), key=lambda idx: len(windows[idx]))
        W: np.ndarray | None = None
        for s in range(0, len(order), batch_size):
            idxs = order[s : s + batch_size]
            batch_out = self._run_batch([windows[k] for k in idxs])
            if W is None:
                W = np.zeros((len(windows), batch_out.shape[1]), dtype=np.float32)
            for row_i, orig_idx in enumerate(idxs):
                W[orig_idx] = batch_out[row_i]
        assert W is not None
        D = W.shape[1]
        E = np.zeros((len(texts), D), dtype=np.float32)
        for i, (ws, cnt) in enumerate(mapping):
            if cnt == 1:
                E[i] = W[ws]
            else:
                v = 0.5 * W[ws] + 0.5 * W[ws + 1]
                E[i] = v / max(float(np.linalg.norm(v)), 1e-12)
        return E, structs


def extract_matrices(rows: List[dict], models: List[str], pool_name: str = "") -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (S[N,M] scores, C[N,M] cost_usd, PTOK[N,M], CTOK[N,M]).

    Note on `local_8b`: LLMRouterBench leaves API `cost_usd == 0.0` on 9 of 20 self-hosted 8B
    models despite generating 400-7,400 real output tokens. `local_8b` computes uniform self-hosted
    GPU token cost directly from measured `(prompt_tokens, completion_tokens)` at $0.10/1M in + $0.30/1M out.
    """
    N, M = len(rows), len(models)
    S = np.zeros((N, M), dtype=np.float32)
    C = np.zeros((N, M), dtype=np.float32)
    PT = np.zeros((N, M), dtype=np.float32)
    CT = np.zeros((N, M), dtype=np.float32)
    for i, r in enumerate(rows):
        md = r["models"]
        for j, m in enumerate(models):
            sc, pt, ct, cost = md[m]
            S[i, j] = sc
            PT[i, j] = pt
            CT[i, j] = ct
            if pool_name == "local_8b":
                C[i, j] = (pt * 0.10 + ct * 0.30) / 1e6
            else:
                C[i, j] = cost
    return S, C, PT, CT


def route_and_score(pred_S: np.ndarray, pred_C: np.ndarray, true_S: np.ndarray, true_C: np.ndarray, lam: float, c_scale: float) -> Tuple[float, float, np.ndarray]:
    util = pred_S - lam * (pred_C / max(c_scale, 1e-9))
    ch = np.argmax(util, axis=1)
    idx = np.arange(len(ch))
    return float(true_S[idx, ch].mean()), float(true_C[idx, ch].mean()), ch


def select_val_lambda(
    pred_S_va: np.ndarray,
    pred_C_va: np.ndarray,
    true_S_va: np.ndarray,
    true_C_va: np.ndarray,
    target_perf: float,
    c_scale: float,
) -> float:
    """Strictly tune lambda on VAL ONLY to achieve >= target_perf at lowest VAL cost."""
    lams = np.concatenate([[0.0], np.geomspace(1e-4, 2.0, 48)])
    best_lam = 0.0
    best_cost = 1e18
    fallback_lam = 0.0
    fallback_perf = -1.0
    for lam in lams:
        p, c, _ = route_and_score(pred_S_va, pred_C_va, true_S_va, true_C_va, float(lam), c_scale)
        if p > fallback_perf:
            fallback_perf, fallback_lam = p, float(lam)
        if p >= target_perf - 1e-4 and c < best_cost:
            best_cost, best_lam = c, float(lam)
    return best_lam if best_cost < 1e18 else fallback_lam


def compute_pareto_auacc(
    pred_S: np.ndarray,
    pred_C: np.ndarray,
    true_S: np.ndarray,
    true_C: np.ndarray,
    c_scale: float,
    c_min: float,
    c_max: float,
) -> Tuple[float, List[dict]]:
    """Normalized Area Under Accuracy-Cost Curve across fixed lambda grid (threshold-free metric)."""
    lams = np.concatenate([[0.0], np.geomspace(1e-4, 3.0, 40)])
    pts = []
    for lam in lams:
        p, c, _ = route_and_score(pred_S, pred_C, true_S, true_C, float(lam), c_scale)
        pts.append({"lam": round(float(lam), 6), "perf": round(p, 4), "cost_usd": round(c, 7)})
    pts_s = sorted(pts, key=lambda d: (d["cost_usd"], -d["perf"]))
    env_c, env_p = [], []
    best_p = -1.0
    for pt in pts_s:
        if pt["perf"] > best_p:
            best_p = pt["perf"]
            env_c.append(pt["cost_usd"])
            env_p.append(pt["perf"])
    if not env_c or c_max <= c_min:
        return 0.0, pts
    xs = [c_min] + [min(c_max, max(c_min, x)) for x in env_c] + [c_max]
    ys = [env_p[0]] + env_p + [env_p[-1]]
    area = float(np.trapezoid(ys, xs)) / (c_max - c_min)
    return round(area, 4), pts


def bootstrap_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 1337) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        ix = rng.integers(0, n, size=n)
        diffs[k] = float(a[ix].mean() - b[ix].mean())
    return (round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4))


def bootstrap_cost_saved_ci(cost_routed: np.ndarray, cost_base: np.ndarray, n_boot: int = 1000, seed: int = 1337) -> List[float]:
    rng = np.random.default_rng(seed)
    n = len(cost_routed)
    saved = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        ix = rng.integers(0, n, size=n)
        base_m = max(float(cost_base[ix].mean()), 1e-12)
        saved[k] = (1.0 - float(cost_routed[ix].mean()) / base_m) * 100.0
    return [round(float(np.percentile(saved, 2.5)), 1), round(float(np.percentile(saved, 97.5)), 1)]


class RouteLLMMF(nn.Module):
    """RouteLLM-style Matrix Factorization: P(m) . (W_proj e) + b_m."""

    def __init__(self, x_dim: int, n_models: int, rank: int = 32):
        super().__init__()
        self.proj = nn.Linear(x_dim, rank)
        self.m_emb = nn.Parameter(torch.randn(n_models, rank) * 0.1)
        self.out = nn.Linear(rank, 1)
        self.m_bias = nn.Parameter(torch.zeros(n_models))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.proj(x)
        p = F.normalize(self.m_emb, dim=-1)
        prod = q.unsqueeze(1) * p.unsqueeze(0)
        return self.out(prod).squeeze(-1) + self.m_bias.unsqueeze(0)


def fit_routellm_mf(X_tr: np.ndarray, S_tr: np.ndarray, X_va: np.ndarray, S_va: np.ndarray, X_te: np.ndarray, seed: int = 1337) -> Tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    model = RouteLLMMF(X_tr.shape[1], S_tr.shape[1], rank=32)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(np.clip(S_tr, 0.0, 1.0), dtype=torch.float32)
    xv = torch.tensor(X_va, dtype=torch.float32)
    yv = torch.tensor(np.clip(S_va, 0.0, 1.0), dtype=torch.float32)
    xte = torch.tensor(X_te, dtype=torch.float32)
    best_loss, best_st = 1e9, None
    bs = 256
    for _ in range(30):
        model.train()
        perm = torch.randperm(len(xt))
        for s in range(0, len(xt), bs):
            ix = perm[s : s + bs]
            opt.zero_grad(set_to_none=True)
            xn = xt[ix] + 0.05 * torch.randn_like(xt[ix])
            loss = F.binary_cross_entropy_with_logits(model(xn), yt[ix])
            loss.backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            vl = float(F.binary_cross_entropy_with_logits(model(xv), yv).item())
        if vl < best_loss:
            best_loss = vl
            best_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
    assert best_st is not None
    model.load_state_dict(best_st)
    model.eval()
    with torch.inference_mode():
        p_va = torch.sigmoid(model(xv)).numpy()
        p_te = torch.sigmoid(model(xte)).numpy()
    return p_va, p_te


def run_pool_benchmark(pool_name: str, enc: OnnxMultiWindowEncoder, data_dir: Optional[Path] = None) -> Tuple[dict, dict]:
    pdir = (data_dir or DATA_DIR) / pool_name
    meta = json.loads((pdir / "meta.json").read_text(encoding="utf-8"))
    models = meta["models"]
    tr = load_jsonl(pdir / "train.jsonl")
    va = load_jsonl(pdir / "val.jsonl")
    te = load_jsonl(pdir / "test.jsonl")

    t0 = time.perf_counter()
    E_tr, F_tr = enc.encode_texts([r["prompt"] for r in tr])
    E_va, F_va = enc.encode_texts([r["prompt"] for r in va])
    E_te, F_te = enc.encode_texts([r["prompt"] for r in te])
    enc_s = round(time.perf_counter() - t0, 1)
    print(f"[{pool_name}] Encoded {len(tr)+len(va)+len(te)} prompts in {enc_s}s using {enc.repo_id}/{enc.onnx_file}", flush=True)

    scaler = StandardScaler().fit(F_tr)
    Fs_tr = scaler.transform(F_tr).astype(np.float32)
    Fs_va = scaler.transform(F_va).astype(np.float32)
    Fs_te = scaler.transform(F_te).astype(np.float32)

    X_tr = np.hstack([E_tr, Fs_tr])
    X_va = np.hstack([E_va, Fs_va])
    X_te = np.hstack([E_te, Fs_te])

    S_tr, C_tr, PT_tr, CT_tr = extract_matrices(tr, models, pool_name)
    S_va, C_va, PT_va, CT_va = extract_matrices(va, models, pool_name)
    S_te, C_te, PT_te, CT_te = extract_matrices(te, models, pool_name)

    va_perf = S_va.mean(axis=0)
    va_cost = C_va.mean(axis=0)
    te_perf = S_te.mean(axis=0)
    te_cost = C_te.mean(axis=0)
    c_scale = float(np.median(va_cost[va_cost > 0])) if np.any(va_cost > 0) else 1e-4

    best_all_j = int(np.argmax(va_perf))
    med_c = float(np.median(va_cost))
    mid_cands = [j for j in range(len(models)) if va_cost[j] <= med_c]
    best_mid_j = int(max(mid_cands, key=lambda j: va_perf[j]))
    cheapest_j = int(np.argmin(va_cost))

    c_min = float(te_cost.min())
    c_max = float(te_cost.max())

    oc_perf, oc_cost = [], []
    for i in range(len(te)):
        mx = float(S_te[i].max())
        ties = np.where(S_te[i] >= mx - 1e-4)[0]
        bj = int(ties[np.argmin(C_te[i, ties])])
        oc_perf.append(float(S_te[i, bj]))
        oc_cost.append(float(C_te[i, bj]))

    # 1. Cost predictor (log1p USD cost via Ridge, alpha tuned on val)
    best_c_alpha, best_c_mse = 10.0, 1e18
    for a in (1.0, 10.0, 50.0, 200.0):
        reg_c = Ridge(alpha=a).fit(X_tr, np.log1p(C_tr * 1e4))
        p_c = np.expm1(np.clip(reg_c.predict(X_va), 0.0, 12.0)) / 1e4
        mse = float(np.mean((p_c - C_va) ** 2))
        if mse < best_c_mse:
            best_c_mse, best_c_alpha = mse, a
    reg_C = Ridge(alpha=best_c_alpha).fit(X_tr, np.log1p(C_tr * 1e4))
    pred_C_va = np.expm1(np.clip(reg_C.predict(X_va), 0.0, 12.0)) / 1e4
    pred_C_te = np.expm1(np.clip(reg_C.predict(X_te), 0.0, 12.0)) / 1e4

    # 2. Raw len(prompt) baseline
    L_tr, L_va, L_te = Fs_tr[:, :2], Fs_va[:, :2], Fs_te[:, :2]
    reg_len_S = Ridge(alpha=10.0).fit(L_tr, S_tr)
    reg_len_C = Ridge(alpha=10.0).fit(L_tr, np.log1p(C_tr * 1e4))
    len_S_va = np.clip(reg_len_S.predict(L_va), 0.0, 1.0)
    len_S_te = np.clip(reg_len_S.predict(L_te), 0.0, 1.0)
    len_C_va = np.expm1(np.clip(reg_len_C.predict(L_va), 0.0, 12.0)) / 1e4
    len_C_te = np.expm1(np.clip(reg_len_C.predict(L_te), 0.0, 12.0)) / 1e4

    # 3. SynapseGate v5 CARROT-Ridge (exact Rust-executable W_Q @ x + b_Q)
    best_s_alpha, best_s_mse = 10.0, 1e18
    for a in (0.5, 2.0, 10.0, 30.0, 100.0, 300.0):
        reg_s = Ridge(alpha=a).fit(X_tr, S_tr)
        pv = np.clip(reg_s.predict(X_va), 0.0, 1.0)
        mse = float(np.mean((pv - S_va) ** 2))
        if mse < best_s_mse:
            best_s_mse, best_s_alpha = mse, a
    reg_S = Ridge(alpha=best_s_alpha).fit(X_tr, S_tr)
    ridge_S_va = np.clip(reg_S.predict(X_va), 0.0, 1.0)
    ridge_S_te = np.clip(reg_S.predict(X_te), 0.0, 1.0)

    # 4. Frozen-Emb+Struct kNN (same [E, Fs] features, k tuned strictly on val)
    X_tr_n = X_tr / np.maximum(np.linalg.norm(X_tr, axis=1, keepdims=True), 1e-12)
    X_va_n = X_va / np.maximum(np.linalg.norm(X_va, axis=1, keepdims=True), 1e-12)
    X_te_n = X_te / np.maximum(np.linalg.norm(X_te, axis=1, keepdims=True), 1e-12)
    best_k, best_k_mse = 32, 1e18
    for k in (8, 16, 32, 64, 128):
        knn = KNeighborsRegressor(n_neighbors=k, metric="cosine", weights="distance", n_jobs=-1).fit(X_tr_n, S_tr)
        pv = np.clip(knn.predict(X_va_n), 0.0, 1.0)
        mse = float(np.mean((pv - S_va) ** 2))
        if mse < best_k_mse:
            best_k_mse, best_k = mse, k
    knn_S = KNeighborsRegressor(n_neighbors=best_k, metric="cosine", weights="distance", n_jobs=-1).fit(X_tr_n, S_tr)
    knn_S_va = np.clip(knn_S.predict(X_va_n), 0.0, 1.0)
    knn_S_te = np.clip(knn_S.predict(X_te_n), 0.0, 1.0)

    # 5. RouteLLM Matrix Factorization (val-BCE early stop)
    mf_S_va, mf_S_te = fit_routellm_mf(X_tr, S_tr, X_va, S_va, X_te, seed=SEED)

    # 6. Not Diamond RoRF (same [E, Fs] features, max_depth tuned strictly on val)
    best_md, best_rf_mse = 16, 1e18
    for md in (10, 16, 24):
        rf_try = RandomForestRegressor(n_estimators=60, max_depth=md, max_features="sqrt", n_jobs=-1, random_state=SEED).fit(X_tr, S_tr)
        mse = float(np.mean((np.clip(rf_try.predict(X_va), 0.0, 1.0) - S_va) ** 2))
        if mse < best_rf_mse:
            best_rf_mse, best_md = mse, md
    rf_S = RandomForestRegressor(n_estimators=60, max_depth=best_md, max_features="sqrt", n_jobs=-1, random_state=SEED).fit(X_tr, S_tr)
    rf_S_va = np.clip(rf_S.predict(X_va), 0.0, 1.0)
    rf_S_te = np.clip(rf_S.predict(X_te), 0.0, 1.0)

    # 7. SynapseGate v5 Offline Ensemble (CARROT-Ridge + kNN + MF, weights tuned on val)
    best_w, best_e_mse = (0.5, 0.3, 0.2), 1e18
    for w1 in (0.2, 0.4, 0.5, 0.6, 0.8):
        for w2 in (0.0, 0.2, 0.3, 0.4, 0.5):
            w3 = round(1.0 - w1 - w2, 2)
            if w3 < 0.0:
                continue
            pv = w1 * ridge_S_va + w2 * knn_S_va + w3 * mf_S_va
            mse = float(np.mean((pv - S_va) ** 2))
            if mse < best_e_mse:
                best_e_mse, best_w = mse, (w1, w2, w3)
    ens_S_va = best_w[0] * ridge_S_va + best_w[1] * knn_S_va + best_w[2] * mf_S_va
    ens_S_te = best_w[0] * ridge_S_te + best_w[1] * knn_S_te + best_w[2] * mf_S_te

    methods = [
        ("Raw len(prompt)", len_S_va, len_C_va, len_S_te, len_C_te),
        ("RouteLLM MF", mf_S_va, pred_C_va, mf_S_te, pred_C_te),
        (f"Not Diamond RoRF (d={best_md})", rf_S_va, pred_C_va, rf_S_te, pred_C_te),
        (f"Frozen-Emb kNN (k={best_k})", knn_S_va, pred_C_va, knn_S_te, pred_C_te),
        (f"SynapseGate v5 CARROT-Ridge (a={best_s_alpha})", ridge_S_va, pred_C_va, ridge_S_te, pred_C_te),
        (f"SynapseGate v5 Offline-Ensemble {best_w}", ens_S_va, pred_C_va, ens_S_te, pred_C_te),
    ]

    bm_va_perf = float(va_perf[best_mid_j])
    ba_va_perf = float(va_perf[best_all_j])
    bm_te_perf, bm_te_cost = float(te_perf[best_mid_j]), float(te_cost[best_mid_j])
    ba_te_perf, ba_te_cost = float(te_perf[best_all_j]), float(te_cost[best_all_j])

    scorecard = []
    idx_te = np.arange(len(te))
    for name, pS_va, pC_va, pS_te, pC_te in methods:
        lam_mid = select_val_lambda(pS_va, pC_va, S_va, C_va, bm_va_perf, c_scale)
        p_m, c_m, ch_m = route_and_score(pS_te, pC_te, S_te, C_te, lam_mid, c_scale)
        lam_98 = select_val_lambda(pS_va, pC_va, S_va, C_va, 0.98 * ba_va_perf, c_scale)
        p_98, c_98, ch_98 = route_and_score(pS_te, pC_te, S_te, C_te, lam_98, c_scale)
        p_0, c_0, ch_0 = route_and_score(pS_te, pC_te, S_te, C_te, 0.0, c_scale)

        aucs = []
        for j in range(len(models)):
            yb = (S_te[:, j] >= 0.5).astype(np.int64)
            if len(np.unique(yb)) == 2:
                aucs.append(float(roc_auc_score(yb, pS_te[:, j])))
        auacc, _ = compute_pareto_auacc(pS_te, pC_te, S_te, C_te, c_scale, c_min, c_max)

        ci_perf_mid = bootstrap_diff_ci(S_te[idx_te, ch_m], S_te[:, best_mid_j])
        ci_perf_all = bootstrap_diff_ci(S_te[idx_te, ch_0], S_te[:, best_all_j])
        ci_perf_98 = bootstrap_diff_ci(S_te[idx_te, ch_98], S_te[:, best_all_j])
        ci_save_98 = bootstrap_cost_saved_ci(C_te[idx_te, ch_98], C_te[:, best_all_j])
        ci_save_mid = bootstrap_cost_saved_ci(C_te[idx_te, ch_m], C_te[:, best_mid_j])

        scorecard.append({
            "method": name,
            "mean_model_auc": round(float(np.mean(aucs)), 4),
            "pareto_auacc": auacc,
            "max_quality_lam0": {
                "perf": round(p_0, 4),
                "delta_vs_best_all_pp": round((p_0 - ba_te_perf) * 100, 2),
                "delta_ci95_pp": [round(ci_perf_all[0] * 100, 2), round(ci_perf_all[1] * 100, 2)],
                "cost_usd": round(c_0, 6),
                "cost_vs_best_all_pct": round((c_0 - ba_te_cost) / max(ba_te_cost, 1e-9) * 100, 1),
            },
            "at_98pct_best_all_val_tuned": {
                "val_lam": round(lam_98, 5),
                "perf": round(p_98, 4),
                "pct_of_best_all": round(p_98 / max(ba_te_perf, 1e-9) * 100, 2),
                "delta_ci95_pp": [round(ci_perf_98[0] * 100, 2), round(ci_perf_98[1] * 100, 2)],
                "cost_usd": round(c_98, 6),
                "cost_saved_vs_best_all_pct": round((1.0 - c_98 / max(ba_te_cost, 1e-9)) * 100, 1),
                "cost_saved_ci95_pct": ci_save_98,
            },
            "at_best_mid_val_tuned": {
                "val_lam": round(lam_mid, 5),
                "perf": round(p_m, 4),
                "delta_vs_best_mid_pp": round((p_m - bm_te_perf) * 100, 2),
                "delta_ci95_pp": [round(ci_perf_mid[0] * 100, 2), round(ci_perf_mid[1] * 100, 2)],
                "cost_usd": round(c_m, 6),
                "cost_saved_vs_best_mid_pct": round((1.0 - c_m / max(bm_te_cost, 1e-9)) * 100, 1),
                "cost_saved_ci95_pct": ci_save_mid,
            },
        })

    think_audit = None
    if "qwen3-235b-a22b-2507" in models and "qwen3-235b-a22b-thinking-2507" in models:
        j_off = models.index("qwen3-235b-a22b-2507")
        j_on = models.index("qwen3-235b-a22b-thinking-2507")
        s2_va, c2_va = ridge_S_va[:, [j_off, j_on]], pred_C_va[:, [j_off, j_on]]
        s2_te, c2_te = ridge_S_te[:, [j_off, j_on]], pred_C_te[:, [j_off, j_on]]
        lam_th = select_val_lambda(s2_va, c2_va, S_va[:, [j_off, j_on]], C_va[:, [j_off, j_on]], 0.98 * float(va_perf[j_on]), c_scale)
        p_r, c_r, ch_r = route_and_score(s2_te, c2_te, S_te[:, [j_off, j_on]], C_te[:, [j_off, j_on]], lam_th, c_scale)
        ct_routed = np.where(ch_r == 0, CT_te[:, j_off], CT_te[:, j_on])
        think_audit = {
            "think_off_model": "qwen3-235b-a22b-2507",
            "think_on_model": "qwen3-235b-a22b-thinking-2507",
            "always_think_off": {"perf": round(float(te_perf[j_off]), 4), "cost_usd": round(float(te_cost[j_off]), 6), "mean_completion_tokens": round(float(CT_te[:, j_off].mean()), 1)},
            "always_think_on": {"perf": round(float(te_perf[j_on]), 4), "cost_usd": round(float(te_cost[j_on]), 6), "mean_completion_tokens": round(float(CT_te[:, j_on].mean()), 1)},
            "routed_val_tuned_98pct": {
                "val_lam": round(lam_th, 5),
                "perf": round(p_r, 4),
                "pct_of_think_on": round(p_r / max(float(te_perf[j_on]), 1e-9) * 100, 2),
                "cost_usd": round(c_r, 6),
                "cost_saved_pct": round((1.0 - c_r / max(float(te_cost[j_on]), 1e-9)) * 100, 1),
                "mean_completion_tokens": round(float(ct_routed.mean()), 1),
                "tokens_saved_pct": round((1.0 - float(ct_routed.mean()) / max(float(CT_te[:, j_on].mean()), 1.0)) * 100, 1),
                "think_off_share_pct": round(float((ch_r == 0).mean() * 100), 1),
            },
        }

    report = {
        "pool": pool_name,
        "encoder": f"{enc.repo_id}/{enc.onnx_file}",
        "n_train": len(tr), "n_val": len(va), "n_test": len(te), "n_models": len(models),
        "baselines": {
            "cheapest": {"model": models[cheapest_j], "perf": round(float(te_perf[cheapest_j]), 4), "cost_usd": round(float(te_cost[cheapest_j]), 6)},
            "always_best_mid": {"model": models[best_mid_j], "perf": round(bm_te_perf, 4), "cost_usd": round(bm_te_cost, 6)},
            "always_best_overall": {"model": models[best_all_j], "perf": round(ba_te_perf, 4), "cost_usd": round(ba_te_cost, 6)},
            "oracle_test": {"perf": round(float(np.mean(oc_perf)), 4), "cost_usd": round(float(np.mean(oc_cost)), 6)},
        },
        "scorecard": scorecard,
        "selective_thinking_real_tokens": think_audit,
    }

    lam_default = select_val_lambda(ridge_S_va, pred_C_va, S_va, C_va, 0.98 * ba_va_perf, c_scale)
    p_prompts = [r["prompt"] for r in te if len(r["prompt"]) <= 2500][:32]
    Ep_fix, Fp_fix = enc.encode_texts(p_prompts, batch_size=1)
    Xp_fix = np.hstack([Ep_fix, scaler.transform(Fp_fix).astype(np.float32)])
    pq_fix = np.clip(reg_S.predict(Xp_fix), 0.0, 1.0)
    pc_fix = np.expm1(np.clip(reg_C.predict(Xp_fix), 0.0, 12.0)) / 1e4
    parity_rows = []
    for i, pr in enumerate(p_prompts):
        parity_rows.append({
            "prompt": pr,
            "expected_emb_first8": [round(float(v), 6) for v in Ep_fix[i, :8]],
            "expected_struct8": [round(float(v), 6) for v in Fp_fix[i]],
            "expected_pred_q": [round(float(v), 6) for v in pq_fix[i]],
            "expected_pred_cost": [round(float(v), 8) for v in pc_fix[i]],
            "expected_choice_idx": int(np.argmax(pq_fix[i] - lam_default * (pc_fix[i] / max(c_scale, 1e-9)))),
        })
    artifact = {
        "schema": "synapsegate.carrot_ridge_onnx.v5",
        "pool": pool_name,
        "encoder_repo": enc.repo_id,
        "encoder_onnx": enc.onnx_file,
        "encoder_prefix": enc.prefix,
        "encoder_max_len": enc.max_len,
        "emb_dim": int(E_tr.shape[1]),
        "struct_dim": 8,
        "models": models,
        "struct_mean": [round(float(v), 6) for v in scaler.mean_.tolist()],
        "struct_scale": [round(float(v), 6) for v in scaler.scale_.tolist()],
        "w_q": [[round(float(x), 6) for x in row] for row in reg_S.coef_.tolist()],
        "b_q": [round(float(x), 6) for x in reg_S.intercept_.tolist()],
        "w_log_cost": [[round(float(x), 6) for x in row] for row in reg_C.coef_.tolist()],
        "b_log_cost": [round(float(x), 6) for x in reg_C.intercept_.tolist()],
        "cost_scale": round(c_scale, 8),
        "default_lambda": round(lam_default, 6),
        "val_mean_perf": [round(float(x), 4) for x in va_perf.tolist()],
        "val_mean_cost": [round(float(x), 7) for x in va_cost.tolist()],
        "parity_fixture": parity_rows,
    }
    return report, artifact


def eval_autobench_cv(enc: OnnxMultiWindowEncoder, data_dir: Optional[Path] = None) -> dict:
    """AutoBench Wave 3 (252 long open-ended prompts x 20 2026 models, CC-BY-4.0) 5-fold in-domain CV.
    The difficulty median threshold is computed strictly inside each training fold (zero fold leakage!)."""
    raw = (data_dir or DATA_DIR) / "raw"
    q_rows = list(csv.DictReader(open(raw / "autobench_questions.csv", encoding="utf-8")))
    m_rows = list(csv.DictReader(open(raw / "autobench_matrix.csv", encoding="utf-8")))
    q_map = {r["prompt_id"]: r["question"] for r in q_rows}
    mat_s: Dict[str, Dict[str, float]] = {}
    mat_c: Dict[str, Dict[str, float]] = {}
    models_set = set()
    for r in m_rows:
        pid = r["prompt_id"]
        if pid not in q_map:
            continue
        m = r["model"]
        try:
            sc = float(r["score"])
            co = float(r["cost"])
        except Exception:
            continue
        models_set.add(m)
        mat_s.setdefault(pid, {})[m] = sc
        mat_c.setdefault(pid, {})[m] = co

    pids = sorted(q_map.keys())
    models = sorted([m for m in models_set if sum(1 for p in pids if m in mat_s.get(p, {})) >= int(0.95 * len(pids))])
    pids = [p for p in pids if all(m in mat_s.get(p, {}) for m in models)]
    texts = [q_map[p] for p in pids]
    S = np.array([[mat_s[p][m] for m in models] for p in pids], dtype=np.float32)
    C = np.array([[mat_c[p][m] for m in models] for p in pids], dtype=np.float32)
    if S.max() > 10.0:
        S = S / 100.0
    elif S.max() > 1.5:
        S = S / 5.0
    E, F = enc.encode_texts(texts)

    mean_q = S.mean(axis=1)
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_emb = np.zeros(len(texts), dtype=np.float64)
    oof_len_p = np.zeros(len(texts), dtype=np.float64)
    oof_y_hard = np.zeros(len(texts), dtype=np.int64)
    oof_S_ridge = np.zeros_like(S)
    oof_C_ridge = np.zeros_like(C)
    oof_S_len = np.zeros_like(S)
    oof_C_len = np.zeros_like(C)

    for tr_ix, te_ix in kf.split(E):
        # Strictly compute median difficulty threshold inside training fold ONLY!
        med_tr = float(np.median(mean_q[tr_ix]))
        y_tr = (mean_q[tr_ix] < med_tr).astype(np.int64)
        oof_y_hard[te_ix] = (mean_q[te_ix] < med_tr).astype(np.int64)

        sc_f = StandardScaler().fit(F[tr_ix])
        Xtr = np.hstack([E[tr_ix], sc_f.transform(F[tr_ix])])
        Xte = np.hstack([E[te_ix], sc_f.transform(F[te_ix])])
        clf = LogisticRegression(C=0.5, max_iter=500).fit(Xtr, y_tr)
        oof_emb[te_ix] = clf.predict_proba(Xte)[:, 1]

        Ltr, Lte = sc_f.transform(F[tr_ix])[:, :2], sc_f.transform(F[te_ix])[:, :2]
        clf_len = LogisticRegression(C=0.5, max_iter=500).fit(Ltr, y_tr)
        oof_len_p[te_ix] = clf_len.predict_proba(Lte)[:, 1]

        rs = Ridge(alpha=30.0).fit(Xtr, S[tr_ix])
        rc = Ridge(alpha=30.0).fit(Xtr, np.log1p(C[tr_ix] * 1e4))
        oof_S_ridge[te_ix] = np.clip(rs.predict(Xte), 0.0, 1.0)
        oof_C_ridge[te_ix] = np.expm1(np.clip(rc.predict(Xte), 0.0, 12.0)) / 1e4

        rls = Ridge(alpha=10.0).fit(Ltr, S[tr_ix])
        rlc = Ridge(alpha=10.0).fit(Ltr, np.log1p(C[tr_ix] * 1e4))
        oof_S_len[te_ix] = np.clip(rls.predict(Lte), 0.0, 1.0)
        oof_C_len[te_ix] = np.expm1(np.clip(rlc.predict(Lte), 0.0, 12.0)) / 1e4

    auc_v5 = float(roc_auc_score(oof_y_hard, oof_emb))
    auc_len = float(roc_auc_score(oof_y_hard, oof_len_p))
    c_scale = float(np.median(C.mean(axis=0)))
    c_min, c_max = float(C.mean(axis=0).min()), float(C.mean(axis=0).max())
    auacc_v5, _ = compute_pareto_auacc(oof_S_ridge, oof_C_ridge, S, C, c_scale, c_min, c_max)
    auacc_len, _ = compute_pareto_auacc(oof_S_len, oof_C_len, S, C, c_scale, c_min, c_max)
    best_all_j = int(np.argmax(S.mean(axis=0)))
    return {
        "benchmark": "AutoBench/router-benchmark-2026-10 (CC-BY-4.0, 5-fold in-domain CV)",
        "evaluation_type": "5-fold in-domain cross-validation (fold-local median threshold)",
        "n_queries": len(texts),
        "n_models": len(models),
        "raw_len_hard_auc": round(auc_len, 4),
        "synapsegate_v5_hard_auc": round(auc_v5, 4),
        "beats_len_baseline": bool(auc_v5 > auc_len),
        "pareto_auacc_v5": auacc_v5,
        "pareto_auacc_raw_len": auacc_len,
        "best_single_model": {"model": models[best_all_j], "perf": round(float(S[:, best_all_j].mean()), 4), "cost_usd": round(float(C[:, best_all_j].mean()), 6)},
    }


# Backward-compatible alias
eval_autobench_ood = eval_autobench_cv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--only-granite", action="store_true")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    data_dir = args.repo_root / "data_v5"
    out_dir = args.repo_root / "reports/v5"
    model_dir = args.repo_root / "archive/models_v5"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    granite_int8 = str(model_dir / "granite_107m_multi_int8.onnx")
    encoders = []
    if not args.only_granite:
        encoders.append(("arctic_xs_int8", OnnxMultiWindowEncoder("Snowflake/snowflake-arctic-embed-xs", "onnx/model_int8.onnx", prefix="Represent this sentence for searching relevant passages: ", max_len=512, threads=args.threads)))
    encoders.append(("granite_107m_multi_int8", OnnxMultiWindowEncoder("ibm-granite/granite-embedding-107m-multilingual", granite_int8, prefix="", max_len=512, threads=args.threads)))

    out_path = out_dir / "v5_routing_benchmark.json"
    all_reports = json.loads(out_path.read_text(encoding="utf-8")) if (args.only_granite and out_path.exists()) else {}
    extra_pools = [p for p in ("r2_openweight_budget", "wmo_routerbench_9") if (data_dir / p / "train.jsonl").exists()]

    for ename, enc in encoders:
        print(f"\n================ ENCODER: {ename} ================", flush=True)
        rep_f13, art_f13 = run_pool_benchmark("flagship_13", enc, data_dir=data_dir)
        rep_8b, art_8b = run_pool_benchmark("local_8b", enc, data_dir=data_dir)
        rep_ab = eval_autobench_cv(enc, data_dir=data_dir)
        entry = {"flagship_13": rep_f13, "local_8b": rep_8b, "autobench_2026": rep_ab}
        (model_dir / f"router_flagship13_{ename}.json").write_text(json.dumps(art_f13), encoding="utf-8")
        (model_dir / f"router_local8b_{ename}.json").write_text(json.dumps(art_8b), encoding="utf-8")
        if ename == "granite_107m_multi_int8":
            for ep in extra_pools:
                rep_ep, art_ep = run_pool_benchmark(ep, enc, data_dir=data_dir)
                entry[ep] = rep_ep
                (model_dir / f"router_{ep}_{ename}.json").write_text(json.dumps(art_ep), encoding="utf-8")
        all_reports[ename] = entry
        print(f"[{ename}] AutoBench CV hard_auc={rep_ab['synapsegate_v5_hard_auc']} vs len={rep_ab['raw_len_hard_auc']} | AUACC v5={rep_ab['pareto_auacc_v5']} vs len={rep_ab['pareto_auacc_raw_len']}", flush=True)
        for pkey, r in [(k, v) for k, v in entry.items() if k != "autobench_2026"]:
            print(f"  [{ename}/{pkey}] BestMid={r['baselines']['always_best_mid']} | BestAll={r['baselines']['always_best_overall']}")
            for row in r["scorecard"]:
                print(f"    {row['method']:42s} AUC={row['mean_model_auc']:.4f} AUACC={row['pareto_auacc']:.4f} | @98%All: perf={row['at_98pct_best_all_val_tuned']['perf']:.4f} save={row['at_98pct_best_all_val_tuned']['cost_saved_vs_best_all_pct']:+.1f}% | @Mid: dP={row['at_best_mid_val_tuned']['delta_vs_best_mid_pp']:+.2f}pp save={row['at_best_mid_val_tuned']['cost_saved_vs_best_mid_pct']:+.1f}%")

    out_path.write_text(json.dumps(all_reports, indent=2) + "\n", encoding="utf-8")
    print("\nSAVED reports/v5/v5_routing_benchmark.json", flush=True)


if __name__ == "__main__":
    main()
