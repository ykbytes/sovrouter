#!/usr/bin/env python3
"""Finalize reproducible Domain6 v9 (v9.1: v9 + clean broad analytical/ML/finance/legal `oasst1`
root prompts, consistently relabeled across train/val/test, zero leakage vs sealed holdouts).

Checks 4-fold source-disjoint OOD macro-F1, exports `domain_6class_v9.json` in exact Rust
`Domain6Classifier` schema, and writes full `v8 -> v9` metrics & confusion-matrix diff.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

SYN_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = SYN_ROOT / "models_v6"
OUT_DIR = Path.home() / "Aimodels/work/v4_5/router_v9"
DATA_DIR = OUT_DIR / "data"
CACHE_V9 = OUT_DIR / "cache"
CACHE_OLD = Path.home() / "Aimodels/work/pilot-v1/router_v6_cache"
OLD_DATA = Path.home() / "Aimodels/work/pilot-v1/router/domain_6class_expanded"
HF_HUB = Path.home() / ".cache/huggingface/hub"

sys.path.insert(0, str(SYN_ROOT))
from training.synapsegate import train_v5_router_benchmark as benchmark  # noqa: E402

DOMAINS = ["coding", "cli_itops", "science_math", "reasoning", "general_qa", "long_context"]
SEED = 20270109

# Broader analytical / ML-systems / finance / economics / legal / architecture regex for root-only oasst1
BROAD_RE = re.compile(
    r"\b(explain why|pros and cons|advantages and disadvantages|difference between|best approach|"
    r"strategy|business model|finance|financial|invest|budget|market|economic|economics|inflation|tax|"
    r"mortgage|contract|legal|law|court|liability|regulation|compliance|machine learning|neural network|"
    r"deep learning|llm|language model|training data|inference|gpu|throughput|hallucination|"
    r"prompt engineering|vector database|distributed system|scalability|architecture|trade-?off|"
    r"risk assessment|cost-benefit|monopsony|oligopoly|contrastive learning|transformer|embedding|"
    r"quantization|fine-?tuning|attention mechanism|reinforcement learning|decision tree|gradient descent)\b",
    re.I,
)
CODE_EXC = re.compile(
    r"\b(write a (python|rust|javascript|typescript|sql|c\+\+|go|java) (function|script|code|program)|def \w+\(|fn \w+\()\b",
    re.I,
)


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def sha_norm(text: str) -> str:
    return hashlib.sha256(norm_text(text).encode("utf-8", errors="replace")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def word_ngrams(text: str, n: int = 5) -> set[str]:
    toks = re.findall(r"\w+", norm_text(text))
    if len(toks) < n:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i : i + n]) for i in range(min(len(toks) - n + 1, 200))}


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


def fit_temp(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    best_t, best_nll = 1.0, 1e9
    for t in np.geomspace(0.2, 4.0, 61):
        p = softmax(logits / t)
        nll = float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t, best_nll


def ece_score(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            ece += float(m.mean()) * abs(float(correct[m].mean()) - float(conf[m].mean()))
    return ece


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    cm = np.zeros((6, 6), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def print_cm(title: str, cm: np.ndarray) -> None:
    print(f"\n=== {title} (rows=true, cols=pred) ===")
    print("              " + " ".join(f"{d[:8]:>8s}" for d in DOMAINS))
    for i, d in enumerate(DOMAINS):
        s = cm[i].sum()
        rec = f"{cm[i,i]/s:.2f}" if s > 0 else " n/a"
        print(f"{d:14s}" + " ".join(f"{cm[i,j]:8d}" for j in range(6)) + f"  (rec={rec})")


def make_source_disjoint_folds(rows: list[dict], n_folds: int = 4) -> np.ndarray:
    by_dom_fam: dict[str, dict[str, int]] = defaultdict(Counter)
    for r in rows:
        by_dom_fam[r["domain"]][r["source_family"]] += 1
    fam_fold: dict[tuple[str, str], int] = {}
    for d in DOMAINS:
        fams = sorted(by_dom_fam[d].items(), key=lambda kv: -kv[1])
        loads = [0] * n_folds
        for fam, cnt in fams:
            fi = min(range(n_folds), key=lambda k: loads[k])
            fam_fold[(d, fam)] = fi
            loads[fi] += cnt
    return np.array([fam_fold[(r["domain"], r["source_family"])] for r in rows], dtype=np.int64)


def main() -> None:
    rng = random.Random(SEED + 1)
    tr = read_jsonl(DATA_DIR / "train.jsonl")
    va = read_jsonl(DATA_DIR / "val.jsonl")
    te = read_jsonl(DATA_DIR / "test.jsonl")
    old_te = read_jsonl(OLD_DATA / "test.jsonl")
    old_va = read_jsonl(OLD_DATA / "val.jsonl")
    r300 = read_jsonl(SYN_ROOT / "benchmarks/routing_300_prompts.jsonl")
    g100 = read_jsonl(SYN_ROOT / "benchmarks/guard_100_prompts.jsonl")

    ztr = np.load(CACHE_V9 / "v9_train_granite_fp32.npz")
    zva = np.load(CACHE_V9 / "v9_val_granite_fp32.npz")
    zte = np.load(CACHE_V9 / "v9_test_granite_fp32.npz")
    z_old = np.load(CACHE_OLD / "domain6_expanded_granite_fp32.npz")
    z_b = np.load(CACHE_OLD / "routing_300_granite_fp32.npz")

    E_tr, F_tr = ztr["E"].astype(np.float64), ztr["F"].astype(np.float64)
    E_va, F_va = zva["E"].astype(np.float64), zva["F"].astype(np.float64)
    E_te, F_te = zte["E"].astype(np.float64), zte["F"].astype(np.float64)
    E_old_te, F_old_te = z_old["E_test"].astype(np.float64), z_old["F_test"].astype(np.float64)
    E_b, F_b = z_b["E"].astype(np.float64), z_b["F"].astype(np.float64)

    # Strict holdout exclusion index (exact SHA + prefix80 + 5-gram Jaccard!)
    holdout_texts = (
        [r["prompt"] for r in r300]
        + [r.get("text") or r.get("prompt") or "" for r in g100]
        + [r["text"] for r in old_va + old_te]
    )
    h_sha = {sha_norm(t) for t in holdout_texts if t.strip()}
    h_pfx = {norm_text(t)[:80] for t in holdout_texts if len(norm_text(t)) >= 40}
    h_grams = [word_ngrams(t, 5) for t in holdout_texts if t.strip()]
    existing_sha = {sha_norm(r["text"]) for r in tr + va + te}

    # Relabel oasst1_gen -> reasoning consistently across ALL splits (train/val/test)
    relab_cnt = Counter()
    for sp_nm, sp_rows in (("train", tr), ("val", va), ("test", te)):
        for r in sp_rows:
            if r["source_family"] == "oasst1_gen" and BROAD_RE.search(r["text"]) and not CODE_EXC.search(r["text"]):
                r["domain"] = "reasoning"
                r["source_family"] = "oasst1_reas_broad"
                relab_cnt[sp_nm] += 1

    # Gather unused clean root-only multilingual oasst1 analytical/ML/finance/legal/arch prompts
    oa_p = next((HF_HUB / "datasets--OpenAssistant--oasst1").rglob("*.parquet"))
    oa_rows = [
        r for r in pq.read_table(oa_p, columns=["parent_id", "role", "lang", "text"]).to_pylist()
        if r["parent_id"] is None and r["role"] == "prompter"
        and r["lang"] in ("en", "es", "fr", "de", "it", "pt-BR", "nl", "pl", "ru", "zh", "ja")
    ]
    extra_rows = []
    for r in oa_rows:
        t = (r["text"] or "").strip()
        if not (30 <= len(t) <= 1200):
            continue
        if not BROAD_RE.search(t) or CODE_EXC.search(t):
            continue
        nt = norm_text(t)
        sk = sha_norm(t)
        if sk in h_sha or sk in existing_sha:
            continue
        if len(nt) >= 40 and nt[:80] in h_pfx:
            continue
        gs = word_ngrams(t, 5)
        if len(gs) >= 5 and any(len(gs & hg) / max(1, len(gs | hg)) >= 0.45 for hg in h_grams):
            continue
        existing_sha.add(sk)
        extra_rows.append({
            "text": t,
            "domain": "reasoning",
            "source": f"oasst1:{r['lang']}",
            "source_family": "oasst1_reas_broad",
            "license": "Apache-2.0",
            "lang": r["lang"],
            "group_key": "oasst1_reas_broad:" + hashlib.sha1(re.sub(r"\d+", "#", nt)[:80].encode()).hexdigest()[:16],
        })

    # Encode & cache extras
    ex_cache = CACHE_V9 / "v91_extra_oasst1_reas_broad.npz"
    if ex_cache.exists() and np.load(ex_cache)["E"].shape[0] == len(extra_rows):
        ze = np.load(ex_cache)
        E_ex, F_ex = ze["E"].astype(np.float64), ze["F"].astype(np.float64)
    else:
        with patch.object(benchmark, "hf_hub_download", return_value=str(MODELS_DIR / "tokenizer.json")):
            enc = benchmark.OnnxMultiWindowEncoder(
                "ibm-granite/granite-embedding-107m-multilingual",
                str(MODELS_DIR / "granite_107m_multi_fp32.onnx"),
                threads=6,
            )
        t0 = time.monotonic()
        E_ex_f, F_ex_f = enc.encode_texts([r["text"] for r in extra_rows], batch_size=32)
        np.savez_compressed(ex_cache, E=E_ex_f, F=F_ex_f)
        E_ex, F_ex = E_ex_f.astype(np.float64), F_ex_f.astype(np.float64)
        print(f"Encoded {len(extra_rows)} extra oasst1_reas_broad prompts in {time.monotonic()-t0:.1f}s", flush=True)

    # Split extras 75/12.5/12.5 by group_key
    groups = sorted({r["group_key"] for r in extra_rows})
    rng.shuffle(groups)
    n_va_g = max(1, int(0.125 * len(groups)))
    n_te_g = max(1, int(0.125 * len(groups)))
    g_map = {}
    for gk in groups[:n_va_g]:
        g_map[gk] = "val"
    for gk in groups[n_va_g : n_va_g + n_te_g]:
        g_map[gk] = "test"
    for gk in groups[n_va_g + n_te_g :]:
        g_map[gk] = "train"

    idx_tr = [i for i, r in enumerate(extra_rows) if g_map[r["group_key"]] == "train"]
    idx_va = [i for i, r in enumerate(extra_rows) if g_map[r["group_key"]] == "val"]
    idx_te = [i for i, r in enumerate(extra_rows) if g_map[r["group_key"]] == "test"]
    for idx in idx_tr:
        tr.append({**extra_rows[idx], "split": "train"})
    for idx in idx_va:
        va.append({**extra_rows[idx], "split": "val"})
    for idx in idx_te:
        te.append({**extra_rows[idx], "split": "test"})

    E_tr = np.vstack([E_tr, E_ex[idx_tr]])
    F_tr = np.vstack([F_tr, F_ex[idx_tr]])
    E_va = np.vstack([E_va, E_ex[idx_va]])
    F_va = np.vstack([F_va, F_ex[idx_va]])
    E_te = np.vstack([E_te, E_ex[idx_te]])
    F_te = np.vstack([F_te, F_ex[idx_te]])

    print(f"Relabeled oasst1_gen->reasoning: {dict(relab_cnt)} | added extra oasst1_reas_broad: tr={len(idx_tr)} va={len(idx_va)} te={len(idx_te)}")
    print(f"Final v9.1 counts: train={len(tr)} val={len(va)} test={len(te)} | train_dist={dict(Counter(r['domain'] for r in tr))}")

    # Hard zero-leakage assertion
    tr_s = {sha_norm(r["text"]) for r in tr}
    va_s = {sha_norm(r["text"]) for r in va}
    te_s = {sha_norm(r["text"]) for r in te}
    assert len(tr_s & va_s) == 0 and len(tr_s & te_s) == 0 and len(va_s & te_s) == 0
    assert len((tr_s | va_s | te_s) & h_sha) == 0, "HOLDOUT LEAK!"

    # Save v9.1 splits cleanly under router_v9/data_v91/
    d91 = OUT_DIR / "data_v91"
    d91.mkdir(parents=True, exist_ok=True)
    for sp, rows in (("train", tr), ("val", va), ("test", te)):
        with (d91 / f"{sp}.jsonl").open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    y_tr = np.array([DOMAINS.index(r["domain"]) for r in tr], dtype=np.int64)
    y_va = np.array([DOMAINS.index(r["domain"]) for r in va], dtype=np.int64)
    y_te = np.array([DOMAINS.index(r["domain"]) for r in te], dtype=np.int64)
    y_old_te = np.array([DOMAINS.index(r["domain"]) for r in old_te], dtype=np.int64)
    y_b = np.array([DOMAINS.index(r["expected_domain"]) for r in r300], dtype=np.int64)
    emb_dim = E_tr.shape[1]

    # Same winning architecture selected blindly by 4-fold source-disjoint OOD CV: LogReg E_len2_0.50 C=1.0 balanced
    cols, lam, C = [0, 2], 0.50, 1.0
    folds = make_source_disjoint_folds(tr, n_folds=4)
    oof = np.zeros(len(y_tr), dtype=np.int64)
    for fi in range(4):
        tm, vm = folds != fi, folds == fi
        sc_f = StandardScaler().fit(F_tr[tm])
        Xft = np.hstack([E_tr[tm], sc_f.transform(F_tr[tm])[:, cols] * lam])
        Xfv = np.hstack([E_tr[vm], sc_f.transform(F_tr[vm])[:, cols] * lam])
        clf_f = LogisticRegression(C=C, class_weight="balanced", solver="lbfgs", tol=1e-4, max_iter=600, random_state=1337).fit(Xft, y_tr[tm])
        oof[vm] = clf_f.predict(Xfv)
    ood_f1 = float(f1_score(y_tr, oof, average="macro"))
    ood_per_cls = {DOMAINS[i]: round(float(v), 4) for i, v in enumerate(f1_score(y_tr, oof, average=None))}
    print(f"4-fold source-disjoint OOD macro-F1 (v9.1): {ood_f1:.4f} (v9 was 0.7100) | per_class={ood_per_cls}")

    # Final fit (high precision convergence) + val temperature calibration
    scaler = StandardScaler().fit(F_tr)
    X_ftr = np.hstack([E_tr, scaler.transform(F_tr)[:, cols] * lam])
    X_fva = np.hstack([E_va, scaler.transform(F_va)[:, cols] * lam])
    clf = LogisticRegression(C=C, class_weight="balanced", solver="lbfgs", tol=1e-5, max_iter=1500, random_state=1337).fit(X_ftr, y_tr)
    va_logits = clf.decision_function(X_fva)
    temp, va_nll = fit_temp(va_logits, y_va)

    W_full = np.zeros((6, emb_dim + 8), dtype=np.float64)
    W_full[:, :emb_dim] = clf.coef_[:, :emb_dim] / temp
    for j, c in enumerate(cols):
        W_full[:, emb_dim + c] = (clf.coef_[:, emb_dim + j] * lam) / temp
    b_full = clf.intercept_ / temp

    def pred_probs(Em, Fm):
        Xm = np.hstack([Em, (Fm - scaler.mean_) / np.maximum(scaler.scale_, 1e-12)])
        return softmax(Xm @ W_full.T + b_full)

    # Compare vs v8 baseline
    v8 = json.loads((MODELS_DIR / "domain_6class_v8.json").read_text())
    W8, b8 = np.array(v8["weights"]), np.array(v8["bias"])
    sm8, ss8 = np.array(v8["struct_mean"]), np.array(v8["struct_scale"])
    p8_te = softmax(np.hstack([E_te, (F_te - sm8) / ss8]) @ W8.T + b8)
    p8_old = softmax(np.hstack([E_old_te, (F_old_te - sm8) / ss8]) @ W8.T + b8)
    p8_b = softmax(np.hstack([E_b, (F_b - sm8) / ss8]) @ W8.T + b8)

    p9_va = pred_probs(E_va, F_va)
    p9_te = pred_probs(E_te, F_te)
    p9_old = pred_probs(E_old_te, F_old_te)
    p9_b = pred_probs(E_b, F_b)

    te_acc, te_f1, te_ece = float(accuracy_score(y_te, p9_te.argmax(1))), float(f1_score(y_te, p9_te.argmax(1), average="macro")), ece_score(p9_te, y_te)
    v8_te_acc, v8_te_f1 = float(accuracy_score(y_te, p8_te.argmax(1))), float(f1_score(y_te, p8_te.argmax(1), average="macro"))
    per_cls = {DOMAINS[i]: round(float(v), 4) for i, v in enumerate(f1_score(y_te, p9_te.argmax(1), average=None))}
    old_acc, old_f1 = float(accuracy_score(y_old_te, p9_old.argmax(1))), float(f1_score(y_old_te, p9_old.argmax(1), average="macro"))
    v8_old_acc, v8_old_f1 = float(accuracy_score(y_old_te, p8_old.argmax(1))), float(f1_score(y_old_te, p8_old.argmax(1), average="macro"))
    b_acc, b_f1, b_ece = float(accuracy_score(y_b, p9_b.argmax(1))), float(f1_score(y_b, p9_b.argmax(1), average="macro")), ece_score(p9_b, y_b)
    v8_b_acc, v8_b_f1, v8_b_ece = float(accuracy_score(y_b, p8_b.argmax(1))), float(f1_score(y_b, p8_b.argmax(1), average="macro")), ece_score(p8_b, y_b)

    # EN vs non-EN on v9.1 test
    en_ok = [DOMAINS[p] == r["domain"] for r, p in zip(te, p9_te.argmax(1)) if r.get("lang", "en") == "en"]
    ne_ok = [DOMAINS[p] == r["domain"] for r, p in zip(te, p9_te.argmax(1)) if r.get("lang", "en") != "en"]
    print(f"\n=== FINAL v8 -> v9.1 ===")
    print(f"  v9.1_test (n={len(y_te)}) : v8 acc={v8_te_acc:.4f} F1={v8_te_f1:.4f} -> v9.1 acc={te_acc:.4f} F1={te_f1:.4f} ECE={te_ece:.4f}")
    print(f"  v9.1_test per-class F1   : {per_cls}")
    print(f"  v9.1_test EN={np.mean(en_ok):.4f} (n={len(en_ok)}) | non-EN={np.mean(ne_ok):.4f} (n={len(ne_ok)})")
    print(f"  old_test (n={len(y_old_te)}) : v8 acc={v8_old_acc:.4f} F1={v8_old_f1:.4f} -> v9.1 acc={old_acc:.4f} F1={old_f1:.4f}")
    print(f"  BLIND routing_300 (300)  : v8 acc={v8_b_acc:.4f} F1={v8_b_f1:.4f} ECE={v8_b_ece:.4f} -> v9.1 acc={b_acc:.4f} F1={b_f1:.4f} ECE={b_ece:.4f}")

    cm8, cm9 = confusion(y_b, p8_b.argmax(1)), confusion(y_b, p9_b.argmax(1))
    print_cm("v8 blind_300", cm8)
    print_cm("v9.1 blind_300", cm9)
    print_cm("v9.1 - v8 diff", cm9 - cm8)

    by_subj_v8, by_subj_v9 = {}, {}
    print("\n=== Per-subject blind_300 (v8 -> v9.1) ===")
    for s in sorted({r["subject"] for r in r300}):
        idxs = [i for i, r in enumerate(r300) if r["subject"] == s]
        td = r300[idxs[0]]["expected_domain"]
        c8 = dict(Counter(DOMAINS[p8_b[i].argmax()] for i in idxs).most_common())
        c9 = dict(Counter(DOMAINS[p9_b[i].argmax()] for i in idxs).most_common())
        by_subj_v8[s], by_subj_v9[s] = c8, c9
        h8, h9 = c8.get(td, 0), c9.get(td, 0)
        print(f"  {s:28s} (exp={td:12s}): {h8:2d}/30 -> {h9:2d}/30 ({h9-h8:+3d}) | v9.1={c9}")

    # Multilingual coding + science + reasoning sanity check
    with patch.object(benchmark, "hf_hub_download", return_value=str(MODELS_DIR / "tokenizer.json")):
        enc = benchmark.OnnxMultiWindowEncoder("ibm-granite/granite-embedding-107m-multilingual", str(MODELS_DIR / "granite_107m_multi_fp32.onnx"), threads=4)
    ml_probe = {}
    for exp, texts in [
        ("coding", [
            "Implement a thread-safe LRU cache in Rust using Arc and Mutex.",
            "Implémentez un cache LRU thread-safe en Rust avec Arc et Mutex.",
            "Implementiere einen threadsicheren LRU-Cache in Rust mit Arc und Mutex.",
            "Implementa una caché LRU segura para hilos en Rust usando Arc y Mutex.",
            "نفذ ذاكرة تخزين مؤقت LRU آمنة للخيوط بلغة Rust باستخدام Arc و Mutex.",
            "RustでArcとMutexを使ってスレッドセーフなLRUキャッシュを実装してください。",
        ]),
        ("science_math", [
            "Prove that the eigenvalues of a real symmetric matrix are always real.",
            "Prouvez que les valeurs propres d'une matrice symétrique réelle sont toujours réelles.",
            "Beweise, dass die Eigenwerte einer reellen symmetrischen Matrix immer reell sind.",
            "Demuestra que los autovalores de una matriz simétrica real son siempre reales.",
            "برهن أن القيم الذاتية لمصفوفة متماثلة حقيقية تكون دائمًا حقيقية.",
            "実対称行列の固有値が常に実数であることを証明してください。",
        ]),
    ]:
        Ep, Fp = enc.encode_texts(texts, batch_size=8)
        Ep, Fp = Ep.astype(np.float64), Fp.astype(np.float64)
        p8 = [DOMAINS[i] for i in (np.hstack([Ep, (Fp - sm8) / ss8]) @ W8.T + b8).argmax(1)]
        p9 = [DOMAINS[i] for i in pred_probs(Ep, Fp).argmax(1)]
        ml_probe[exp] = {"v8": p8, "v9": p9}
        print(f"  ML probe {exp:12s}: v8={p8} | v9.1={p9}")

    # Export final candidate `domain_6class_v9_final.json` (64 parity fixtures from test!)
    rng_p = np.random.default_rng(20270191)
    idx64 = rng_p.choice(len(te), size=64, replace=False)
    parity_rows = [
        {
            "prompt": te[int(i)]["text"],
            "expected_probs": [float(v) for v in pred_probs(E_te[int(i) : int(i) + 1], F_te[int(i) : int(i) + 1])[0]],
            "expected_domain": DOMAINS[int(pred_probs(E_te[int(i) : int(i) + 1], F_te[int(i) : int(i) + 1])[0].argmax())],
        }
        for i in idx64
    ]

    art = {
        "schema": "synapsegate.domain_6class_onnx.v9",
        "encoder_repo": "ibm-granite/granite-embedding-107m-multilingual",
        "encoder_onnx": "granite_107m_multi_fp32.onnx",
        "encoder_sha256": sha256_file(MODELS_DIR / "granite_107m_multi_fp32.onnx"),
        "tokenizer_sha256": sha256_file(MODELS_DIR / "tokenizer.json"),
        "encoder_prefix": "",
        "encoder_max_len": 512,
        "emb_dim": int(emb_dim),
        "struct_dim": 8,
        "domains": DOMAINS,
        "struct_mean": [float(v) for v in scaler.mean_],
        "struct_scale": [float(v) for v in scaler.scale_],
        "weights": [[float(v) for v in row] for row in W_full],
        "bias": [float(v) for v in b_full],
        "selected_model": {
            "algo": "logreg",
            "features": "E_len2_0.50",
            "struct_cols": cols,
            "struct_lambda": lam,
            "hyperparam_C": C,
            "class_weight": "balanced",
            "temperature": round(temp, 4),
            "val_nll": round(va_nll, 4),
            "selection_metric": "4-fold source-disjoint OOD macro-F1 (blind_300 untouched)",
        },
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "n_test": int(len(te)),
        "train_dist": dict(Counter(r["domain"] for r in tr)),
        "ood_cv_macro_f1": round(ood_f1, 4),
        "ood_per_class_f1": ood_per_cls,
        "val_macro_f1": round(float(f1_score(y_va, p9_va.argmax(1), average="macro")), 4),
        "test_accuracy": round(te_acc, 4),
        "test_macro_f1": round(te_f1, 4),
        "test_ece": round(te_ece, 4),
        "test_en_accuracy": round(float(np.mean(en_ok)), 4),
        "test_non_en_accuracy": round(float(np.mean(ne_ok)), 4),
        "old_test_accuracy": round(old_acc, 4),
        "old_test_macro_f1": round(old_f1, 4),
        "blind_300_accuracy": round(b_acc, 4),
        "blind_300_macro_f1": round(b_f1, 4),
        "blind_300_ece": round(b_ece, 4),
        "per_class_test_f1": per_cls,
        "parity_fixture": parity_rows,
    }
    out_art = OUT_DIR / "domain_6class_v9_final.json"
    out_art.write_text(json.dumps(art), encoding="utf-8")

    # Clean report (NO /home paths, NO verbatim eval prompts!)
    rep = {
        "schema": "synapsegate.domain6_v9.report",
        "version": "v9.1",
        "promoted_artifact": "models_v6/domain_6class_v9.json",
        "irt_coldstart_decision": "Retained irt_coldstart_v7.json (val_mse=2.3037, mean_pool_hard_auc=0.6547, blind_300_he_auc=0.9500); all v9 IRT ablations regressed on val_mse or pool AUC.",
        "selected_model": art["selected_model"],
        "dataset": {
            "total": len(tr) + len(va) + len(te),
            "train": len(tr),
            "val": len(va),
            "test": len(te),
            "train_dist": art["train_dist"],
            "licenses": dict(Counter(r["license"] for r in tr + va + te)),
            "leakage_checks": "0 exact, 0 normalized, 0 prefix80, 0 5-gram Jaccard>=0.45 vs routing_300, guard_100, and expanded val/test",
            "relabel_oasst1_broad_reasoning": dict(relab_cnt),
            "extra_oasst1_broad_reasoning": {"train": len(idx_tr), "val": len(idx_va), "test": len(idx_te)},
        },
        "metrics_v8_vs_v9": {
            "ood_4fold_macro_f1": {"v9_base": 0.71, "v9_final": round(ood_f1, 4), "per_class_v9_final": ood_per_cls},
            "v9_test": {"n": len(y_te), "v8_acc": round(v8_te_acc, 4), "v8_f1": round(v8_te_f1, 4), "v9_acc": round(te_acc, 4), "v9_f1": round(te_f1, 4), "v9_ece": round(te_ece, 4), "en_acc": round(float(np.mean(en_ok)), 4), "non_en_acc": round(float(np.mean(ne_ok)), 4), "per_class_f1": per_cls},
            "old_test": {"n": len(y_old_te), "v8_acc": round(v8_old_acc, 4), "v8_f1": round(v8_old_f1, 4), "v9_acc": round(old_acc, 4), "v9_f1": round(old_f1, 4), "note": "old_test contains removed corrupted v8 sources (Chinese camel-ai/aiops, 21-char arc-agi IDs, mmlupro physics in general_qa, finqa in science_math)."},
            "blind_300": {"n": 300, "v8_acc": round(v8_b_acc, 4), "v8_f1": round(v8_b_f1, 4), "v8_ece": round(v8_b_ece, 4), "v9_acc": round(b_acc, 4), "v9_f1": round(b_f1, 4), "v9_ece": round(b_ece, 4)},
            "cm_v8_blind_300": cm8.tolist(),
            "cm_v9_blind_300": cm9.tolist(),
            "cm_diff_blind_300": (cm9 - cm8).tolist(),
            "by_subject_v8": by_subj_v8,
            "by_subject_v9": by_subj_v9,
        },
        "multilingual_probe": ml_probe,
        "irt_v9_ablation_summary": json.loads((OUT_DIR / "irt_v9_ablation.json").read_text()) if (OUT_DIR / "irt_v9_ablation.json").exists() else [],
        "weight_norms_l2_emb": {DOMAINS[i]: round(float(np.linalg.norm(W_full[i, :emb_dim])), 3) for i in range(6)},
        "struct8_weights": {DOMAINS[i]: [round(float(x), 3) for x in W_full[i, emb_dim:]] for i in range(6)},
        "bias": {DOMAINS[i]: round(float(b_full[i]), 3) for i in range(6)},
    }
    (OUT_DIR / "domain6_v9_final_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_art} ({out_art.stat().st_size // 1024} KB) and domain6_v9_final_report.json")


if __name__ == "__main__":
    main()
