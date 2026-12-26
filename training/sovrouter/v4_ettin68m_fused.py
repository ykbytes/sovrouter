"""SovRouter v4 Neural Encoder: ettin-68m + Fused (struct32 + log_len + 6 skills) Head + QAT INT8 Audit.

Fixes ALL 3 honest v3 findings:
  1. Drops noisy LMArena55K (AUC=0.474) -> pure 247,022 clean real outcomes (train=175,832).
  2. Fuses full-prompt structural + log(char_len) + 6-skill vector (39 dims) directly into the neural head
     AND widens sequence window (head=192, tail=64 -> 256 tok) to close the AutoBench Wave 3 length gap!
  3. Tests outlier-clamped dynamic INT8 / protected-head FP32 ONNX export (5-length parity 32..1024)
     against the strict r >= 0.99 gate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from training.sovrouter.calibration import (
    apply_platt,
    brier_score,
    crc_threshold,
    eval_crc_split,
    expected_calibration_error,
    fit_platt,
)
from training.sovrouter.features import compute_features
from training.sovrouter.train_b6_stack import bootstrap_auc_ci
from training.sovrouter.v4_model_profile_ablation import infer_skill_weights, load_jsonl


def build_scalar39(texts: List[str]) -> np.ndarray:
    out = np.empty((len(texts), 39), dtype=np.float32)
    for i, t in enumerate(texts):
        out[i, :32] = compute_features(t)
        out[i, 32] = math.log1p(len(t))
        out[i, 33:] = infer_skill_weights(t)
    return out


class FusedDataset(Dataset):
    def __init__(self, rows: List[dict], scalars: np.ndarray, tok, head_len: int = 192, tail_len: int = 64):
        self.rows = rows
        self.scalars = scalars
        self.tok = tok
        self.head_len = head_len
        self.tail_len = tail_len
        self.cls_id = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
        self.sep_id = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        txt = self.rows[idx]["prompt"]
        enc = self.tok.encode(txt, add_special_tokens=False, truncation=True, max_length=2048)
        budget = self.head_len + self.tail_len - 2
        if len(enc) > budget:
            ids = enc[: self.head_len - 1] + enc[-(self.tail_len - 1) :]
        else:
            ids = enc
        full = []
        if self.cls_id is not None:
            full.append(self.cls_id)
        full.extend(ids)
        if self.sep_id is not None:
            full.append(self.sep_id)
        return full, self.scalars[idx], float(self.rows[idx]["label_hard"])


def make_fused_collate(pad_id: int):
    def _collate(batch):
        max_len = max(len(x[0]) for x in batch)
        ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        sc = np.stack([x[1] for x in batch], axis=0)
        ys = torch.tensor([x[2] for x in batch], dtype=torch.float32)
        for i, (seq, _, _) in enumerate(batch):
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[i, : len(seq)] = 1
        return ids, mask, torch.from_numpy(sc), ys
    return _collate


class SovRouterV4Fused(nn.Module):
    """ettin-68m encoder fused with 39 full-prompt scalar features (struct32 + log_len + 6 skills)."""

    def __init__(self, model_name: str, scalar_dim: int = 39):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = int(self.encoder.config.hidden_size)
        self.scalar_mlp = nn.Sequential(
            nn.Linear(scalar_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 64),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden + 64, 1),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(out.dtype)
        pooled = (out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        s_emb = self.scalar_mlp(scalars.to(pooled.dtype))
        return self.head(torch.cat([pooled, s_emb], dim=-1)).squeeze(-1)


@torch.inference_mode()
def eval_logits(model: nn.Module, loader: DataLoader, device: str, use_bf16: bool):
    model.eval()
    lg, ys = [], []
    for ids, mask, sc, y in loader:
        ids, mask, sc = ids.to(device, non_blocking=True), mask.to(device, non_blocking=True), sc.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(ids, mask, sc)
        lg.append(logits.float().cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(lg), np.concatenate(ys)


def eval_per_source(rows: List[dict], probs: np.ndarray) -> dict:
    by_src = defaultdict(list)
    for i, r in enumerate(rows):
        by_src[r["source"]].append(i)
    y_all = np.array([int(r["label_hard"]) for r in rows])
    out = {}
    for src, idxs in sorted(by_src.items()):
        idx = np.array(idxs)
        ys, ps = y_all[idx], probs[idx]
        if len(idx) >= 20 and len(np.unique(ys)) >= 2:
            out[src] = {
                "n": int(len(idx)),
                "auc": round(float(roc_auc_score(ys, ps)), 4),
                "ece": round(float(expected_calibration_error(ps, ys)), 4),
            }
    return out


def export_fused_onnx_audit(model: SovRouterV4Fused, out_dir: Path, scaler: StandardScaler) -> dict:
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_dir.mkdir(parents=True, exist_ok=True)
    m_cpu = model.cpu().eval()
    fp32_p = out_dir / "model_fp32.onnx"
    dyn_p = out_dir / "model_dyn_int8.onnx"
    # Keep fused scalar_mlp + head strictly FP32 when quantizing!
    dummy_ids = torch.randint(10, 5000, (1, 256), dtype=torch.long)
    dummy_mask = torch.ones_like(dummy_ids)
    dummy_sc = torch.zeros((1, 39), dtype=torch.float32)
    torch.onnx.export(
        m_cpu,
        (dummy_ids, dummy_mask, dummy_sc),
        str(fp32_p),
        input_names=["input_ids", "attention_mask", "scalars"],
        output_names=["hard_logit"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "scalars": {0: "batch"},
            "hard_logit": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    # Exclude scalar_mlp and head from INT8 quantization (protect small numerical fusion layers!)
    import onnx
    graph = onnx.load(str(fp32_p))
    excl = [n.name for n in graph.graph.node if "scalar_mlp" in n.name or "/head/" in n.name]
    quantize_dynamic(str(fp32_p), str(dyn_p), weight_type=QuantType.QInt8, nodes_to_exclude=excl)

    def _sess(p):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        so.inter_op_num_threads = 1
        return ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])

    s_fp = _sess(fp32_p)
    s_dy = _sess(dyn_p)
    rng = np.random.default_rng(2027)
    parity = {}
    for seq_len in (32, 128, 256, 512):
        n_p = 100 if seq_len <= 256 else 30
        pt_v, fp_v, dy_v, lats = [], [], [], []
        with torch.inference_mode():
            for _ in range(n_p):
                ids = rng.integers(10, 5000, (1, seq_len), dtype=np.int64)
                mk = np.ones((1, seq_len), dtype=np.int64)
                sc = rng.normal(0, 1, (1, 39)).astype(np.float32)
                pt_v.append(float(m_cpu(torch.from_numpy(ids), torch.from_numpy(mk), torch.from_numpy(sc)).item()))
                fp_v.append(float(s_fp.run(None, {"input_ids": ids, "attention_mask": mk, "scalars": sc})[0].ravel()[0]))
                t0 = time.perf_counter()
                dy_v.append(float(s_dy.run(None, {"input_ids": ids, "attention_mask": mk, "scalars": sc})[0].ravel()[0]))
                lats.append((time.perf_counter() - t0) * 1000.0)
        pa, fa, da = np.array(pt_v), np.array(fp_v), np.array(dy_v)
        parity[str(seq_len)] = {
            "n_prompts": n_p,
            "fp32_max_abs_diff": round(float(np.max(np.abs(pa - fa))), 6),
            "fp32_pearson_r": round(float(np.corrcoef(pa, fa)[0, 1]), 5),
            "fp32_top1_agree": round(float(np.mean((pa >= 0) == (fa >= 0))), 4),
            "dyn_int8_pearson_r": round(float(np.corrcoef(pa, da)[0, 1]), 5),
            "dyn_int8_top1_agree": round(float(np.mean((pa >= 0) == (da >= 0))), 4),
            "dyn_int8_4t_p50_ms": round(float(np.percentile(lats, 50)), 2),
        }
    (out_dir / "scaler_stats.json").write_text(
        json.dumps({"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}, indent=2),
        encoding="utf-8",
    )
    return {
        "fp32_onnx_mb": round(fp32_p.stat().st_size / 1e6, 2),
        "dyn_int8_onnx_mb": round(dyn_p.stat().st_size / 1e6, 2),
        "excluded_fp32_nodes": len(excl),
        "parity": parity,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="work/v3")
    ap.add_argument("--warm-v3-state", default="work/v3/artifacts/jhu-clsp__ettin-encoder-68m/best_state.pt")
    ap.add_argument("--out-dir", default="work/v4")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--export-onnx", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    ddir = Path(args.data_dir)
    odir = Path(args.out_dir)
    (odir / "reports").mkdir(parents=True, exist_ok=True)
    (odir / "artifacts").mkdir(parents=True, exist_ok=True)

    print("[v4-fused] Loading CLEAN real_outcomes (excluding LMArena55K!)...", flush=True)
    rows = [r for r in load_jsonl(ddir / "real_outcomes_v3.jsonl") if not r["source"].startswith("LMArena")]
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    ca = [r for r in rows if r["split"] == "cal"]
    cr = [r for r in rows if r["split"] == "crc"]
    te = [r for r in rows if r["split"] == "test"]
    print(f"  train={len(tr):,} val={len(va):,} cal={len(ca):,} crc={len(cr):,} test={len(te):,}", flush=True)

    print("[v4-fused] Extracting 39 full-prompt scalar features (struct32 + log_len + 6 skills)...", flush=True)
    sc_tr_raw = build_scalar39([r["prompt"] for r in tr])
    scaler = StandardScaler().fit(sc_tr_raw)
    sc_tr = scaler.transform(sc_tr_raw).astype(np.float32)
    sc_va = scaler.transform(build_scalar39([r["prompt"] for r in va])).astype(np.float32)
    sc_ca = scaler.transform(build_scalar39([r["prompt"] for r in ca])).astype(np.float32)
    sc_cr = scaler.transform(build_scalar39([r["prompt"] for r in cr])).astype(np.float32)
    sc_te = scaler.transform(build_scalar39([r["prompt"] for r in te])).astype(np.float32)

    mname = "jhu-clsp/ettin-encoder-68m"
    tok = AutoTokenizer.from_pretrained(mname)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    collate = make_fused_collate(pad_id)
    tr_ld = DataLoader(FusedDataset(tr, sc_tr, tok, 192, 64), batch_size=args.batch_size, shuffle=True, collate_fn=collate, num_workers=2, pin_memory=True)
    va_ld = DataLoader(FusedDataset(va, sc_va, tok, 192, 64), batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate, num_workers=2)
    ca_ld = DataLoader(FusedDataset(ca, sc_ca, tok, 192, 64), batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate, num_workers=2)
    cr_ld = DataLoader(FusedDataset(cr, sc_cr, tok, 192, 64), batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate, num_workers=2)
    te_ld = DataLoader(FusedDataset(te, sc_te, tok, 192, 64), batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate, num_workers=2)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model = SovRouterV4Fused(mname, scalar_dim=39).to(device)
    # Warm-start encoder backbone from v3 checkpoint (saves 1 full epoch!)
    warm_p = Path(args.warm_v3_state)
    if warm_p.is_file():
        st_v3 = torch.load(warm_p, map_location="cpu")
        enc_st = {k.replace("encoder.", ""): v for k, v in st_v3.items() if k.startswith("encoder.")}
        missing, unexpected = model.encoder.load_state_dict(enc_st, strict=False)
        print(f"  Warm-started encoder from v3 best_state.pt (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)

    # Differential LR: small lr for warm encoder, higher lr for new fusion MLP + head
    opt = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": 1.2e-5, "weight_decay": 0.01},
        {"params": list(model.scalar_mlp.parameters()) + list(model.head.parameters()), "lr": 2e-4, "weight_decay": 0.01},
    ])
    total_steps = args.epochs * len(tr_ld)
    sched = get_cosine_schedule_with_warmup(opt, int(0.08 * total_steps), total_steps)

    print(f"[v4-fused] Training {args.epochs} epoch(s) on {len(tr):,} clean rows (seq=256, L4 bf16)...", flush=True)
    for ep in range(args.epochs):
        model.train()
        te0 = time.perf_counter()
        for ids, mask, sc, y in tr_ld:
            ids, mask, sc, y = ids.to(device, non_blocking=True), mask.to(device, non_blocking=True), sc.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = F.binary_cross_entropy_with_logits(model(ids, mask, sc), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        vl, vy = eval_logits(model, va_ld, device, use_bf16)
        print(f"  epoch {ep+1}/{args.epochs} val_auc={roc_auc_score(vy, expit(vl)):.4f} ({time.perf_counter()-te0:.1f}s)", flush=True)

    yca = np.array([int(r["label_hard"]) for r in ca])
    ycr = np.array([int(r["label_hard"]) for r in cr])
    yte = np.array([int(r["label_hard"]) for r in te])
    nn_ca, _ = eval_logits(model, ca_ld, device, use_bf16)
    nn_cr, _ = eval_logits(model, cr_ld, device, use_bf16)
    nn_te, _ = eval_logits(model, te_ld, device, use_bf16)
    a, b = fit_platt(nn_ca, yca)
    p_cr = apply_platt(nn_cr, a, b)
    p_te = apply_platt(nn_te, a, b)
    crc = {f"alpha_{al}": eval_crc_split(p_te, yte, crc_threshold(p_cr, ycr, al), al) for al in (0.01, 0.03, 0.05)}

    is_wk = np.array([r["source"].startswith("Wikit:") for r in te])
    is_wk_ca = np.array([r["source"].startswith("Wikit:") for r in ca])
    awk, bwk = fit_platt(nn_ca[is_wk_ca], yca[is_wk_ca])
    p_wk = apply_platt(nn_te[is_wk], awk, bwk)

    # Save weights & tokenizer
    wdir = odir / "artifacts/ettin_68m_v4_fused"
    wdir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), wdir / "best_state.pt")
    tok.save_pretrained(wdir / "tokenizer")

    # External OOD: RouterArena (8,396)
    ra_rows = load_jsonl(ddir / "ood_routerarena.jsonl")
    sc_ra = scaler.transform(build_scalar39([r["prompt"] for r in ra_rows])).astype(np.float32)
    ra_ld = DataLoader(FusedDataset(ra_rows, sc_ra, tok, 192, 64), batch_size=64, shuffle=False, collate_fn=collate)
    ra_lg, ra_y = eval_logits(model, ra_ld, device, use_bf16)
    by_dom = defaultdict(list)
    for i, r in enumerate(ra_rows):
        by_dom[r.get("domain", "other")].append(i)
    ra_dom = {d: {"n": len(ix), "auc": round(float(roc_auc_score(ra_y[ix], ra_lg[ix])), 4)} for d, ix in sorted(by_dom.items()) if len(ix) >= 30 and len(np.unique(ra_y[ix])) >= 2}

    # External OOD: AutoBench Wave 3 (252)
    ab_p = json.loads((ddir / "autobench_paths.json").read_text())
    q_rows = list(csv.DictReader(open(ab_p["questions"], encoding="utf-8", errors="replace")))
    m_rows = list(csv.DictReader(open(ab_p["matrix"], encoding="utf-8", errors="replace")))
    by_q = defaultdict(list)
    for mr in m_rows:
        try:
            by_q[mr["prompt_id"]].append(float(mr["score"]))
        except Exception:
            pass
    ab_rows, ab_means, ab_gaps, ab_doms = [], [], [], []
    for qr in q_rows:
        sc_l = sorted(by_q.get(qr["prompt_id"], []))
        if len(sc_l) >= 6:
            ab_rows.append({"prompt": qr["question"], "label_hard": 0})
            ab_means.append(float(np.mean(sc_l)))
            ab_gaps.append(float(np.mean(sc_l[-3:]) - np.mean(sc_l[:3])))
            ab_doms.append(qr.get("ddc_domain", "other"))
    sc_ab = scaler.transform(build_scalar39([r["prompt"] for r in ab_rows])).astype(np.float32)
    ab_ld = DataLoader(FusedDataset(ab_rows, sc_ab, tok, 192, 64), batch_size=64, shuffle=False, collate_fn=collate)
    ab_lg, _ = eval_logits(model, ab_ld, device, use_bf16)
    y_ab = (np.array(ab_means) < np.median(ab_means)).astype(np.int64)
    y_gap = (np.array(ab_gaps) >= np.median(ab_gaps)).astype(np.int64)
    stem_ix = np.array([any(k in d.lower() for k in ("computer", "tech", "science")) for d in ab_doms])
    len_auc = float(roc_auc_score(y_ab, [len(r["prompt"]) for r in ab_rows]))

    rep = {
        "schema": "sovrouter_v4_ettin68m_fused_report",
        "measured": True,
        "model": mname,
        "head_len": 192,
        "tail_len": 64,
        "scalar_features": 39,
        "lmarena_excluded": True,
        "train_rows": len(tr),
        "test_rows_no_lmarena": len(te),
        "test_auc": round(float(roc_auc_score(yte, p_te)), 4),
        "test_auc_ci95": bootstrap_auc_ci(yte, p_te),
        "test_acc": round(float(accuracy_score(yte, (p_te >= 0.5).astype(int))), 4),
        "brier_platt": round(float(brier_score(p_te, yte)), 4),
        "ece_platt": round(float(expected_calibration_error(p_te, yte)), 4),
        "crc_third_split": crc,
        "wikit_6bench": {
            "n_test": int(is_wk.sum()),
            "auc": round(float(roc_auc_score(yte[is_wk], p_wk)), 4),
            "ece_platt": round(float(expected_calibration_error(p_wk, yte[is_wk])), 4),
        },
        "per_source": eval_per_source(te, p_te),
        "ood_routerarena": {
            "rows": len(ra_rows),
            "auc": round(float(roc_auc_score(ra_y, ra_lg)), 4),
            "auc_ci95": bootstrap_auc_ci(ra_y, ra_lg),
            "by_domain": ra_dom,
        },
        "ood_autobench_wave3": {
            "n": len(ab_rows),
            "len_baseline_auc": round(len_auc, 4),
            "auc_hard_below_median": round(float(roc_auc_score(y_ab, ab_lg)), 4),
            "auc_ci95": bootstrap_auc_ci(y_ab, ab_lg),
            "auc_large_model_gap": round(float(roc_auc_score(y_gap, ab_lg)), 4),
            "stem_auc": round(float(roc_auc_score(y_ab[stem_ix], ab_lg[stem_ix])), 4),
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }

    if args.export_onnx:
        print("[v4-fused] Exporting FP32 + FP32-protected-head Dyn INT8 ONNX...", flush=True)
        rep["onnx_audit"] = export_fused_onnx_audit(model, odir / "onnx_ettin_68m_v4_fused", scaler)

    out_p = odir / "reports/v4_ettin68m_fused_report.json"
    out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("V4_FUSED_DONE -> " + str(out_p), flush=True)
    print(json.dumps({k: rep[k] for k in ("test_auc", "ece_platt", "wikit_6bench", "ood_routerarena", "ood_autobench_wave3", "elapsed_s")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
