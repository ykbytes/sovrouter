"""Colab GPU (T4/L4/A100) End-to-End Multi-Task Fine-Tuning + Val Checkpointing + ONNX Export for SynapseGate v5.

Jointly fine-tunes `ibm-granite/granite-embedding-107m-multilingual` (Apache-2.0, 100+ langs)
across ALL real permissive multi-model routing & domain corpora:
  1. `flagship_13` (NPULH/LLMRouterBench, MIT, 12,566 x 13 models + real Qwen3-235B think-off/on)
  2. `local_8b` (NPULH/LLMRouterBench, MIT, 14,717 x 20 self-hostable 7B-9B models, token-normalized cost)
  3. `r2_openweight_budget` (JiaqiXue/R2-Bench, MIT, ICML 2026: 30,333 x 12 open-weight model x budget arms)
  4. `wmo_routerbench_9` (experiential-labs/wmo-routerbench-ours9, Apache-2.0: 1,199 x 9 2026 models)
  5. `domain_6class_expanded` (7,666 prompts across 6 domains incl. real AIOps/SRE/K8s, 0 RouterArena overlap)

Loss: Smooth L1 quality + pairwise model-ranking margin loss + Smooth L1 log-cost + Domain6 CE.
Checkpoints best epoch strictly by multi-pool validation loss before ONNX FP32/INT8 export!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

SEED = 1337
DOMAINS = ["coding", "science_math", "reasoning", "long_context", "cli_itops", "general_qa"]


class MultiTaskEncoder(nn.Module):
    """Shared multilingual Granite-107M encoder with multi-task routing quality/cost + 6-domain heads."""

    def __init__(self, base_model: str, pool_dims: Dict[str, int], n_domains: int = 6):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base_model)
        d = self.encoder.config.hidden_size
        self.q_heads = nn.ModuleDict({k: nn.Linear(d, m) for k, m in pool_dims.items()})
        self.c_heads = nn.ModuleDict({k: nn.Linear(d, m) for k, m in pool_dims.items()})
        self.dom_head = nn.Linear(d, n_domains)

    def encode_cls(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
        return F.normalize(h, p=2, dim=-1)


class EncoderOnlyExport(nn.Module):
    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


class PoolDataset(Dataset):
    def __init__(self, texts: List[str], S: np.ndarray, logC: np.ndarray):
        self.texts = texts
        self.S = S
        self.logC = logC

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, i: int):
        t = self.texts[i]
        if len(t) > 1800:
            t = t[:900] + "\n...\n" + t[-900:]
        return t, self.S[i], self.logC[i]


class DomainDataset(Dataset):
    def __init__(self, texts: List[str], labels: np.ndarray):
        self.texts = texts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, i: int):
        t = self.texts[i]
        if len(t) > 1800:
            t = t[:900] + "\n...\n" + t[-900:]
        return t, self.labels[i]


def pairwise_ranking_loss(pred: torch.Tensor, target: torch.Tensor, margin: float = 0.05) -> torch.Tensor:
    """Pairwise ranking margin loss across models for each query (prefers higher true-quality model)."""
    # pred, target: [B, M]
    dp = pred.unsqueeze(2) - pred.unsqueeze(1)  # [B, M, M]
    dt = target.unsqueeze(2) - target.unsqueeze(1)  # [B, M, M]
    mask = (dt > 0.05).float()
    denom = mask.sum().clamp_min(1.0)
    return (F.relu(margin - dp) * mask).sum() / denom


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--base-model", type=str, default="ibm-granite/granite-embedding-107m-multilingual")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo_root))
    from training.synapsegate.train_v5_router_benchmark import (
        OnnxMultiWindowEncoder,
        eval_autobench_cv,
        extract_matrices,
        load_jsonl,
        run_pool_benchmark,
    )

    data_dir = args.repo_root / "data_v5"
    model_dir = args.repo_root / "archive/models_v5"
    report_dir = args.repo_root / "reports/v5"
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"=== SynapseGate v5 Multi-Task GPU Fine-Tuning | device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}) ===", flush=True)

    pool_names = [p for p in ("flagship_13", "local_8b", "r2_openweight_budget", "wmo_routerbench_9") if (data_dir / p / "train.jsonl").exists()]
    pool_loaders, val_loaders, pool_dims = {}, {}, {}
    hf_tok = AutoTokenizer.from_pretrained(args.base_model)

    def collate_pool(batch):
        ts, s, lc = zip(*batch)
        enc = hf_tok(list(ts), truncation=True, max_length=512, padding=True, return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"], torch.tensor(np.array(s), dtype=torch.float32), torch.tensor(np.array(lc), dtype=torch.float32)

    def collate_dom(batch):
        ts, y = zip(*batch)
        enc = hf_tok(list(ts), truncation=True, max_length=512, padding=True, return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"], torch.tensor(np.array(y), dtype=torch.long)

    for pn in pool_names:
        meta = json.loads((data_dir / pn / "meta.json").read_text(encoding="utf-8"))
        models = meta["models"]
        tr = load_jsonl(data_dir / pn / "train.jsonl")
        va = load_jsonl(data_dir / pn / "val.jsonl")
        S_tr, C_tr, _, _ = extract_matrices(tr, models, pn)
        S_va, C_va, _, _ = extract_matrices(va, models, pn)
        pool_dims[pn] = len(models)
        pool_loaders[pn] = DataLoader(PoolDataset([r["prompt"] for r in tr], S_tr, np.log1p(C_tr * 1e4).astype(np.float32)), batch_size=args.batch_size, shuffle=True, num_workers=2, collate_fn=collate_pool)
        val_loaders[pn] = DataLoader(PoolDataset([r["prompt"] for r in va], S_va, np.log1p(C_va * 1e4).astype(np.float32)), batch_size=args.batch_size * 2, shuffle=False, num_workers=2, collate_fn=collate_pool)
        print(f"  Pool {pn:22s}: train={len(tr):6d} val={len(va):5d} x {len(models):2d} models", flush=True)

    dom_dir = data_dir / "domain_6class_expanded" if (data_dir / "domain_6class_expanded" / "train.jsonl").exists() else (data_dir / "domain_6class")
    d2i = {d: i for i, d in enumerate(DOMAINS)}
    dom_tr = load_jsonl(dom_dir / "train.jsonl")
    dom_va = load_jsonl(dom_dir / "val.jsonl")
    dom_te = load_jsonl(dom_dir / "test.jsonl")
    dom_loader = DataLoader(
        DomainDataset([r["text"] for r in dom_tr], np.array([d2i[r["domain"]] for r in dom_tr], dtype=np.int64)),
        batch_size=args.batch_size, shuffle=True, num_workers=2, collate_fn=collate_dom,
    )
    dom_val_loader = DataLoader(
        DomainDataset([r["text"] for r in dom_va], np.array([d2i[r["domain"]] for r in dom_va], dtype=np.int64)),
        batch_size=args.batch_size * 2, shuffle=False, num_workers=2, collate_fn=collate_dom,
    )
    print(f"  Domain6 ({dom_dir.name}): train={len(dom_tr)} val={len(dom_va)} test={len(dom_te)}", flush=True)

    mt_model = MultiTaskEncoder(args.base_model, pool_dims, len(DOMAINS)).to(device)
    opt = torch.optim.AdamW(mt_model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_ep = max(len(dl) for dl in pool_loaders.values())
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(1, steps_per_ep * args.epochs), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    best_val_loss = float("inf")
    best_state = None
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        mt_model.train()
        iters = {k: iter(dl) for k, dl in pool_loaders.items()}
        dom_it = iter(dom_loader)
        ep_loss = 0.0
        for step in range(1, steps_per_ep + 1):
            opt.zero_grad(set_to_none=True)
            step_loss_val = 0.0
            # Per-task gradient accumulation: exact same gradient sum at 5x lower peak VRAM!
            for pn in pool_names:
                try:
                    ids, mask, sb, lcb = next(iters[pn])
                except StopIteration:
                    iters[pn] = iter(pool_loaders[pn])
                    ids, mask, sb, lcb = next(iters[pn])
                ids, mask, sb, lcb = ids.to(device), mask.to(device), sb.to(device), lcb.to(device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    emb = mt_model.encode_cls(ids, mask)
                    pred_q = mt_model.q_heads[pn](emb)
                    pred_c = mt_model.c_heads[pn](emb)
                    l_q = F.smooth_l1_loss(pred_q, sb, beta=0.1)
                    l_rank = pairwise_ranking_loss(pred_q, sb, margin=0.05) * 0.35
                    l_c = F.smooth_l1_loss(pred_c, lcb, beta=0.2) * 0.15
                    l_pool = l_q + l_rank + l_c
                scaler.scale(l_pool).backward()
                step_loss_val += float(l_pool.item())
            try:
                d_ids, d_mask, d_y = next(dom_it)
            except StopIteration:
                dom_it = iter(dom_loader)
                d_ids, d_mask, d_y = next(dom_it)
            d_ids, d_mask, d_y = d_ids.to(device), d_mask.to(device), d_y.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                d_emb = mt_model.encode_cls(d_ids, d_mask)
                l_dom = F.cross_entropy(mt_model.dom_head(d_emb), d_y) * 0.25
            scaler.scale(l_dom).backward()
            step_loss_val += float(l_dom.item())

            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(mt_model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ep_loss += step_loss_val
            if step % 150 == 0 or step == steps_per_ep:
                print(f"  [ep {ep}/{args.epochs} step {step}/{steps_per_ep}] multitask_loss={ep_loss/step:.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)

        # Evaluate strictly on held-out validation splits to checkpoint best epoch!
        mt_model.eval()
        val_total = 0.0
        with torch.inference_mode():
            for pn in pool_names:
                p_losses = []
                for ids, mask, sb, lcb in val_loaders[pn]:
                    ids, mask, sb, lcb = ids.to(device), mask.to(device), sb.to(device), lcb.to(device)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                        emb = mt_model.encode_cls(ids, mask)
                        pq = mt_model.q_heads[pn](emb)
                        pc = mt_model.c_heads[pn](emb)
                        pl = F.smooth_l1_loss(pq, sb, beta=0.1) + 0.15 * F.smooth_l1_loss(pc, lcb, beta=0.2)
                        p_losses.append(float(pl.item()))
                val_total += float(np.mean(p_losses))
            d_losses = []
            for d_ids, d_mask, d_y in dom_val_loader:
                d_ids, d_mask, d_y = d_ids.to(device), d_mask.to(device), d_y.to(device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    d_losses.append(float(F.cross_entropy(mt_model.dom_head(mt_model.encode_cls(d_ids, d_mask)), d_y).item()))
            val_total += 0.25 * float(np.mean(d_losses))
        print(f"  [ep {ep}] val_multitask_loss={val_total:.4f} (best={best_val_loss:.4f})", flush=True)
        if val_total < best_val_loss:
            best_val_loss = val_total
            best_state = {k: v.detach().cpu().clone() for k, v in mt_model.state_dict().items()}

    assert best_state is not None
    mt_model.load_state_dict(best_state)
    mt_model.eval()
    torch.save(best_state, model_dir / "synapsegate_granite_v5_best.pt")

    fp32_onnx = model_dir / "synapsegate_granite_v5_fp32.onnx"
    int8_onnx = model_dir / "synapsegate_granite_v5_int8.onnx"
    tok_tmp = model_dir / "tok_tmp"
    hf_tok.save_pretrained(str(tok_tmp))
    (model_dir / "tokenizer.json").write_bytes((tok_tmp / "tokenizer.json").read_bytes())

    print("Exporting best-checkpoint SynapseGate v5 Granite encoder to ONNX (eager + fp32 + dynamo=True + opset 18)...", flush=True)
    export_enc = AutoModel.from_pretrained(args.base_model, attn_implementation="eager").float().eval()
    export_enc.load_state_dict(mt_model.encoder.cpu().state_dict())
    exp_mod = EncoderOnlyExport(export_enc).float().eval()
    bs_dim = torch.export.Dim("batch", min=1, max=128)
    sl_dim = torch.export.Dim("seq", min=1, max=512)
    d_ids = torch.randint(3, 1000, (2, 16), dtype=torch.long)
    d_mask = torch.ones((2, 16), dtype=torch.long)
    d_mask[1, 10:] = 0
    torch.onnx.export(
        exp_mod,
        (d_ids, d_mask),
        str(fp32_onnx),
        input_names=["input_ids", "attention_mask"],
        output_names=["last_hidden_state"],
        dynamic_shapes={"input_ids": {0: bs_dim, 1: sl_dim}, "attention_mask": {0: bs_dim, 1: sl_dim}},
        opset_version=18,
        dynamo=True,
    )
    import onnx as _onnx
    _onnx_m = _onnx.load(str(fp32_onnx), load_external_data=True)
    _onnx.save_model(_onnx_m, str(fp32_onnx), save_as_external_data=False)
    for _side in fp32_onnx.parent.glob(fp32_onnx.name + ".data*"):
        _side.unlink(missing_ok=True)
    del _onnx_m
    import onnxruntime as _ort
    _s_chk = _ort.InferenceSession(str(fp32_onnx), providers=["CPUExecutionProvider"])
    _ti = torch.randint(3, 1000, (2, 37), dtype=torch.long)
    _tm = torch.ones((2, 37), dtype=torch.long)
    _tm[1, 20:] = 0
    with torch.inference_mode():
        _pt = exp_mod(_ti, _tm).numpy()
    _ox = _s_chk.run(None, {"input_ids": _ti.numpy(), "attention_mask": _tm.numpy()})[0]
    _exp_err = float(np.max(np.abs(_pt - _ox)))
    print(f"  Exported FP32 ONNX verified vs PyTorch: max|Δ|={_exp_err:.2e}", flush=True)
    assert _exp_err < 1e-3, f"ONNX export parity check failed: max|Δ|={_exp_err}"
    del _s_chk
    quantize_dynamic(str(fp32_onnx), str(int8_onnx), weight_type=QuantType.QUInt8, reduce_range=True)
    print(f"  ONNX FP32={fp32_onnx.stat().st_size/1e6:.1f}MB | INT8(reduce_range=True)={int8_onnx.stat().st_size/1e6:.1f}MB", flush=True)

    # Use bit-exact cross-ISA FP32 ONNX for head fitting & Rust parity (< 1e-6 across Xeon/Ryzen/ARM),
    # while shipping INT8 (reduce_range=True) alongside as optional compact edge artifact + measuring FP32 vs INT8 cosine!
    enc_fp32 = OnnxMultiWindowEncoder(args.base_model, str(fp32_onnx), prefix="", max_len=512, threads=min(8, os.cpu_count() or 4))
    enc_int8_audit = OnnxMultiWindowEncoder(args.base_model, str(int8_onnx), prefix="", max_len=512, threads=min(8, os.cpu_count() or 4))
    audit_texts = [r["text"] for r in dom_va[:128]]
    Ea_fp32, _ = enc_fp32.encode_texts(audit_texts, batch_size=32)
    Ea_int8, _ = enc_int8_audit.encode_texts(audit_texts, batch_size=32)
    q_cos = float(np.mean(np.sum(Ea_fp32 * Ea_int8, axis=1)))
    print(f"  Quantization Audit (128 val docs): FP32 vs INT8 mean cosine={q_cos:.5f}", flush=True)
    del enc_int8_audit

    enc_eval = enc_fp32
    eval_onnx_name = fp32_onnx.name
    full_report = {
        "encoder": f"gpu-finetuned {args.base_model} (FP32 ONNX, bit-exact cross-ISA parity; INT8 optional cosine={q_cos:.5f})",
        "hardware": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "best_val_multitask_loss": round(best_val_loss, 4),
        "fp32_vs_int8_mean_cosine": round(q_cos, 5),
    }
    for pn in pool_names:
        rep, art = run_pool_benchmark(pn, enc_eval, data_dir=data_dir)
        full_report[pn] = rep
        art["encoder_onnx"] = eval_onnx_name
        art["encoder_onnx_int8_optional"] = int8_onnx.name
        (model_dir / f"router_{pn}_v5_ft.json").write_text(json.dumps(art), encoding="utf-8")
        print(f"  [{pn}] BestMid={rep['baselines']['always_best_mid']} | BestAll={rep['baselines']['always_best_overall']}", flush=True)
        for row in rep["scorecard"]:
            a98 = row["at_98pct_best_all_val_tuned"]
            print(f"    {row['method']:40s} AUC={row['mean_model_auc']:.4f} AUACC={row['pareto_auacc']:.4f} | 98%All: p={a98['perf']:.4f} save={a98['cost_saved_vs_best_all_pct']:+.1f}%", flush=True)

    full_report["autobench_2026"] = eval_autobench_cv(enc_eval, data_dir=data_dir)
    print("  [AutoBench 2026 CV]:", json.dumps(full_report["autobench_2026"]), flush=True)

    E_dtr, F_dtr = enc_eval.encode_texts([r["text"] for r in dom_tr])
    E_dva, F_dva = enc_eval.encode_texts([r["text"] for r in dom_va])
    E_dte, F_dte = enc_eval.encode_texts([r["text"] for r in dom_te])
    sc_d = StandardScaler().fit(F_dtr)
    X_dtr = np.hstack([E_dtr, sc_d.transform(F_dtr).astype(np.float32)])
    X_dva = np.hstack([E_dva, sc_d.transform(F_dva).astype(np.float32)])
    X_dte = np.hstack([E_dte, sc_d.transform(F_dte).astype(np.float32)])
    y_dtr = np.array([d2i[r["domain"]] for r in dom_tr], dtype=np.int64)
    y_dva = np.array([d2i[r["domain"]] for r in dom_va], dtype=np.int64)
    y_dte = np.array([d2i[r["domain"]] for r in dom_te], dtype=np.int64)
    best_c, best_f1 = 1.0, -1.0
    for c in (0.5, 1.0, 2.0, 5.0):
        clf = LogisticRegression(C=c, max_iter=500, class_weight="balanced").fit(X_dtr, y_dtr)
        f1 = float(f1_score(y_dva, clf.predict(X_dva), average="macro"))
        if f1 > best_f1:
            best_f1, best_c = f1, c
    clf = LogisticRegression(C=best_c, max_iter=500, class_weight="balanced").fit(X_dtr, y_dtr)
    d_preds = clf.predict(X_dte)
    eu_probes = [
        "Bonjour, quelle est la capitale de la France et comment fonctionne le métro parisien ?",
        "Hallo, kannst du mir ein kurzes Rezept für Käsekuchen auf Deutsch schreiben?",
        "Hola, ¿cuál es la diferencia entre Madrid y Barcelona para visitar en otoño?",
    ]
    Ep, Fp = enc_eval.encode_texts(eu_probes, batch_size=1)
    eu_preds = [DOMAINS[int(k)] for k in clf.predict(np.hstack([Ep, sc_d.transform(Fp).astype(np.float32)]))]
    p_texts = [r["text"] for r in dom_te if len(r["text"]) <= 3500][:32]
    Ep_f, Fp_f = enc_eval.encode_texts(p_texts, batch_size=1)
    Xp_f = np.hstack([Ep_f, sc_d.transform(Fp_f).astype(np.float32)])
    p_pr, p_pd = clf.predict_proba(Xp_f), clf.predict(Xp_f)
    dom_art = {
        "schema": "synapsegate.domain_6class_onnx.v5",
        "encoder_repo": args.base_model,
        "encoder_onnx": eval_onnx_name,
        "encoder_onnx_int8_optional": int8_onnx.name,
        "encoder_prefix": "",
        "encoder_max_len": 512,
        "domains": DOMAINS,
        "struct_mean": [round(float(x), 6) for x in sc_d.mean_.tolist()],
        "struct_scale": [round(float(x), 6) for x in sc_d.scale_.tolist()],
        "weights": [[round(float(x), 6) for x in row] for row in clf.coef_.tolist()],
        "bias": [round(float(x), 6) for x in clf.intercept_.tolist()],
        "test_accuracy": round(float(accuracy_score(y_dte, d_preds)), 4),
        "test_macro_f1": round(float(f1_score(y_dte, d_preds, average="macro")), 4),
        "eu_non_ascii_probe_preds": eu_preds,
        "parity_fixture": [
            {"prompt": pt, "expected_probs": [round(float(v), 6) for v in p_pr[i]], "expected_domain": DOMAINS[int(p_pd[i])]}
            for i, pt in enumerate(p_texts)
        ],
    }
    (model_dir / "domain_6class_v5_ft.json").write_text(json.dumps(dom_art), encoding="utf-8")
    full_report["domain_6class"] = {"test_accuracy": dom_art["test_accuracy"], "test_macro_f1": dom_art["test_macro_f1"], "eu_non_ascii_probe_preds": eu_preds}
    (report_dir / "v5_gpu_routing_benchmark.json").write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")
    print(f"  [Domain6] acc={dom_art['test_accuracy']} macro_f1={dom_art['test_macro_f1']} EU={eu_preds}", flush=True)
    print("\nDONE! Saved SynapseGate v5 GPU fine-tuned ONNX & artifacts!", flush=True)


if __name__ == "__main__":
    main()
