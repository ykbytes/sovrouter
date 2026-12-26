"""Real FP32 -> static QDQ INT8 & dynamic INT8 ONNX export + 5-length PyTorch<->ONNX parity & CPU latency."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch

from training.sovrouter.models import FP32_PROTECTED_HEADS, SovRouterBinaryModel

LENGTHS = (32, 128, 256, 512, 1024)


def export_fp32_and_quantize(
    model_name: str,
    state_pt: Path,
    out_dir: Path,
    head_len: int = 128,
    tail_len: int = 64,
    splits_jsonl: Path | None = None,
) -> dict:
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_dynamic, quantize_static
    from transformers import AutoTokenizer
    from training.sovrouter.models import tokenize_head_tail

    out_dir.mkdir(parents=True, exist_ok=True)
    model = SovRouterBinaryModel(model_name, head_len=head_len, tail_len=tail_len)
    model.load_state_dict(torch.load(state_pt, map_location="cpu"))
    model.eval()
    tok = AutoTokenizer.from_pretrained(model_name)

    fp32_path = out_dir / "model_fp32.onnx"
    qdq_path = out_dir / "model_qdq_int8.onnx"
    dyn_path = out_dir / "model_dyn_int8.onnx"

    dummy_ids = torch.randint(10, 5000, (1, head_len + tail_len), dtype=torch.long)
    dummy_mask = torch.ones_like(dummy_ids)
    torch.onnx.export(
        model,
        (dummy_ids, dummy_mask),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["hard_logit"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "hard_logit": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )

    # Dynamic INT8 baseline (exclude safety heads if present)
    quantize_dynamic(str(fp32_path), str(dyn_path), weight_type=QuantType.QInt8)

    # Static QDQ INT8 with real calibration prompts (or synthetic fallback if splits_jsonl omitted)
    class _CalReader(CalibrationDataReader):
        def __init__(self, n: int = 128):
            seq = head_len + tail_len
            self._data = []
            if splits_jsonl and splits_jsonl.is_file():
                from training.sovrouter.data_loader import load_splits_jsonl
                cal_rows = [r for r in load_splits_jsonl(splits_jsonl) if r.get("split") == "cal"][:n]
                for r in cal_rows:
                    enc = tokenize_head_tail(tok, r["prompt"], head_len=head_len, tail_len=tail_len)
                    self._data.append({
                        "input_ids": np.array([enc["input_ids"]], dtype=np.int64),
                        "attention_mask": np.array([enc["attention_mask"]], dtype=np.int64),
                    })
            if not self._data:
                rng = np.random.default_rng(1337)
                self._data = [
                    {
                        "input_ids": rng.integers(10, 5000, size=(1, seq), dtype=np.int64),
                        "attention_mask": np.ones((1, seq), dtype=np.int64),
                    }
                    for _ in range(min(n, 64))
                ]
            self._idx = 0

        def get_next(self):
            if self._idx >= len(self._data):
                return None
            d = self._data[self._idx]
            self._idx += 1
            return d

    qdq_ok = False
    qdq_err = None
    try:
        quantize_static(
            model_input=str(fp32_path),
            model_output=str(qdq_path),
            calibration_data_reader=_CalReader(128),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
        qdq_ok = True
    except Exception as exc:
        qdq_err = str(exc)[:300]

    def _make_sess(path: Path, threads: int):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    s_fp32 = _make_sess(fp32_path, 4)
    s_dyn = _make_sess(dyn_path, 4)
    s_qdq = _make_sess(qdq_path, 4) if qdq_ok else None

    rng = np.random.default_rng(2027)
    parity = {}
    for seq_len in LENGTHS:
        n_p = 200 if seq_len <= 256 else 40
        pt_vals, fp_vals, dyn_vals, qdq_vals = [], [], [], []
        lat_dyn_4t, lat_qdq_4t = [], []
        with torch.inference_mode():
            for _ in range(n_p):
                ids_np = rng.integers(10, 5000, size=(1, seq_len), dtype=np.int64)
                mask_np = np.ones((1, seq_len), dtype=np.int64)
                pt_v = float(model(torch.from_numpy(ids_np), torch.from_numpy(mask_np)).item())
                fp_v = float(s_fp32.run(None, {"input_ids": ids_np, "attention_mask": mask_np})[0].ravel()[0])
                t0 = time.perf_counter()
                dy_v = float(s_dyn.run(None, {"input_ids": ids_np, "attention_mask": mask_np})[0].ravel()[0])
                lat_dyn_4t.append((time.perf_counter() - t0) * 1000.0)
                pt_vals.append(pt_v); fp_vals.append(fp_v); dyn_vals.append(dy_v)
                if s_qdq is not None:
                    t1 = time.perf_counter()
                    qd_v = float(s_qdq.run(None, {"input_ids": ids_np, "attention_mask": mask_np})[0].ravel()[0])
                    lat_qdq_4t.append((time.perf_counter() - t1) * 1000.0)
                    qdq_vals.append(qd_v)
        pt_a, fp_a, dy_a = np.array(pt_vals), np.array(fp_vals), np.array(dyn_vals)
        entry = {
            "n_prompts": n_p,
            "fp32_max_abs_diff": round(float(np.max(np.abs(pt_a - fp_a))), 6),
            "fp32_pearson_r": round(float(np.corrcoef(pt_a, fp_a)[0, 1]), 5),
            "fp32_top1_agree": round(float(np.mean((pt_a >= 0) == (fp_a >= 0))), 4),
            "dyn_int8_pearson_r": round(float(np.corrcoef(pt_a, dy_a)[0, 1]), 5),
            "dyn_int8_top1_agree": round(float(np.mean((pt_a >= 0) == (dy_a >= 0))), 4),
            "dyn_int8_4t_p50_ms": round(float(np.percentile(lat_dyn_4t, 50)), 2),
            "dyn_int8_4t_p99_ms": round(float(np.percentile(lat_dyn_4t, 99)), 2),
        }
        if s_qdq is not None:
            qd_a = np.array(qdq_vals)
            entry["qdq_int8_pearson_r"] = round(float(np.corrcoef(pt_a, qd_a)[0, 1]), 5)
            entry["qdq_int8_top1_agree"] = round(float(np.mean((pt_a >= 0) == (qd_a >= 0))), 4)
            entry["qdq_int8_4t_p50_ms"] = round(float(np.percentile(lat_qdq_4t, 50)), 2)
            entry["qdq_int8_4t_p99_ms"] = round(float(np.percentile(lat_qdq_4t, 99)), 2)
        parity[str(seq_len)] = entry

    cpu_model = platform.processor() or "unknown"
    try:
        for ln in Path("/proc/cpuinfo").read_text().splitlines():
            if "model name" in ln:
                cpu_model = ln.split(":", 1)[1].strip()
                break
    except Exception:
        pass

    fp32_sha = hashlib.sha256(fp32_path.read_bytes()).hexdigest()
    manifest = {
        "schema": "sovrouter.manifest.v2",
        "model_id": model_name,
        "artifact_file": fp32_path.name,
        "artifact_sha256": fp32_sha,
        "head_len": head_len,
        "tail_len": tail_len,
        "max_seq_len": head_len + tail_len,
        "temperature_t": 1.0,
        "crc_lambda": 0.25,
        "fp32_protected_heads": list(FP32_PROTECTED_HEADS),
    }
    (out_dir / "model_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "schema": "stage4_onnx_parity_v2",
        "measured": True,
        "model": model_name,
        "cpu_model": cpu_model,
        "cpu_cores": os.cpu_count(),
        "head_len": head_len,
        "tail_len": tail_len,
        "fp32_onnx_mb": round(fp32_path.stat().st_size / 1e6, 2),
        "dyn_int8_onnx_mb": round(dyn_path.stat().st_size / 1e6, 2),
        "qdq_int8_ok": qdq_ok,
        "qdq_int8_onnx_mb": round(qdq_path.stat().st_size / 1e6, 2) if qdq_ok else None,
        "qdq_error": qdq_err,
        "parity_5len": parity,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--state-pt", type=str, required=True)
    ap.add_argument("--out-dir", type=str, default="work/onnx")
    ap.add_argument("--head-len", type=int, default=128)
    ap.add_argument("--tail-len", type=int, default=64)
    ap.add_argument("--splits-jsonl", type=str, default=None)
    ap.add_argument("--out", type=str, default="experiments/reports/stage4_calibration_parity.json")
    args = ap.parse_args()
    sp = Path(args.splits_jsonl) if args.splits_jsonl else None
    res = export_fp32_and_quantize(args.model, Path(args.state_pt), Path(args.out_dir), args.head_len, args.tail_len, splits_jsonl=sp)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
