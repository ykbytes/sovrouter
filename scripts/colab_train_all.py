"""Single-command Google Colab GPU runner (T4 / L4 / A100):
  1. Hydrates verified zero-leakage corpora from a private HF staging dataset repo in ~10s
     using safe TarSlip-protected extraction (`filter='data'`).
  2. Runs end-to-end GPU fine-tuning + disjoint calibration + INT8 ONNX export + 8-holdout eval
     for SynapseGuard Guard v2.
  3. Runs apples-to-apples 4-model OSS guard head-to-head benchmark across all 8 locked holdouts.
  4. Runs end-to-end multi-task GPU fine-tuning + val checkpointing + INT8 ONNX export for
     SynapseGate v5 (`flagship_13`, `local_8b`, `r2_openweight_budget`, `wmo_routerbench_9`, `domain_6class_expanded`, `AutoBench CV`).
  5. Runs honest 5-fold nested CV on CodeRouterBench `ood176` real prompts.
  6. Uploads trained ONNX models, Rust JSON artifacts, parity fixtures, and benchmark JSONs back
     to the staging repo for local Rust `ort` parity verification.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tarfile
from pathlib import Path

DEFAULT_STAGING_REPO = os.environ.get("SYNAPSEGATE_STAGING_REPO", "tokens/synapsegate-router-synapseguard-colab-staging")
DEFAULT_WORK = Path(os.environ.get("SYNAPSEGATE_COLAB_WORK", "/content/sov_lab"))


def run(cmd: list[str], env_extra: dict[str, str] | None = None) -> None:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    if env_extra:
        env.update(env_extra)
    print("\n>>>", " ".join(cmd), flush=True)
    # Stream child stdout+stderr through Python print() so Jupyter/Colab CLI captures every line live!
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    tail: list[str] = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        tail.append(line)
        if len(tail) > 60:
            tail.pop(0)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (exit {rc}): {' '.join(cmd)}\n--- LAST OUTPUT ---\n{''.join(tail)}")


def ensure_deps() -> None:
    # Pin onnxruntime==1.31.0 when available to match Rust `ort = "=2.0.0-rc.15"` (ORT rel-1.31.0) bit-for-bit!
    missing = []
    for mod, pkg in [
        ("onnx", "onnx"),
        ("onnxscript", "onnxscript"),
        ("tokenizers", "tokenizers"),
        ("transformers", "transformers"),
        ("huggingface_hub", "huggingface_hub"),
    ]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    try:
        import onnxruntime as _ort
        if not str(getattr(_ort, "__version__", "")).startswith("1.31."):
            missing.append("onnxruntime==1.31.0")
    except ImportError:
        missing.append("onnxruntime==1.31.0")
    if missing:
        print(f"Installing Colab packages: {missing}", flush=True)
        res = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing])
        if res.returncode != 0 and "onnxruntime==1.31.0" in missing:
            fallback = [p if p != "onnxruntime==1.31.0" else "onnxruntime" for p in missing]
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", *fallback], check=True)


def safe_extract(tar_path: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    with tarfile.open(tar_path, "r:gz") as tf:
        if sys.version_info >= (3, 12):
            tf.extractall(dest, filter="data")
        else:
            for member in tf.getmembers():
                target = (dest_resolved / member.name).resolve()
                if not str(target).startswith(str(dest_resolved) + os.sep) and target != dest_resolved:
                    raise ValueError(f"TarSlip path traversal blocked: {member.name}")
                if member.issym() or member.islnk():
                    raise ValueError(f"Symlink/hardlink member blocked: {member.name}")
            tf.extractall(dest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging-repo", type=str, default=DEFAULT_STAGING_REPO)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    ensure_deps()
    from huggingface_hub import HfApi, hf_hub_download

    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    tar_p = Path(hf_hub_download(args.staging_repo, "colab_staging_bundle.tar.gz", repo_type="dataset"))
    safe_extract(tar_p, work)
    print("Hydrated verified corpora safely into", work, flush=True)

    mcp_root = work / "synapseguard"
    sov_root = work / "synapsegate"

    api = HfApi()

    def upload_outputs(groups: list[tuple[Path, str, str]]) -> None:
        for base_d, pat, rem_prefix in groups:
            if not base_d.exists():
                continue
            for local_p in sorted(base_d.glob(pat)):
                if local_p.is_file():
                    remote_p = f"{rem_prefix}/{local_p.name}"
                    api.upload_file(path_or_fileobj=str(local_p), path_in_repo=remote_p, repo_id=args.staging_repo, repo_type="dataset")
                    print(f"  UPLOADED {remote_p} ({local_p.stat().st_size/1e6:.2f} MB)", flush=True)

    # 1. Fine-tune SynapseGuard Guard v2 (Granite-107M-Multi end-to-end on 86K clean corpus + 8 holdouts)
    try:
        run([
            sys.executable,
            str(mcp_root / "training/train_colab_gpu_v2.py"),
            "--repo-root", str(mcp_root),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
        ])
    finally:
        upload_outputs([
            (mcp_root / "models_v2", "*.onnx", "outputs/synapseguard"),
            (mcp_root / "models_v2", "*.onnx.data", "outputs/synapseguard"),
            (mcp_root / "models_v2", "*.pt", "outputs/synapseguard"),
            (mcp_root / "models_v2", "*.json", "outputs/synapseguard"),
            (mcp_root / "reports_v2", "*.json", "outputs/synapseguard_reports"),
        ])

    # 2. Run apples-to-apples 4-model OSS guard H2H across ALL 8 locked holdouts on GPU
    run([
        sys.executable,
        str(mcp_root / "scripts/bench_oss_guards_h2h.py"),
        "--repo-root", str(mcp_root),
    ])
    upload_outputs([(mcp_root / "reports_v2", "oss_guards_h2h.json", "outputs/synapseguard_reports")])

    # 3. Fine-tune SynapseGate v5 (Granite-107M-Multi multi-task across 4 pools + Domain6 + AutoBench CV)
    try:
        run([
            sys.executable,
            str(sov_root / "training/synapsegate/train_colab_gpu_v5.py"),
            "--repo-root", str(sov_root),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
        ])
    finally:
        upload_outputs([
            (sov_root / "archive/models_v5", "*.onnx", "outputs/synapsegate"),
            (sov_root / "archive/models_v5", "*.onnx.data", "outputs/synapsegate"),
            (sov_root / "archive/models_v5", "*.pt", "outputs/synapsegate"),
            (sov_root / "archive/models_v5", "*.json", "outputs/synapsegate"),
            (sov_root / "reports/v5", "*.json", "outputs/synapsegate_reports"),
        ])

    # 4. Run honest 5-fold nested CV on CodeRouterBench ood176 real prompts
    run([
        sys.executable,
        str(sov_root / "training/synapsegate/eval_coderouter_ood.py"),
        "--repo-root", str(sov_root),
        "--only-granite",
    ])
    upload_outputs([(sov_root / "reports/v5", "coderouter_ood176_report.json", "outputs/synapsegate_reports")])
    print("\nALL COLAB GPU TRAINING & BENCHMARKS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
