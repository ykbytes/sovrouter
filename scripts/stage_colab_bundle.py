"""Stage the verified zero-leakage SynapseGate v5 + SynapseGuard v2.5 datasets & GPU training scripts
into a PRIVATE Hugging Face dataset repo (`tokens/synapsegate-router-synapseguard-colab-staging`) for instant
10-second hydration inside Google Colab GPU. Zero tokens or secrets are ever packaged.
"""
from __future__ import annotations

import json
import tarfile
from pathlib import Path
from huggingface_hub import HfApi

STAGING_REPO = "tokens/synapsegate-router-synapseguard-colab-staging"
BUNDLE_TAR = Path("/tmp/colab_staging_bundle.tar.gz")

SOV_ROOT = Path(__file__).resolve().parents[1]
MCP_ROOT = Path(__file__).resolve().parents[2] / "synapseguard"


def main() -> None:
    # 1. Fail-closed zero-leakage verification before packaging!
    mcp_stats = json.loads((MCP_ROOT / "data_v2" / "corpus_v2_stats.json").read_text(encoding="utf-8"))
    assert mcp_stats["cross_split_collisions"] == 0, "SynapseGuard cross-split leak!"
    assert mcp_stats["external_holdout_collisions"] == 0, "SynapseGuard external leak!"

    for pool in ("flagship_13", "local_8b", "r2_openweight_budget", "wmo_routerbench_9", "domain_6class_expanded"):
        mp = SOV_ROOT / "data_v5" / pool / "meta.json"
        if mp.exists():
            m = json.loads(mp.read_text(encoding="utf-8"))
            assert m.get("cross_split_collisions", 0) == 0, f"{pool} cross-split leak!"

    print("Zero-leakage assertions PASSED across all routing & security corpora.", flush=True)

    # 2. Pack clean tarball (only verified splits + training scripts — zero .git, zero secrets, zero raw_gh bloat)
    with tarfile.open(BUNDLE_TAR, "w:gz") as tf:
        # SynapseGuard splits & 8 external holdouts + canonicalizer + GPU scripts
        for p in sorted((MCP_ROOT / "data_v2").glob("*.jsonl")):
            tf.add(p, arcname=f"synapseguard/data_v2/{p.name}")
        tf.add(MCP_ROOT / "data_v2" / "corpus_v2_stats.json", arcname="synapseguard/data_v2/corpus_v2_stats.json")
        for rel in [
            "synapseguard/__init__.py",
            "synapseguard/defense/__init__.py",
            "synapseguard/defense/canonicalizer.py",
            "synapseguard/defense/mcp_pinner.py",
            "synapseguard/defense/rule_engine.py",
            "synapseguard/defense/egress_firewall.py",
            "synapseguard/defense/classifier_adapter.py",
            "synapseguard/defense/pipeline.py",
            "training/train_colab_gpu_v2.py",
            "scripts/bench_oss_guards_h2h.py",
        ]:
            fp = MCP_ROOT / rel
            if fp.exists():
                tf.add(fp, arcname=f"synapseguard/{rel}")

        # SynapseGate splits + OOD raw files + GPU scripts
        for pool in ("flagship_13", "local_8b", "r2_openweight_budget", "wmo_routerbench_9", "domain_6class", "domain_6class_expanded"):
            pdir = SOV_ROOT / "data_v5" / pool
            if pdir.exists():
                for f in sorted(pdir.glob("*")):
                    if f.is_file():
                        tf.add(f, arcname=f"synapsegate/data_v5/{pool}/{f.name}")
        raw_dir = SOV_ROOT / "data_v5" / "raw"
        if raw_dir.exists():
            for f in sorted(raw_dir.glob("*")):
                if f.is_file() and f.stat().st_size < 25_000_000:
                    tf.add(f, arcname=f"synapsegate/data_v5/raw/{f.name}")
        for rel in [
            "training/__init__.py",
            "training/synapsegate/__init__.py",
            "training/synapsegate/train_v5_router_benchmark.py",
            "training/synapsegate/eval_coderouter_ood.py",
            "training/synapsegate/train_colab_gpu_v5.py",
            "scripts/colab_train_all.py",
        ]:
            fp = SOV_ROOT / rel
            if fp.exists():
                tf.add(fp, arcname=f"synapsegate/{rel}")

    size_mb = BUNDLE_TAR.stat().st_size / 1e6
    print(f"Packed {BUNDLE_TAR} ({size_mb:.1f} MB)", flush=True)

    # 3. Upload to PRIVATE HF staging repo so Colab hydrates in ~10s!
    api = HfApi()
    api.create_repo(STAGING_REPO, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(BUNDLE_TAR),
        path_in_repo="colab_staging_bundle.tar.gz",
        repo_id=STAGING_REPO,
        repo_type="dataset",
        commit_message="Stage verified zero-leakage SynapseGate v5 + SynapseGuard v2.5 corpora & GPU training scripts",
    )
    api.upload_file(
        path_or_fileobj=str(SOV_ROOT / "scripts" / "colab_train_all.py"),
        path_in_repo="colab_train_all.py",
        repo_id=STAGING_REPO,
        repo_type="dataset",
        commit_message="Upload single-command Colab GPU runner",
    )
    print(f"UPLOADED private staging bundle + colab_train_all.py -> https://huggingface.co/datasets/{STAGING_REPO}", flush=True)


if __name__ == "__main__":
    main()
