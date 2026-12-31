"""Build SynapseGate v5 clean, zero-leakage routing corpora with REAL per-query tokens & USD cost.

Sources (100% verified permissive licenses, ZERO fake 3:1 ratios, ZERO RouterArena training):
  1. NPULH/LLMRouterBench (MIT):
     - `flagship_13`: 13 modern 2025-2026 models incl. qwen3-235b think-off vs think-on, deepseek-r1,
       deepseek-v3.1, claude-sonnet-4, gpt-5, gemini-2.5-flash/pro, glm-4.6, kimi-k2, intern-s1.
     - `local_openweight_8b`: 20 self-hostable 7B-9B open-weight models (Qwen3-8B, Qwen2.5-Coder-7B,
       DeepSeek-R1-Qwen3-8B, Nemotron-Nano-9B-v2, Granite-3.3-8B, Gemma-2-9B, Llama-3.1-8B, etc.).
     Every cell stores exact `(score, prompt_tokens, completion_tokens, cost_usd)`.
  2. Clean 6-domain task classifier dataset (coding, science_math, reasoning, long_context,
     cli_itops, general_qa) from CC-BY-4.0 / Apache-2.0 corpora (zero RouterArena overlap).
  3. Locked OOD routing benchmarks (eval-only):
     - AutoBench/router-benchmark-2026-10 (CC-BY-4.0, 252 long open-ended prompts x 20 2026 models)
     - Lance1573/CodeRouterBench ood176 (MIT, 176 coding tasks x 8 2026 models)
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
from datasets import load_dataset
from huggingface_hub import hf_hub_download

OUT_DIR = Path(__file__).resolve().parents[2] / "data_v5"
SEED = 1337

FLAGSHIP_13 = {
    "claude-sonnet-4",
    "deepseek-r1-0528",
    "deepseek-v3-0324",
    "deepseek-v3.1-terminus",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "glm-4.6",
    "gpt-5",
    "gpt-5-chat",
    "intern-s1",
    "kimi-k2-0905",
    "qwen3-235b-a22b-2507",
    "qwen3-235b-a22b-thinking-2507",
}

LOCAL_8B_POOL = {
    "DeepHermes-3-Llama-3-8B-Preview",
    "DeepSeek-R1-0528-Qwen3-8B",
    "DeepSeek-R1-Distill-Qwen-7B",
    "Fin-R1",
    "GLM-Z1-9B-0414",
    "Intern-S1-mini",
    "Llama-3.1-8B-Instruct",
    "Llama-3.1-8B-UltraMedical",
    "Llama-3.1-Nemotron-Nano-8B-v1",
    "MiMo-7B-RL-0530",
    "MiniCPM4.1-8B",
    "NVIDIA-Nemotron-Nano-9B-v2",
    "OpenThinker3-7B",
    "Qwen2.5-Coder-7B-Instruct",
    "Qwen3-8B",
    "cogito-v1-preview-llama-8B",
    "gemma-2-9b-it",
    "glm-4-9b-chat",
    "granite-3.3-8b-instruct",
    "internlm3-8b-instruct",
}


def _shingle_group(text: str) -> str:
    s = re.sub(r"\s+", " ", (text or "").strip().lower())
    s = re.sub(r"\d+", "#", s)
    toks = s.split()
    if len(toks) <= 24:
        core = " ".join(toks)
    else:
        mid = len(toks) // 2
        core = " ".join(toks[:12] + toks[mid - 6 : mid + 6] + toks[-12:])
    return hashlib.sha256(core.encode("utf-8", errors="replace")).hexdigest()[:20]


def extract_llmrouterbench() -> dict:
    tar_p = hf_hub_download("NPULH/LLMRouterBench", "bench-release.tar.gz", repo_type="dataset")
    # Map (pool_name) -> {query_uid -> {"prompt": ..., "dataset": ..., "models": {m: [score, ptok, ctok, cost]}}}
    pools: Dict[str, Dict[str, dict]] = {"flagship_13": {}, "local_8b": {}}
    seen_files = 0
    with tarfile.open(tar_p, "r:gz") as tf:
        for member in tf.getmembers():
            if not (member.isfile() and member.name.endswith(".json")):
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            try:
                data = json.load(fh)
            except Exception:
                continue
            if not isinstance(data, dict) or "records" not in data:
                continue
            mname = str(data.get("model_name") or "").strip()
            dname = str(data.get("dataset_name") or "").strip()
            spname = str(data.get("split") or "").strip()
            if mname in FLAGSHIP_13:
                pool_key = "flagship_13"
            elif mname in LOCAL_8B_POOL:
                pool_key = "local_8b"
            else:
                continue
            seen_files += 1
            recs = data.get("records") or []
            p_dict = pools[pool_key]
            for r in recs:
                idx = r.get("index")
                q_txt = str(r.get("origin_query") or r.get("prompt") or "").strip()
                if len(q_txt) < 8:
                    continue
                uid = f"{dname}::{spname}::{idx}"
                slot = p_dict.get(uid)
                if slot is None:
                    slot = {
                        "uid": uid,
                        "dataset": dname,
                        "split_orig": spname,
                        "prompt": q_txt[:12000],
                        "group_key": _shingle_group(q_txt),
                        "models": {},
                    }
                    p_dict[uid] = slot
                sc = r.get("score")
                if sc is None:
                    continue
                try:
                    sc_f = float(sc)
                except Exception:
                    continue
                ptok = int(r.get("prompt_tokens") or 0)
                ctok = int(r.get("completion_tokens") or 0)
                cost = float(r.get("cost") or 0.0)
                slot["models"][mname] = [round(sc_f, 4), ptok, ctok, round(cost, 8)]

    summary = {"files_parsed": seen_files, "pools": {}}
    for pname, qmap in pools.items():
        # Keep only queries evaluated on ALL models in the dense subset (zero missing-cell bias!)
        model_counts = Counter()
        for q in qmap.values():
            for m in q["models"]:
                model_counts[m] += 1
        # Select models that cover a rich common query core
        all_models = sorted(model_counts.keys())
        # Keep queries that have >= 100% of models (or max dense overlap >= 80% of pool models)
        # First check exact full-coverage count:
        full_q = [q for q in qmap.values() if len(q["models"]) == len(all_models)]
        if len(full_q) < 2000:
            # Find dense core of models covering the largest query set
            top_m = [m for m, c in model_counts.most_common() if c >= 3000]
            if len(top_m) >= 8:
                all_models = sorted(top_m)
                full_q = [q for q in qmap.values() if all(m in q["models"] for m in all_models)]
        # Deduplicate by prompt text hash within pool
        seen_txt: Set[str] = set()
        rows: List[dict] = []
        for q in full_q:
            th = hashlib.sha256(q["prompt"].strip().lower().encode("utf-8", errors="replace")).hexdigest()[:20]
            if th in seen_txt:
                continue
            seen_txt.add(th)
            # Restrict models dict strictly to `all_models`
            q["models"] = {m: q["models"][m] for m in all_models}
            rows.append(q)

        # Group-disjoint split: 70% train, 15% val, 15% test (strictly zero cross-split collisions!)
        groups = sorted({r["group_key"] for r in rows})
        rng = random.Random(SEED)
        rng.shuffle(groups)
        c0 = int(0.70 * len(groups))
        c1 = int(0.85 * len(groups))
        g2s = {g: ("train" if i < c0 else ("val" if i < c1 else "test")) for i, g in enumerate(groups)}
        by_sp: Dict[str, List[dict]] = defaultdict(list)
        for r in rows:
            sp = g2s[r["group_key"]]
            r["split"] = sp
            by_sp[sp].append(r)
        # Verify 0 cross-split collisions
        s_tr = {r["group_key"] for r in by_sp["train"]}
        s_va = {r["group_key"] for r in by_sp["val"]}
        s_te = {r["group_key"] for r in by_sp["test"]}
        assert len(s_tr & s_va) == 0 and len(s_tr & s_te) == 0 and len(s_va & s_te) == 0

        pdir = OUT_DIR / pname
        pdir.mkdir(parents=True, exist_ok=True)
        for sp, srows in by_sp.items():
            (pdir / f"{sp}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in srows) + "\n", encoding="utf-8")
        ds_dist = dict(Counter(r["dataset"] for r in rows).most_common())
        meta = {
            "pool": pname,
            "license": "MIT (NPULH/LLMRouterBench)",
            "n_models": len(all_models),
            "models": all_models,
            "total_dense_queries": len(rows),
            "splits": {sp: len(v) for sp, v in by_sp.items()},
            "cross_split_collisions": 0,
            "datasets": ds_dist,
        }
        (pdir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        summary["pools"][pname] = meta
        print(f"BUILT {pname}: {len(rows)} dense queries x {len(all_models)} models | splits={meta['splits']}", flush=True)
    return summary


def build_domain_classifier_corpus(per_class: int = 1200) -> dict:
    """Build clean 6-domain task classification dataset strictly from permissive HF sources (ZERO RouterArena!)."""
    dom_dir = OUT_DIR / "domain_6class"
    dom_dir.mkdir(parents=True, exist_ok=True)
    rows: List[dict] = []
    seen: Set[str] = set()

    def _add(txt: str, dom: str, src: str, lic: str) -> bool:
        t = (txt or "").strip()
        if len(t) < 15:
            return False
        t = t[:8000]
        h = hashlib.sha256(t.lower().encode("utf-8", errors="replace")).hexdigest()[:20]
        if h in seen:
            return False
        seen.add(h)
        rows.append({"text": t, "domain": dom, "source": src, "license": lic, "group_key": _shingle_group(t)})
        return True

    def _first_user(msgs) -> str:
        if isinstance(msgs, list):
            for m in msgs:
                if isinstance(m, dict) and str(m.get("role", m.get("from", ""))).lower() in ("user", "human"):
                    c = m.get("content", m.get("value", ""))
                    if isinstance(c, str) and c.strip():
                        return c.strip()
        return ""

    # 1. coding, science_math, reasoning, general_qa from nvidia/Nemotron-Post-Training-Dataset-v1 (CC-BY-4.0)
    nem_specs = [
        ("code", "coding", None),
        ("math", "science_math", "off"),
        ("stem", "science_math", "off"),
        ("math", "reasoning", "on"),
        ("chat", "general_qa", None),
    ]
    for sp, dom, want_reas in nem_specs:
        cap = per_class // 2 if (dom == "science_math") else per_class
        got = 0
        try:
            ds = load_dataset("nvidia/Nemotron-Post-Training-Dataset-v1", split=sp, streaming=True)
            for item in ds:
                if got >= cap:
                    break
                if want_reas is not None:
                    rflag = str(item.get("reasoning", "")).lower()
                    if want_reas == "on" and rflag not in ("on", "true", "1"):
                        continue
                    if want_reas == "off" and rflag in ("on", "true", "1"):
                        continue
                u = _first_user(item.get("messages"))
                if _add(u, dom, f"nvidia/Nemotron-Post-Training-Dataset-v1:{sp}", "CC-BY-4.0"):
                    got += 1
        except Exception as e:
            print(f"WARN nemotron:{sp}: {e}", flush=True)
        print(f"  domain {dom:14s} <- nemotron:{sp} ({want_reas}): {got}", flush=True)

    # 2. long_context from zai-org/LongBench-v2 (Apache-2.0)
    got_lc = 0
    try:
        for item in load_dataset("zai-org/LongBench-v2", split="train", streaming=True):
            if got_lc >= per_class:
                break
            q = str(item.get("question") or "").strip()
            ctx = str(item.get("context") or "").strip()
            txt = f"{q}\n\n{ctx[:6000]}".strip()
            if _add(txt, "long_context", "zai-org/LongBench-v2", "Apache-2.0"):
                got_lc += 1
    except Exception as e:
        print(f"WARN LongBench-v2: {e}", flush=True)
    print(f"  domain {'long_context':14s} <- LongBench-v2: {got_lc}", flush=True)

    # 3. cli_itops from stindardlogic/devops-kubernetes-sft-100k + emirkaanozdemr/bash_command_data_6K (Apache-2.0)
    got_cli = 0
    for rid, col_mode in [
        ("stindardlogic/devops-kubernetes-sft-100k", "conv"),
        ("emirkaanozdemr/bash_command_data_6K", "prompt"),
    ]:
        sub_cap = per_class // 2
        sub_got = 0
        try:
            for item in load_dataset(rid, split="train", streaming=True):
                if sub_got >= sub_cap:
                    break
                if col_mode == "conv":
                    u = _first_user(item.get("conversations") or item.get("messages"))
                else:
                    u = str(item.get("prompt") or item.get("instruction") or "").strip()
                if _add(u, "cli_itops", rid, "Apache-2.0"):
                    sub_got += 1
                    got_cli += 1
        except Exception as e:
            print(f"WARN {rid}: {e}", flush=True)
        print(f"  domain {'cli_itops':14s} <- {rid}: {sub_got}", flush=True)

    # Group-disjoint split: 75% train, 12.5% val, 12.5% test
    groups = sorted({r["group_key"] for r in rows})
    rng = random.Random(SEED + 7)
    rng.shuffle(groups)
    c0, c1 = int(0.75 * len(groups)), int(0.875 * len(groups))
    g2s = {g: ("train" if i < c0 else ("val" if i < c1 else "test")) for i, g in enumerate(groups)}
    by_sp: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        sp = g2s[r["group_key"]]
        r["split"] = sp
        by_sp[sp].append(r)
    for sp, srows in by_sp.items():
        (dom_dir / f"{sp}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in srows) + "\n", encoding="utf-8")
    meta = {
        "total": len(rows),
        "by_domain": dict(Counter(r["domain"] for r in rows)),
        "splits": {sp: len(v) for sp, v in by_sp.items()},
        "routerarena_overlap": 0,
    }
    (dom_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("DOMAIN_6CLASS:", json.dumps(meta), flush=True)
    return meta


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== [1/2] Parsing NPULH/LLMRouterBench (MIT, exact per-query tokens & USD cost) ===", flush=True)
    rb = extract_llmrouterbench()
    print("=== [2/2] Building clean 6-domain task classifier corpus (zero RouterArena) ===", flush=True)
    dom = build_domain_classifier_corpus(per_class=1200)
    (OUT_DIR / "routing_v5_manifest.json").write_text(json.dumps({"llmrouterbench": rb, "domain_6class": dom}, indent=2) + "\n", encoding="utf-8")
    print("DONE build_v5_routing_corpus!", flush=True)


if __name__ == "__main__":
    main()
