"""SovRouter v3 serious-scale dataset builder (300K+ real LLM-outcome rows + separate ITOps domain track + real OOD suite).

Zero keyword-heuristic labels in the primary `real_outcomes` track!
Strictly excludes CC BY-NC / CC BY-SA / AGPL / MNPL / gated sources.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from data_pipeline.drain3_normalize import normalize_line


def _template_group(text: str) -> str:
    head = normalize_line(text[:240].strip().lower())
    head = re.sub(r"\s+", " ", head)
    return hashlib.sha256(head.encode("utf-8")).hexdigest()[:16]


def _prompt_hash(text: str) -> str:
    return hashlib.sha256(text.strip().lower().encode("utf-8")).hexdigest()[:20]


def _parse_cost_val(raw) -> float:
    """Parse Wikit/RoutingCompendium-cost entries (scalar float or {'input': x, 'output': y})."""
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip()
    try:
        return float(s)
    except Exception:
        pass
    try:
        d = ast.literal_eval(s)
        if isinstance(d, dict):
            # Blended $/M-tok assuming 3:1 input:output ratio
            inp = float(d.get("input", 0.0) or 0.0)
            out = float(d.get("output", 0.0) or 0.0)
            return 0.75 * inp + 0.25 * out
    except Exception:
        pass
    return 0.0


def _first_user_text(val) -> str:
    if isinstance(val, str):
        s = val.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                arr = json.loads(s)
                if isinstance(arr, list) and arr:
                    return str(arr[0]).strip()
            except Exception:
                pass
        return s
    if isinstance(val, list):
        for item in val:
            if isinstance(item, dict):
                role = str(item.get("from", item.get("role", ""))).lower()
                txt = str(item.get("value", item.get("content", ""))).strip()
                if role in ("human", "user", "") and txt:
                    return txt
            elif isinstance(item, str) and item.strip():
                return item.strip()
    return ""


def load_wikit_costs() -> Dict[str, Dict[str, float]]:
    from datasets import load_dataset
    costs: Dict[str, Dict[str, float]] = {}
    for sp in ("EmbedLLM", "RouterBench", "Sprout", "FusionBench", "R2Bench"):
        try:
            ds = load_dataset("Wikit/RoutingCompendium-cost", split=sp)
            m = {}
            for r in ds:
                m[str(r["model"])] = round(_parse_cost_val(r["cost"]), 6)
            costs[sp] = m
        except Exception:
            costs[sp] = {}
    return costs


def _assign_template_splits(rows: List[dict], seed: int = 1337, fracs=(0.70, 0.05, 0.08, 0.05)) -> Dict[str, int]:
    """Deterministic template-group disjoint 5-way split: train, val, cal, crc, test."""
    rng = np.random.default_rng(seed)
    groups = sorted({r["template_group"] for r in rows})
    rng.shuffle(groups)
    n = len(groups)
    c0 = int(fracs[0] * n)
    c1 = int((fracs[0] + fracs[1]) * n)
    c2 = int((fracs[0] + fracs[1] + fracs[2]) * n)
    c3 = int((fracs[0] + fracs[1] + fracs[2] + fracs[3]) * n)
    g2s = {}
    for i, g in enumerate(groups):
        if i < c0:
            g2s[g] = "train"
        elif i < c1:
            g2s[g] = "val"
        elif i < c2:
            g2s[g] = "cal"
        elif i < c3:
            g2s[g] = "crc"
        else:
            g2s[g] = "test"
    counts: Dict[str, int] = defaultdict(int)
    for r in rows:
        sp = g2s[r["template_group"]]
        r["split"] = sp
        counts[sp] += 1
    return dict(counts)


def _verify_zero_collisions(rows: List[dict]) -> int:
    split_groups: Dict[str, set] = defaultdict(set)
    for r in rows:
        split_groups[r["split"]].add(r["template_group"])
    snames = list(split_groups.keys())
    col = 0
    for i in range(len(snames)):
        for j in range(i + 1, len(snames)):
            col += len(split_groups[snames[i]] & split_groups[snames[j]])
    return col


def build_v3_corpus(
    out_dir: Path,
    *,
    seed: int = 1337,
    wikit_cap_per_split: int = 50000,
    routellm_cap: int = 120000,
    arena_cap: int = 60000,
    k8s_cap: int = 25000,
    nl2sh_cap: int = 20000,
) -> dict:
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    out_dir.mkdir(parents=True, exist_ok=True)
    real_rows: List[dict] = []
    sources_meta: List[dict] = []
    seen_hashes = set()

    print("[1/5] Loading Wikit/RoutingCompendium-cost...", flush=True)
    wikit_costs = load_wikit_costs()
    (out_dir / "wikit_costs.json").write_text(json.dumps(wikit_costs, indent=2), encoding="utf-8")

    # 1. FULL Wikit/RoutingCompendium-perf (6 distinct splits; R2Bench2D covers R2Bench with 80 configs!)
    wikit_splits = ("RouterBench", "EmbedLLM", "Sprout", "FusionBench", "R2Bench2D", "OpenSWETraces_3di")
    print("[2/5] Streaming FULL Wikit/RoutingCompendium-perf...", flush=True)
    for sp_name in wikit_splits:
        loaded = 0
        kept = 0
        try:
            ds = load_dataset("Wikit/RoutingCompendium-perf", "default", split=sp_name, streaming=True)
            for item in ds:
                if loaded >= wikit_cap_per_split:
                    break
                loaded += 1
                txt = str(item.get("prompt") or "").strip()
                mp = item.get("models_performance") or []
                mn = item.get("models_name") or []
                if len(txt) < 12 or len(mp) < 4:
                    continue
                txt = txt[:6000]
                ph = _prompt_hash(txt)
                if ph in seen_hashes:
                    continue
                seen_hashes.add(ph)
                arr = [float(x) for x in mp]
                names = [str(m) for m in mn] if len(mn) == len(arr) else [f"m{i}" for i in range(len(arr))]
                mean_all = float(np.mean(arr))
                # Real empirical difficulty: mean performance < 0.70 across evaluated LLMs
                hard = int(mean_all < 0.70)
                # Store compact tier matrix only (we compute global tier model IDs from train split later)
                row = {
                    "prompt": txt,
                    "label_hard": hard,
                    "mean_perf": round(mean_all, 4),
                    "source": f"Wikit:{sp_name}",
                    "domain": "routing_real",
                    "has_real_per_model_matrix": True,
                    "is_sev1": int("sev-1" in txt.lower() or "sev1" in txt.lower() or "critical outage" in txt.lower()),
                    "template_group": _template_group(txt),
                    "prompt_sha256": ph,
                }
                # Save full per-model vector for Wikit replay splits (omit giant embeddings!)
                # To keep JSONL lean (~150 MB instead of 2 GB), save exact model perf map ONLY for R2Bench/RouterBench/Sprout/FusionBench/OpenSWE
                if sp_name in ("RouterBench", "Sprout", "FusionBench", "OpenSWETraces_3di"):
                    row["models_name"] = names
                    row["models_performance"] = [round(v, 4) for v in arr]
                elif sp_name == "EmbedLLM":
                    # Subsample evenly across all 108..112 models (24 sorted indices) for lean storage
                    idxs = np.linspace(0, len(arr) - 1, min(24, len(arr)), dtype=int)
                    row["models_name"] = [names[i] for i in idxs]
                    row["models_performance"] = [round(arr[i], 4) for i in idxs]
                elif sp_name == "R2Bench2D":
                    idxs = np.linspace(0, len(arr) - 1, min(20, len(arr)), dtype=int)
                    row["models_name"] = [names[i] for i in idxs]
                    row["models_performance"] = [round(arr[i], 4) for i in idxs]
                real_rows.append(row)
                kept += 1
            sources_meta.append({
                "repo": f"Wikit/RoutingCompendium-perf:{sp_name}",
                "license": "Open academic compendium (SPDX undeclared on card; see constituent citations)",
                "role": "real_outcomes_train_eval",
                "raw_seen": loaded,
                "kept_dedup": kept,
            })
            print(f"  Wikit:{sp_name}: seen={loaded:,} kept={kept:,}", flush=True)
        except Exception as exc:
            sources_meta.append({"repo": f"Wikit/RoutingCompendium-perf:{sp_name}", "error": str(exc)[:200], "kept_dedup": kept})

    # 2. routellm/gpt4_dataset (Apache-2.0, 119,101 rows — ICLR 2025 RouteLLM real GPT-4 vs Mixtral judge!)
    print("[3/5] Loading routellm/gpt4_dataset (Apache-2.0)...", flush=True)
    for split_name in ("train", "validation"):
        loaded = 0
        kept = 0
        try:
            ds = load_dataset("routellm/gpt4_dataset", split=split_name, streaming=True)
            for item in ds:
                if loaded >= routellm_cap:
                    break
                loaded += 1
                txt = str(item.get("prompt") or "").strip()
                score = item.get("mixtral_score")
                if len(txt) < 12 or score is None:
                    continue
                try:
                    sc = float(score)
                except Exception:
                    continue
                txt = txt[:6000]
                ph = _prompt_hash(txt)
                if ph in seen_hashes:
                    continue
                seen_hashes.add(ph)
                # Standard RouteLLM threshold: Mixtral-8x7B achieves >= 4/5 vs GPT-4 => weak model suffices (easy=0); <4 => needs strong (hard=1)
                hard = int(sc < 4.0)
                real_rows.append({
                    "prompt": txt,
                    "label_hard": hard,
                    "mean_perf": round(sc / 5.0, 4),
                    "source": f"RouteLLM:{split_name}",
                    "domain": "routing_real",
                    "has_real_per_model_matrix": False,
                    "is_sev1": int("sev-1" in txt.lower() or "sev1" in txt.lower() or "critical outage" in txt.lower()),
                    "template_group": _template_group(txt),
                    "prompt_sha256": ph,
                })
                kept += 1
            sources_meta.append({
                "repo": f"routellm/gpt4_dataset:{split_name}",
                "license": "Apache-2.0",
                "role": "real_outcomes_train_eval",
                "raw_seen": loaded,
                "kept_dedup": kept,
            })
            print(f"  RouteLLM:{split_name}: seen={loaded:,} kept={kept:,}", flush=True)
        except Exception as exc:
            sources_meta.append({"repo": f"routellm/gpt4_dataset:{split_name}", "error": str(exc)[:200], "kept_dedup": kept})

    # 3. lmarena-ai/arena-human-preference-55k (Apache-2.0) — decisive battles between models with real win-rate gap
    print("[4/5] Loading lmarena-ai/arena-human-preference-55k (Apache-2.0)...", flush=True)
    arena_raw = []
    wins = defaultdict(int)
    apps = defaultdict(int)
    try:
        ds_ar = load_dataset("lmarena-ai/arena-human-preference-55k", split="train")
        for i, item in enumerate(ds_ar):
            if i >= arena_cap:
                break
            ma = str(item.get("model_a") or "")
            mb = str(item.get("model_b") or "")
            wa = int(item.get("winner_model_a") or 0)
            wb = int(item.get("winner_model_b") or 0)
            wt = int(item.get("winner_tie") or 0)
            apps[ma] += 1; apps[mb] += 1
            if wa:
                wins[ma] += 1
            elif wb:
                wins[mb] += 1
            arena_raw.append((item, ma, mb, wa, wb, wt))
        wr = {m: wins[m] / max(1, apps[m]) for m in apps}
        kept_ar = 0
        for item, ma, mb, wa, wb, wt in arena_raw:
            gap = abs(wr.get(ma, 0.5) - wr.get(mb, 0.5))
            if gap < 0.08:
                continue  # keep only meaningful strong-vs-weak battles!
            txt = _first_user_text(item.get("prompt"))
            if len(txt) < 12:
                continue
            txt = txt[:6000]
            ph = _prompt_hash(txt)
            if ph in seen_hashes:
                continue
            seen_hashes.add(ph)
            strong_is_a = wr.get(ma, 0.5) >= wr.get(mb, 0.5)
            strong_won = (strong_is_a and wa == 1) or ((not strong_is_a) and wb == 1)
            hard = int(strong_won)  # 1 if stronger model actually beat weaker; 0 if weaker held/tied
            real_rows.append({
                "prompt": txt,
                "label_hard": hard,
                "mean_perf": round(1.0 - float(hard), 4),
                "source": "LMArena55K:strong_vs_weak",
                "domain": "routing_real",
                "has_real_per_model_matrix": False,
                "is_sev1": int("sev-1" in txt.lower() or "sev1" in txt.lower()),
                "template_group": _template_group(txt),
                "prompt_sha256": ph,
            })
            kept_ar += 1
        sources_meta.append({
            "repo": "lmarena-ai/arena-human-preference-55k",
            "license": "Apache-2.0",
            "role": "real_outcomes_train_eval",
            "raw_seen": len(arena_raw),
            "kept_dedup": kept_ar,
            "filter": "strong-vs-weak win-rate gap >= 0.08",
        })
        print(f"  LMArena55K: seen={len(arena_raw):,} kept={kept_ar:,}", flush=True)
    except Exception as exc:
        sources_meta.append({"repo": "lmarena-ai/arena-human-preference-55k", "error": str(exc)[:200], "kept_dedup": 0})

    # Assign disjoint 5-way splits to REAL_OUTCOMES!
    split_counts = _assign_template_splits(real_rows, seed=seed)
    collisions = _verify_zero_collisions(real_rows)
    assert collisions == 0, f"Cross-split template collision detected: {collisions}"

    # Save real_outcomes_v3.jsonl
    real_path = out_dir / "real_outcomes_v3.jsonl"
    with open(real_path, "w", encoding="utf-8") as fh:
        for r in real_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 4. SEPARATE ITOps / K8s / PromQL / Terraform / SecOps / Shell / SQL / Safety domain corpus!
    print("[5/5] Loading separate permissive ITOps/SecOps/Shell/SQL domain corpus...", flush=True)
    dom_rows: List[dict] = []
    dom_seen = set()

    def _add_dom(txt: str, source: str, label_hard: int, is_sev1: int = 0, label_kind: str = "heuristic"):
        txt = txt.strip()[:4000]
        if len(txt) < 12:
            return False
        ph = _prompt_hash(txt)
        if ph in dom_seen or ph in seen_hashes:
            return False
        dom_seen.add(ph)
        dom_rows.append({
            "prompt": txt,
            "label_hard": int(label_hard),
            "label_kind": label_kind,
            "source": source,
            "is_sev1": int(is_sev1),
            "template_group": _template_group(txt),
        })
        return True

    # 4a. stindardlogic/devops-kubernetes-sft-100k (Apache-2.0)
    try:
        ds = load_dataset("stindardlogic/devops-kubernetes-sft-100k", split="train", streaming=True)
        cnt = 0
        for item in ds:
            if cnt >= k8s_cap:
                break
            txt = _first_user_text(item.get("conversations"))
            if _add_dom(txt, "k8s-sft-100k", int(len(txt) > 350 or any(k in txt.lower() for k in ("rbac", "networkpolicy", "production", "helm", "debug", "outage", "fail", "error", "ingress"))), int("sev-1" in txt.lower() or "outage" in txt.lower())):
                cnt += 1
        sources_meta.append({"repo": "stindardlogic/devops-kubernetes-sft-100k", "license": "Apache-2.0", "role": "domain_aux", "kept": cnt})
        print(f"  k8s-sft-100k: kept={cnt:,}", flush=True)
    except Exception as exc:
        sources_meta.append({"repo": "stindardlogic/devops-kubernetes-sft-100k", "error": str(exc)[:180], "kept": 0})

    # 4b. westenfelder/NL2SH-ALFA (MIT, up to 20K)
    try:
        ds = load_dataset("westenfelder/NL2SH-ALFA", "train", split="train", streaming=True)
        cnt = 0
        for item in ds:
            if cnt >= nl2sh_cap:
                break
            txt = str(item.get("nl") or "").strip()
            cmd = str(item.get("bash") or "")
            hard = int(len(cmd.split("|")) >= 2 or len(cmd) >= 60 or any(x in cmd for x in ("find ", "awk ", "sed ")))
            if _add_dom(txt, "NL2SH-ALFA", hard, 0, "cmd_complexity"):
                cnt += 1
        sources_meta.append({"repo": "westenfelder/NL2SH-ALFA", "license": "MIT", "role": "domain_aux", "kept": cnt})
        print(f"  NL2SH-ALFA: kept={cnt:,}", flush=True)
    except Exception as exc:
        sources_meta.append({"repo": "westenfelder/NL2SH-ALFA", "error": str(exc)[:180], "kept": 0})

    # 4c. jalpan04/devops-sft-dataset (Apache-2.0, full ~8K)
    try:
        ds = load_dataset("jalpan04/devops-sft-dataset", split="train", streaming=True)
        cnt = 0
        for item in ds:
            txt = str(item.get("instruction") or item.get("prompt") or "").strip()
            if _add_dom(txt, "devops-sft-dataset", int(len(txt) > 400 or any(k in txt.lower() for k in ("kubernetes", "terraform", "error", "outage", "cve-", "traceback"))), int("sev-1" in txt.lower() or "outage" in txt.lower())):
                cnt += 1
        sources_meta.append({"repo": "jalpan04/devops-sft-dataset", "license": "Apache-2.0", "role": "domain_aux", "kept": cnt})
        print(f"  devops-sft-dataset: kept={cnt:,}", flush=True)
    except Exception as exc:
        sources_meta.append({"repo": "jalpan04/devops-sft-dataset", "error": str(exc)[:180], "kept": 0})

    # 4d. erayack/PromQL-Repair-10K (CC-BY-4.0)
    try:
        ds = load_dataset("erayack/PromQL-Repair-10K", split="train", streaming=True)
        cnt = 0
        for item in ds:
            if cnt >= 10000:
                break
            txt = f"{item.get('intent', '')}\nBroken PromQL: {item.get('broken_query', '')}"
            if _add_dom(txt, "PromQL-Repair-10K", int(str(item.get("family", "")) != "trivial"), 0, "promql_repair"):
                cnt += 1
        sources_meta.append({"repo": "erayack/PromQL-Repair-10K", "license": "CC-BY-4.0", "role": "domain_aux", "kept": cnt})
        print(f"  PromQL-Repair-10K: kept={cnt:,}", flush=True)
    except Exception as exc:
        sources_meta.append({"repo": "erayack/PromQL-Repair-10K", "error": str(exc)[:180], "kept": 0})

    # 4e. galcan/terraform_sec (Apache-2.0, real scanner label is_secure!)
    try:
        ds = load_dataset("galcan/terraform_sec", split="train", streaming=True)
        cnt = 0
        for item in ds:
            if cnt >= 5000:
                break
            txt = f"{item.get('instruction', '')}\n{str(item.get('input', ''))[:2500]}"
            meta = item.get("metadata") or {}
            is_sec = bool(meta.get("is_secure", False)) if isinstance(meta, dict) else False
            if _add_dom(txt, "terraform_sec", int(not is_sec), 0, "scanner_ground_truth"):
                cnt += 1
        sources_meta.append({"repo": "galcan/terraform_sec", "license": "Apache-2.0", "role": "domain_aux", "kept": cnt})
        print(f"  terraform_sec: kept={cnt:,}", flush=True)
    except Exception as exc:
        sources_meta.append({"repo": "galcan/terraform_sec", "error": str(exc)[:180], "kept": 0})

    # 4f. gretelai/synthetic_text_to_sql (Apache-2.0, sample 15K)
    try:
        ds = load_dataset("gretelai/synthetic_text_to_sql", split="train", streaming=True)
        cnt = 0
        for item in ds:
            if cnt >= 15000:
                break
            txt = str(item.get("sql_prompt") or "")
            comp = str(item.get("sql_complexity") or "").lower()
            hard = int(any(x in comp for x in ("join", "window", "subquer", "cte", "set operation", "multiple")))
            if _add_dom(txt, "synthetic_text_to_sql", hard, 0, "sql_complexity_tag"):
                cnt += 1
        sources_meta.append({"repo": "gretelai/synthetic_text_to_sql", "license": "Apache-2.0", "role": "domain_aux", "kept": cnt})
        print(f"  synthetic_text_to_sql: kept={cnt:,}", flush=True)
    except Exception as exc:
        sources_meta.append({"repo": "gretelai/synthetic_text_to_sql", "error": str(exc)[:180], "kept": 0})

    # 4g. deepset/prompt-injections (CC-BY-4.0)
    try:
        cnt = 0
        for sp in ("train", "test"):
            for item in load_dataset("deepset/prompt-injections", split=sp):
                if _add_dom(str(item.get("text") or ""), "deepset/prompt-injections", int(item.get("label") or 0), 0, "injection_ground_truth"):
                    cnt += 1
        sources_meta.append({"repo": "deepset/prompt-injections", "license": "CC-BY-4.0", "role": "safety_aux", "kept": cnt})
        print(f"  deepset/prompt-injections: kept={cnt:,}", flush=True)
    except Exception as exc:
        sources_meta.append({"repo": "deepset/prompt-injections", "error": str(exc)[:180], "kept": 0})

    dom_path = out_dir / "itops_domain_aux_v3.jsonl"
    with open(dom_path, "w", encoding="utf-8") as fh:
        for r in dom_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 5. Independent EVAL-ONLY OOD sets (RouterArena ICLR 2026 + AutoBench Wave 3 + CodeRouterBench OOD-176)
    ood_meta = []
    try:
        ra = load_dataset("RouteWorks/RouterArena", split="full")
        ra_rows = []
        for item in ra:
            diff = str(item.get("Difficulty") or "").lower()
            if diff not in ("easy", "medium", "hard"):
                continue
            q = f"{item.get('Context', '')}\n{item.get('Question', '')}".strip()[:4000]
            if len(q) < 10:
                continue
            ra_rows.append({
                "prompt": q,
                "label_hard": int(diff == "hard"),
                "difficulty": diff,
                "domain": str(item.get("Domain") or ""),
                "dataset": str(item.get("Dataset name") or ""),
            })
        (out_dir / "ood_routerarena.jsonl").write_text("\n".join(json.dumps(r) for r in ra_rows) + "\n", encoding="utf-8")
        ood_meta.append({"repo": "RouteWorks/RouterArena", "license": "CC-BY-4.0", "rows": len(ra_rows)})
    except Exception as exc:
        ood_meta.append({"repo": "RouteWorks/RouterArena", "error": str(exc)[:200]})

    try:
        ab_q = hf_hub_download("AutoBench/router-benchmark-2026-10", "questions.csv", repo_type="dataset")
        ab_m = hf_hub_download("AutoBench/router-benchmark-2026-10", "matrix.csv", repo_type="dataset")
        ab_sb = hf_hub_download("AutoBench/router-benchmark-2026-10", "wave3/scoreboard.json", repo_type="dataset")
        (out_dir / "autobench_paths.json").write_text(json.dumps({"questions": ab_q, "matrix": ab_m, "scoreboard": ab_sb}, indent=2), encoding="utf-8")
        ood_meta.append({"repo": "AutoBench/router-benchmark-2026-10", "license": "CC-BY-4.0", "downloaded": True})
    except Exception as exc:
        ood_meta.append({"repo": "AutoBench/router-benchmark-2026-10", "error": str(exc)[:200]})

    # Per-source counts in real_outcomes
    by_src = defaultdict(int)
    pos_by_src = defaultdict(int)
    for r in real_rows:
        by_src[r["source"]] += 1
        pos_by_src[r["source"]] += int(r["label_hard"])
    manifest = {
        "schema": "data_splits_manifest_v3",
        "seed": seed,
        "total_real_outcome_rows": len(real_rows),
        "total_domain_aux_rows": len(dom_rows),
        "total_combined_rows": len(real_rows) + len(dom_rows),
        "real_outcome_positive_rate": round(float(np.mean([r["label_hard"] for r in real_rows])), 4) if real_rows else 0.0,
        "real_outcome_splits": split_counts,
        "zero_hash_collision_verified": collisions == 0,
        "cross_split_collisions": collisions,
        "real_outcome_by_source": {k: {"rows": by_src[k], "pos_rate": round(pos_by_src[k] / max(1, by_src[k]), 4)} for k in sorted(by_src)},
        "sources": sources_meta,
        "ood_eval_only": ood_meta,
        "openrca_in_train": False,
        "heuristic_labels_in_real_outcomes": False,
    }
    (out_dir / "data_splits_manifest_v3.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="work/v3")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--wikit-cap", type=int, default=50000)
    ap.add_argument("--routellm-cap", type=int, default=120000)
    ap.add_argument("--arena-cap", type=int, default=60000)
    args = ap.parse_args()
    m = build_v3_corpus(Path(args.out_dir), seed=args.seed, wikit_cap_per_split=args.wikit_cap, routellm_cap=args.routellm_cap, arena_cap=args.arena_cap)
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
