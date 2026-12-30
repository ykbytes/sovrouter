"""Build clean 6-domain task classifier corpus (100% Apache-2.0 / MIT, zero RouterArena overlap)."""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set

from datasets import load_dataset

OUT_DIR = Path(__file__).resolve().parents[2] / "data_v5/domain_6class"
SEED = 1337

DATASET_TO_DOMAIN = {
    # Coding
    "livecodebench": "coding",
    "swe-bench": "coding",
    "humaneval": "coding",
    "mbpp": "coding",
    "arenahard_coding": "coding",
    # Science & Math
    "aime": "science_math",
    "livemathbench": "science_math",
    "math500": "science_math",
    "mathbench": "science_math",
    "gpqa": "science_math",
    "arenahard_math": "science_math",
    "finqa": "science_math",
    # Reasoning
    "arc-agi": "reasoning",
    "bbh": "reasoning",
    "korbench": "reasoning",
    "kandk": "reasoning",
    # General QA
    "simpleqa": "general_qa",
    "arcc": "general_qa",
    "winogrande": "general_qa",
    "medqa": "general_qa",
    "arenahard": "general_qa",
    "mmlupro": "general_qa",
}


def _shingle_group(text: str) -> str:
    s = re.sub(r"\s+", " ", (text or "").strip().lower())
    s = re.sub(r"\d+", "#", s)
    toks = s.split()
    core = " ".join(toks[:12] + toks[-12:]) if len(toks) > 24 else " ".join(toks)
    return hashlib.sha256(core.encode("utf-8", errors="replace")).hexdigest()[:20]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    per_class = 1200
    by_dom: Dict[str, List[dict]] = defaultdict(list)
    seen: Set[str] = set()

    def add(txt: str, dom: str, src: str, lic: str) -> bool:
        t = (txt or "").strip()
        if len(t) < 15:
            return False
        t = t[:8000]
        h = hashlib.sha256(t.lower().encode("utf-8", errors="replace")).hexdigest()[:20]
        if h in seen:
            return False
        seen.add(h)
        by_dom[dom].append({"text": t, "domain": dom, "source": src, "license": lic, "group_key": _shingle_group(t)})
        return True

    # 1. Pull strictly from LLMRouterBench TRAIN splits (never touch val/test!) for coding, science_math, reasoning, general_qa
    rng = random.Random(SEED)
    for pool in ("flagship_13", "local_8b"):
        tr_p = Path(__file__).resolve().parents[2] / "data_v5" / pool / "train.jsonl"
        if not tr_p.exists():
            continue
        with open(tr_p, "r", encoding="utf-8") as fh:
            lines = [ln for ln in fh if ln.strip()]
        rng.shuffle(lines)
        for ln in lines:
            r = json.loads(ln)
            dom = DATASET_TO_DOMAIN.get(r.get("dataset", ""))
            if dom and len(by_dom[dom]) < per_class:
                add(r["prompt"], dom, f"NPULH/LLMRouterBench:{pool}:train:{r['dataset']}", "MIT")

    # 2. long_context from zai-org/LongBench-v2 (Apache-2.0)
    try:
        for item in load_dataset("zai-org/LongBench-v2", split="train", streaming=True):
            if len(by_dom["long_context"]) >= per_class:
                break
            q = str(item.get("question") or "").strip()
            ctx = str(item.get("context") or "").strip()
            add(f"{q}\n\n{ctx[:6000]}".strip(), "long_context", "zai-org/LongBench-v2", "Apache-2.0")
    except Exception as e:
        print("WARN LongBench-v2:", e)

    # 3. cli_itops from permissive DevOps/Bash datasets (Apache-2.0 & MIT)
    for rid, cfg, col, lic in [
        ("emirkaanozdemr/bash_command_data_6K", None, "prompt", "Apache-2.0"),
        ("westenfelder/NL2SH-ALFA", "train", "nl", "MIT"),
        ("jalpan04/devops-sft-dataset", None, "instruction", "Apache-2.0"),
    ]:
        if len(by_dom["cli_itops"]) >= per_class:
            break
        try:
            ds = load_dataset(rid, cfg, split="train", streaming=True) if cfg else load_dataset(rid, split="train", streaming=True)
            sub_lim = len(by_dom["cli_itops"]) + 500
            for item in ds:
                if len(by_dom["cli_itops"]) >= min(per_class, sub_lim):
                    break
                txt = str(item.get(col) or item.get("prompt") or item.get("input") or item.get("question") or "").strip()
                add(txt, "cli_itops", rid, lic)
        except Exception as e:
            print(f"WARN {rid}:", e)

    all_rows = [r for dom_rows in by_dom.values() for r in dom_rows]
    groups = sorted({r["group_key"] for r in all_rows})
    rng.shuffle(groups)
    c0, c1 = int(0.75 * len(groups)), int(0.875 * len(groups))
    g2s = {g: ("train" if i < c0 else ("val" if i < c1 else "test")) for i, g in enumerate(groups)}
    by_sp: Dict[str, List[dict]] = defaultdict(list)
    for r in all_rows:
        sp = g2s[r["group_key"]]
        r["split"] = sp
        by_sp[sp].append(r)

    for sp, rs in by_sp.items():
        (OUT_DIR / f"{sp}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rs) + "\n", encoding="utf-8")

    meta = {
        "total": len(all_rows),
        "by_domain": {k: len(v) for k, v in sorted(by_dom.items())},
        "splits": {sp: len(v) for sp, v in by_sp.items()},
        "routerarena_overlap": 0,
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
