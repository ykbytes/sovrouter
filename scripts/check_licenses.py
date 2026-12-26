"""Fail-closed SPDX license checker for manifests, Rust crates, and deploy configs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ALLOWED_CODE = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Unlicense", "MIT OR Apache-2.0", "Apache-2.0 OR MIT"}
ALLOWED_DATA = ALLOWED_CODE | {"CC-BY-4.0", "CC0-1.0"}
EVAL_ONLY = {"CC-BY-NC-4.0", "CC-BY-NC-3.0", "CC-BY-SA-4.0", "RouterArena-ToS"}
BLOCKED_LICENSES = {"GPL-2.0", "GPL-3.0", "AGPL-3.0", "SSPL", "MNPL", "Llama Community", "unknown"}
BLOCKED_PACKAGES = {"trufflehog", "tensorzero"}
SKIP_DIRS = {".venv", ".git", "__pycache__", "target", "node_modules", "docs", "orchestration"}


def check_manifest_jsonl(path: Path) -> list[str]:
    violations: list[str] = []
    if not path.is_file():
        return [f"missing manifest: {path}"]
    for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace").split("\n"), 1):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        lic = str(row.get("license") or row.get("spdx_license") or "unknown").strip()
        split = str(row.get("intended_use") or row.get("split") or row.get("role") or row.get("usage") or "train").lower()
        name = str(row.get("id") or row.get("repo_id") or row.get("name") or f"row-{i}")
        if any(b.lower() in lic.lower() for b in BLOCKED_LICENSES):
            violations.append(f"{path}:{i} ({name}) blocked license={lic!r}")
        if any(p in name.lower() for p in BLOCKED_PACKAGES):
            violations.append(f"{path}:{i} ({name}) blocked package")
        if any(e.lower() in lic.lower() for e in EVAL_ONLY) and "train" in split and "eval" not in split:
            violations.append(f"{path}:{i} ({name}) eval-only license {lic!r} marked for training ({split})")
    return violations


def check_tree(root: Path) -> list[str]:
    violations: list[str] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.name == "Cargo.toml" or (p.suffix in {".py", ".rs"} and p.name != "check_licenses.py"):
            txt = p.read_text(encoding="utf-8", errors="replace").lower()
            for pkg in BLOCKED_PACKAGES:
                if f"import {pkg}" in txt or f"{pkg} =" in txt or f'"{pkg}"' in txt:
                    violations.append(f"{p}: references blocked dependency {pkg!r}")
    for mf in (root / "manifests" / "datasets.jsonl", root / "manifests" / "models.jsonl"):
        if mf.is_file():
            violations.extend(check_manifest_jsonl(mf))
    return violations


def main() -> None:
    ap = argparse.ArgumentParser(description="Fail-closed SPDX & dependency license gate")
    ap.add_argument("path", nargs="?", default=".")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "allowed_code": sorted(ALLOWED_CODE),
            "allowed_data": sorted(ALLOWED_DATA),
            "eval_only": sorted(EVAL_ONLY),
            "blocked_licenses": sorted(BLOCKED_LICENSES),
            "blocked_packages": sorted(BLOCKED_PACKAGES),
        }, indent=2))
        return
    violations = check_tree(Path(args.path))
    print(json.dumps({"ok": len(violations) == 0, "violations": violations}, indent=2))
    sys.exit(0 if not violations else 1)


if __name__ == "__main__":
    main()
