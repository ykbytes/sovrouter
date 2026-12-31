---
name: synapsegate-v5-recursive-lab
description: Multi-hour autonomous recursive v4->v5 enhancement contract for ykbytes/synapsegate@v5-openweight-recursive — expanded datasets, 10-dim model capability features, Dec 2026 open-weight catalog, QAT INT8, AutoBench W3 long-context routing, Live KV-cache hooks, and strict commit-diff gates.
---

# SynapseGate v5 — Autonomous Multi-Hour Research & Engineering Lab

## 1. Exact Repo, Branch & Staging Targets (Non-Negotiable)
- **GitHub Repo:** `ykbytes/synapsegate` (public, Apache-2.0) — work **EXCLUSIVELY** on branch **`v5-openweight-recursive`** (already branched from `main@e957cf5`).
  - **NEVER** modify or push to `ykbytes/synapsegate@main`!
  - **NEVER** push to deleted `ykbytes/llm-optimiser` branches!
- **HF Staging Target:** private **`tokens/synapsegate-router-1m-v2`** under prefix **`v5/`**!
  - **NEVER** overwrite public `tokens/synapsegate-router` (`v4.0` stays untouched until human merge!).
- **Reading existing repo files:** `mcp__github-hub__get_file_contents` NOW delivers full file bytes natively (fixed in `ks-harness:r24`!). `mcp__web-search__fetch_url("https://raw.githubusercontent.com/ykbytes/synapsegate/e957cf511a6bb369258cc5a6a33e9f684dccfbcf/<path>")` is also available as a fallback.
- **GitHub Push Rule (CRITICAL):**
  - Producers write COMPLETE merged files ONLY via `workspace_submit_patch` — **NO** producer may call `push_files`!
  - ONLY `ml-integrator` pushes to `ykbytes/synapsegate@v5-openweight-recursive` via `mcp__github-hub__push_files` (`<= 8` files/call; make multiple calls if more files exist).
  - **FORBIDDEN:** Status-marker stub files (`GITHUB_PUSH_STATUS.md`, `push_status.md`, `status_marker.md`, `placeholder.md`) are **hard-blocked** by `workspace_check` and reviewers!
  - Both `ml-integrator` AND `ml-reviewer` MUST call `mcp__github-hub__get_commit(sha=...)` and verify EVERY integrated workspace file actually appears in the pushed GitHub commit!

## 2. Live Colab L4 GPU Protocol (Zero-Timeout Multi-Hour Training!)
- Live GPU verified: **NVIDIA L4 (23,034 MiB VRAM), PyTorch 2.14.1+cu130, CUDA=True**.
- **Exact `colab-mcp` call sequence (case-sensitive camelCase!):**
  1. `mcp__colab-mcp__add_code_cell(cellIndex=0, language="python", code="...")` → returns **`{"newCellId": "<id>"}`**.
  2. `mcp__colab-mcp__run_code_cell(cellId="<newCellId>")` → executes cell and returns `outputs`.
  3. Use `mcp__colab-mcp__update_cell(cellId=..., content=...)` or `delete_cell(cellId=...)` to keep the notebook tidy.
- **Background long-running training pattern (prevents 300s MCP timeouts!):**
  - For ANY training job taking >90s, launch it detached via `subprocess.Popen(["python3", "-u", "/content/script.py"], stdout=open("/content/train.log","w"), stderr=subprocess.STDOUT)` and record its PID in `/content/train.pid`.
  - Poll in short `< 60s` `run_code_cell` checks (`ps -p $(cat /content/train.pid) || echo DONE; tail -n 30 /content/train.log`) until complete, then read measured JSON reports!
- **Artifact upload:** Upload ONNX checkpoints, rendered PNG charts, and reports from Colab to private **`tokens/synapsegate-router-1m-v2`** under `v5/` via **`mcp__colab-mcp__colab_transfer_to_huggingface(remote_path=..., repo_id="tokens/synapsegate-router-1m-v2", path_in_repo="v5/...", repo_type="model", private=True, commit_message=...)`**.
- **Binary file rule:** NEVER stuff raw binary PNGs into UTF-8 `workspace_submit_patch`! Write `.py` chart-rendering scripts (`scripts/render_v5_charts.py`) + `.json` / `.md` / `.svg` into the workspace, render PNGs on Colab, upload PNGs to HF `v5/charts/`, and record exact HF paths + SHA256s in `reports/v5_hf_staging_manifest.json`.

## 3. Locked `v4.0` Baseline Floors (Zero Regression Permitted!)
Every `v5` experiment MUST measure against these exact `v4.0` (`main@e957cf5`) numbers and **only promote changes that match or beat them**:
- Clean real-outcome `ettin-68m` v4 fused (`247,022` rows, `LMArena55K` excluded, `test = 28,300`): **`ROC-AUC >= 0.8810`**, **`ECE_platt <= 0.0158`**, **CRC `3/3` PASS** (`α=0.01/0.03/0.05`).
- `Wikit` 6-bench (`14,175`): **`AUC >= 0.8385`**, `ECE <= 0.0132`.
- `RouterArena` OOD (`8,396`, eval-only): **`AUC >= 0.6439`** (`CS/IT >= 0.7557`, `Language >= 0.7618`, `Science >= 0.7146`).
- `AutoBench Wave 3` OOD (`252`, eval-only): `v4` = **`0.5748 [0.5042, 0.6417]`** — **PRIMARY v5 TARGET: BEAT raw `len(prompt) = 0.6504`!**
- Single-model frontier replay (`Wikit/RoutingCompendium-cost`):
  - `RouterBench`: `CARROT 0.6932 @ 0.885` (`+0.90 pp, -14.5%` vs `Yi-34B-Chat`).
  - `Sprout`: `Ensemble 0.8053 @ $0.245/M` (`+0.13 pp, -6.9%` vs `gpt-4o-mini`) / `CARROT 0.8258 @ $0.350/M`.
  - `FusionBench` (`40` models, `20` `_think`): `CARROT 0.7149 @ $0.240/M` (`+3.12 pp` vs hull, `-73.4%` vs `$0.90/M`) / `Ensemble 0.7202 @ $0.420/M`.
- ONNX parity (`32..512` tok): FP32 **`r = 1.00000`**, **PRIMARY v5 TARGET: QAT INT8 `r >= 0.99`, `top-1 >= 99%`** (replacing `v4` PTQ `r = 0.907–0.930`).
- Pure-Rust Stage-0 (`#![forbid(unsafe_code)]`, edition `2024`): `B6_v3 p50 <= 60 µs`, `1.11e-16` parity, `4.19 MB` scan+Drain3 `<= 90 ms` p50, **`210/210` red-team**.

## 4. Expanded Data, Features & Open-Weight Coverage Scope
- **10-Dim Model Capability Profile Features (`skills_v5`):** `coding`, `reasoning`, `math`, `science`, `long_context`, `itops_sre`, `tool_use`, `multilingual_eu`, `instruction_following`, `safety_compliance`.
- **Multi-Source Permissive Dataset Expansion (`build_v5_multisource_dataset.py`):** Wikit/RouterBench/Sprout/FusionBench/OpenSWETraces_3di + DevOps SFT + NL2SH-ALFA + AutoBench W3 (eval-only!) + live-verified permissive HF coding/science/ITOps/EU-multilingual routing datasets — strict fail-closed SPDX license filter (exclude CC-BY-NC / AGPL / MNPL / LMArena55K!) and Drain3 template-disjoint splits.
- **Full Dec 2026 Open-Weight Catalog (`>= 50` real models, `185+` OpenRouter candidates audited):** Qwen3/3.5/3.8/4, DeepSeek V4/V4.1 Flash/R1, Mistral Small 4/Large 4/5 Flash/Nano/Ministral/Devstral, Gemma 4/3, NVIDIA Nemotron 3/3.5, OpenAI gpt-oss 20B/120B, Z.ai GLM-4.7/5/5.1/5.3, Moonshot Kimi K2.5–K3.2, MiniMax M2.5–M4, Tencent HY4, Baidu ERNIE 5.5 Flash, IBM Granite 4.2, Microsoft Phi-4, Ai2 OLMo 3.1, SmolLM3, TNGTech, Meta Llama EU license check. Conservative SPDX rules (`Apache-2.0`/`MIT` only in `permissive_eu`; Llama/Codestral = `eu_blocked`; uncertain = `review_required`).
- **Research Depth:** Verify `>= 13` NEW 2025–2026 arXiv papers (appended to 39 existing -> `>= 52` valid BibTeX entries) covering QAT INT8/outlier-free encoders, long-context multi-window routing, adaptive thinking budgets (ARES/TAB/RACE/MOSAIC), ZMQ KV-cache scheduling, and EU sovereign AI licensing.

## 5. Recursive Enhancement Loop (Mandatory in Every Phase)
1. **Read & Diagnose:** Read live `ykbytes/synapsegate@v5-openweight-recursive` files and `reports/*.json` via `github-hub get_file_contents`.
2. **Hypothesize:** State a falsifiable metric delta vs `v4.0` floor.
3. **Implement / Run:** Zero stubs (`rng.random()`, `torch.zeros`, `todo!()`, `unimplemented!()`, `NotImplementedError`, empty JSON `[]` stubs, or fake status markers = instant hard-fail).
4. **Measure & Critique:** Record exact held-out test, OOD (`RouterArena`, `AutoBench W3`), and parity JSON. Log discarded/regressed hypotheses honestly in `reports/v5_recursive_changelog.json`!
5. **Commit & Diff-Verify:** ONLY `ml-integrator` pushes ALL real files (`<= 8` files/call) to `ykbytes/synapsegate@v5-openweight-recursive`, then verifies with `get_commit(sha=...)`.
6. **Hard Privacy & Safety:** Zero raw prompts in `AuditRecord` or `POST /admin/feedback`. Zero secrets/PATs/private IPs/internal cluster names/local `/home/` paths in `ykbytes/synapsegate`!
