---
license: apache-2.0
language:
  - en
  - fr
  - de
  - es
  - it
  - nl
  - pl
  - pt
pipeline_tag: text-classification
library_name: onnx
tags:
  - llm-routing
  - onnx
  - rust
  - aiops
  - itops
  - eu-sovereign
  - granite
  - cost-optimization
  - selective-thinking
  - mcp-security
base_model: ibm-granite/granite-embedding-107m-multilingual
datasets:
  - Wikit/RoutingCompendium-perf
  - AutoBench/router-benchmark-2026-10
  - Lance1573/CodeRouterBench
metrics:
  - roc_auc
  - accuracy
  - macro_f1
---

# Model Card — `SovRouter v5`

- **Model Hub:** [`tokens/sovrouter`](https://huggingface.co/tokens/sovrouter) (public, Apache-2.0 code & artifacts)
- **Companion Security Guard:** [`tokens/mcpshield-guard-v2`](https://huggingface.co/tokens/mcpshield-guard-v2) ([`ykbytes/mcpshield-bench`](https://github.com/ykbytes/mcpshield-bench))
- **Source Code, Rust Proxy & Dashboard:** [`ykbytes/sovrouter`](https://github.com/ykbytes/sovrouter)
- **Base Encoder:** [`ibm-granite/granite-embedding-107m-multilingual`](https://huggingface.co/ibm-granite/granite-embedding-107m-multilingual) (Apache-2.0, `107M` params, multilingual EU support)
- **Production Runtime:** Zero-unsafe Rust gateway & CLI (`ort = "=2.0.0-rc.15"`, `tokenizers = "0.23"`, `GraphOptimizationLevel::Level3`)

## Intended Use

SovRouter v5 is a self-hosted, EU-sovereign AI gateway and model router. On every incoming request it:
1. Runs deterministic L1–L4 MCPShield inspection (Unicode smuggling canonicalization, MCP schema pinning, low-FPR structural rules, bidirectional egress firewall) and optional `mcpshield-guard-v2` neural scoring.
2. Encodes the prompt with `granite-embedding-107m-multilingual` FP32 ONNX (`max|Δ| ≤ 3.87e-6` verified Python↔Rust parity via `ort`, `8.49–32.0 ms` CPU p50 depending on prompt length).
3. Scores every candidate model in the configured pool via `CARROT-Ridge` (per-model ridge quality + cost predictors on `[embedding, struct8]` features) and selects `(model, thinking_mode)` under a val-tuned utility scalar `λ`.
4. Classifies prompt domain across 6 operational categories (`coding`, `science_math`, `reasoning`, `long_context`, `cli_itops`, `general_qa`).

It is **not** a generative LLM and must not replace defense-in-depth authorization, secret management, or human review for irreversible production actions.

## Shipped Artifacts (Hugging Face)

| File | Size | Format | Role |
| :--- | ---: | :--- | :--- |
| `sovrouter_granite_v5_fp32.onnx` | `428.03 MB` | ONNX FP32 (opset 18, `dynamo=True`) | **Production default** multi-task fine-tuned encoder (3 epochs on Tesla T4; PyTorch↔ONNX `max|Δ| = 1.59e-5`) |
| `sovrouter_granite_v5_int8.onnx` | `107.51 MB` | ONNX INT8 dynamic (`reduce_range=True`) | Optional / **NOT recommended** (`mean cosine = 0.62146` vs FP32) |
| `tokenizer.json` | `17.08 MB` | HF JSON | Offline/air-gapped tokenizer |
| `router_flagship_13_v5_ft.json` | `159 KB` | JSON | `CARROT-Ridge` head for `flagship_13` (`13` models, incl. selective thinking) |
| `router_local_8b_v5_ft.json` | `200 KB` | JSON | `CARROT-Ridge` head for `local_8b` (`20` open-weight models) |
| `router_r2_openweight_budget_v5_ft.json` | `129 KB` | JSON | `CARROT-Ridge` head for `r2_openweight_budget` (`12` model×budget configs) |
| `router_wmo_routerbench_9_v5_ft.json` | `110 KB` | JSON | `CARROT-Ridge` head for `wmo_routerbench_9` (`9` 2026 frontier models) |
| `domain_6class_v5_ft.json` | `44 KB` | JSON | 6-domain linear classifier trained on `7,666` clean rows |

## Live Rust `ort` Numerical Parity (`reports_v5/rust_parity.json`)

Executed by the compiled release binary (`./target/release/sovrouter-cli parity --tol 0.0001 --threads 4`) against `sovrouter_granite_v5_fp32.onnx`:

| Artifact | Rows | Top-1 Match | `max_emb_err` | `max_pred_q_err` | `max_pred_cost_err` | Rust `ort` p50 | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `router_flagship_13_v5_ft.json` | 32 | `32/32` | `5.30e-7` | `3.87e-6` | `1.68e-7` | `32.00 ms` | PASS |
| `router_local_8b_v5_ft.json` | 32 | `32/32` | `5.18e-7` | `3.42e-6` | `1.01e-8` | `8.49 ms` | PASS |
| `router_r2_openweight_budget_v5_ft.json` | 32 | `32/32` | `5.25e-7` | `2.77e-6` | `6.52e-9` | `17.36 ms` | PASS |
| `router_wmo_routerbench_9_v5_ft.json` | 32 | `32/32` | `5.59e-7` | `3.23e-6` | `2.39e-8` | `25.22 ms` | PASS |
| `domain_6class_v5_ft.json` | 32 | `32/32` | — | `1.47e-6` (`prob`) | — | — | PASS |

## Evaluation Results — Honest Side-by-Side (GPU Fine-Tuned FP32 vs Frozen CPU INT8)

All routing baselines share the exact same `[embedding, struct8]` features, and `λ` is tuned **strictly on the validation split** before single-shot test evaluation.

| Pool (`train / val / test × M`) | Metric | Best Single Model (`perf`) | Frozen CPU `CARROT-Ridge` | Frozen CPU Ensemble | GPU FT FP32 `CARROT-Ridge` | GPU FT FP32 Ensemble | RoRF (FT / Frozen) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `flagship_13` (`8,785 / 1,899 / 1,882 × 13`) | AUACC | `gemini-2.5-pro` (`0.6076`) | `0.6193` | **`0.6216`** | `0.6150` | `0.6215` | `0.6005` / `0.6078` |
| `local_8b` (`10,346 / 2,185 / 2,186 × 20`) | AUACC | `Qwen3-8B` (`0.6969`) | `0.6972` | **`0.6982`** | `0.6949` | **`0.6982`** | `0.6969` / `0.7000` |
| `r2_openweight_budget` (`21,233 / 4,549 / 4,551 × 12`) | AUACC | `Qwen3-Next-80B@b2000` (`0.7998`) | `0.7845` | `0.7910` | `0.7908` | `0.7903` | **`0.7936`** / `0.7883` |
| `wmo_routerbench_9` (`839 / 179 / 181 × 9`) | AUACC | `opus-4-8` (`0.9448`) | **`0.9643`** | `0.9596` | `0.9558` | `0.9580` | `0.9509` / `0.9606` |
| `AutoBench 2026` (5-fold CV, fold-local median) | `hard_auc` | raw `len(prompt)` (`0.6507`) | **`0.6816`** | — | `0.6702` | — | — |
| `Domain6` (`7,666` rows, expanded) | Acc / Macro-F1 | — | **`0.9329 / 0.9287`** | — | `0.9155 / 0.9058` | — | — |
| `CodeRouterBench ood176` (5-fold nested CV) | AUACC | `gpt-5.4` (`64.20% @ $18.27`) | — | — | **`0.6527`** | — | — |

**Real-token Selective Thinking (`flagship_13`, `qwen3-235b-a22b-2507` vs `thinking-2507`):**
- GPU FT FP32 routed (val-tuned `λ = 0.56489`): **`0.5284`** (`102.47%` of always-think-on `0.5157`), **`86.7%` USD saved** (`$0.00101` vs `$0.00759`), **`61.2%` completion tokens saved** (`1,251.4` vs `3,226.0`), `97.6%` think-off share.

**Key scientific finding (negative transfer):** 3-epoch multi-task fine-tuning (`val_multitask_loss: 3.1279 → 2.7757 → 2.7179` on Tesla T4) tied `local_8b` Ensemble (`0.6982`) and reached `AUACC = 0.6527` on `CodeRouterBench ood176`, but slightly trailed the **frozen** `granite-embedding-107m-multilingual` embeddings on `flagship_13`, `wmo_routerbench_9`, `AutoBench 2026`, and `Domain6`. The fine-tuned FP32 ONNX checkpoint is shipped with verified bit-tight Rust parity; users optimizing purely for linear-head routing on frozen embeddings can swap in the base `granite-embedding-107m-multilingual` FP32 ONNX seamlessly.

## Honest Limitations & Disclosures

1. **PTQ dynamic INT8 degrades embeddings severely:** Even with `reduce_range=True`, uncalibrated dynamic INT8 drops mean cosine similarity vs FP32 to **`0.62146`**. Always deploy **FP32 ONNX** unless you perform quantization-aware training (QAT).
2. **`CodeRouterBench` upstream gap & cost trade-off:** Upstream `id_tasks.jsonl` / `id_test_tasks.jsonl` omit `"prompt"`. Only `ood176_tasks.jsonl` (`n = 176`) contains real prompts. On 5-fold nested CV, the `high_quality_98` operating point reaches **`67.05%`** (`Δ = +2.85 pp`, 95% CI `[-2.29, +7.95] pp` vs `gpt-5.4` `64.20%`) at **`$90.34`** (vs `gpt-5.4` `$18.27`, because it routes 76/176 prompts to `claude-opus-4-6` `$194.91`). Treat this as a realistic Pareto trade-off, not a free lunch.
3. **Tree baseline competitiveness:** On `r2_openweight_budget`, tuned `Not Diamond RoRF (d=24)` (`AUACC = 0.7936`) slightly edges `CARROT-Ridge` (`0.7908`). Linear ridge heads are deployed in Rust because they serialize compactly, execute deterministically in microseconds, and support fast cold-start updates.
4. **EU non-ASCII domain probes:** On 3 short EU non-ASCII domain probes, the 6-class head predicted `['general_qa', 'reasoning', 'general_qa']` — validate domain calibration on your own regional language mix.
5. **Licensing:** Code and trained heads are Apache-2.0 (`LICENSE`). Run `python scripts/check_licenses.py .` to verify SPDX compliance.
