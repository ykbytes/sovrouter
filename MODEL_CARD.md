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

# Model Card — `SovRouter v6`

- **Model Hub:** [`tokens/sovrouter`](https://huggingface.co/tokens/sovrouter) (public, Apache-2.0)
- **Companion Security Guard:** [`tokens/mcpshield-guard-v3`](https://huggingface.co/tokens/mcpshield-guard-v3) ([`ykbytes/mcpshield-bench`](https://github.com/ykbytes/mcpshield-bench))
- **Source Code, Rust Proxy & Dashboard:** [`ykbytes/sovrouter`](https://github.com/ykbytes/sovrouter)
- **Base Encoder:** [`ibm-granite/granite-embedding-107m-multilingual`](https://huggingface.co/ibm-granite/granite-embedding-107m-multilingual) (Apache-2.0, `107M` params, frozen FP32 ONNX)
- **Production Runtime:** Zero-unsafe Rust gateway & CLI (`ort = "=2.0.0-rc.15"`, `tokenizers = "0.23"`, `GraphOptimizationLevel::Level3`)

## What Changed in v6 (Post-Audit Redesign)

SovRouter v6 addresses every finding from the independent technical audit of v5:
1. **Strict leak elimination:** Removed `4,194` cross-task contaminated or non-positive-price records; rebuilt `Domain6` cleanly (`4,804` train rows, `0` overlap across all tasks).
2. **Tariff-decoupled cost modeling:** Predicts log output tokens (`Duan smearing`) separately from live-editable `(input_usd_per_token, output_usd_per_token)` tariffs — allowing instant pricing updates without retraining and fixing v5's RouterArena pricing-shift collapse.
3. **Ridge + Pairwise-Weighted Residual MLP in Rust:** Combines linear `CARROT-Ridge` with a compact 2-layer residual MLP (`mlp_blend`) evaluated directly inside zero-unsafe Rust with `≤ 3.78e-7` numerical parity across 64 fixtures per artifact.
4. **Strict UCB budget enforcement & fixed-mixture baselines:** Every operating point is compared against the **best feasible fixed 2-arm mixture** at the exact same test budget with **10,000-sample paired bootstrap 95% CIs**.
5. **Cryptographic startup binding:** Every artifact records `encoder_sha256` and `tokenizer_sha256` and fails closed on mismatch.

## Shipped Artifacts (Hugging Face)

| File | Size | Format | Role |
| :--- | ---: | :--- | :--- |
| `granite_107m_multi_fp32.onnx` | `428.10 MB` | ONNX FP32 | **Production default** frozen multilingual encoder (`SHA-256: 387e6f91...`) |
| `tokenizer.json` | `17.08 MB` | HF JSON | Offline/air-gapped tokenizer (`SHA-256: cda40601...`) |
| `router_v6_flagship_13.json` | `2.5 MB` | JSON | Tariff-decoupled Ridge+MLP head for `flagship_13` (`13` models) |
| `router_v6_local_8b.json` | `2.6 MB` | JSON | Tariff-decoupled Ridge+MLP head for `local_8b` (`20` open-weight models) |
| `router_v6_r2_openweight_budget.json` | `2.7 MB` | JSON | Tariff-decoupled Ridge+MLP head for `r2_openweight_budget` (`12` model×budget arms) |
| `router_v6_wmo_routerbench_9.json` | `2.3 MB` | JSON | Tariff-decoupled Ridge+MLP head for `wmo_routerbench_9` (`9` frontier models) |
| `domain_6class_v6.json` | `149 KB` | JSON | Zero-leakage 6-domain classifier (`93.29%` acc / `92.78%` macro-F1) |

## Verified Results & Live Rust `ort` Parity (`reports_v6/`)

| Artifact | Budget Cap | Retained vs `m_ref` | Cost Saved | Δ vs Best Fixed Mix `[95% CI]` | Rust Parity | `max\|Δq\|` | Rust p50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `router_v6_flagship_13.json` | `50%` | **`102.14%`** | **`60.89%`** | **`+4.78 pp`** `[+3.19, +6.36]` | `64/64` | `1.73e-7` | `7.06 ms` |
| `router_v6_local_8b.json` | `75%` | **`101.35%`** | **`35.11%`** | **`+7.08 pp`** `[+5.43, +8.73]` | `64/64` | `2.68e-7` | `16.06 ms` |
| `router_v6_r2_openweight_budget.json` | `75%` | **`99.84%`** | **`25.53%`** | **`+1.88 pp`** `[+1.28, +2.47]` | `64/64` | `3.78e-7` | `12.43 ms` |
| `router_v6_wmo_routerbench_9.json` | `75%` | **`100.00%`** | **`57.87%`** | `+0.75 pp` `[-0.98, +2.82]` | `64/64` | `7.77e-8` | `22.60 ms` |
| `domain_6class_v6.json` | — | `93.29%` acc | `92.78%` macro-F1 | Zero cross-task leakage | `64/64` | `3.01e-7` (`prob`) | — |

## Honest Limitations

1. **Small-N coding pools (`CodeRouterBench ood176`, `n = 176`):** Under matched spend on 5-fold nested CV (`112` inner train rows), multi-arm routing overfits (`35.23%` vs `gpt-5.4` `64.20%`). Do not deploy learned multi-arm routing on `< 500` labeled prompts; fall back to `m_ref`.
2. **R2 action-space attribution:** On `r2_openweight_budget`, single-model adaptive token budgeting on `Qwen3-Next-80B` accounts for nearly all savings (`100.28%` retained @ `27.07%` saved), whereas `flagship_13` and `local_8b` demonstrate large multi-model switching gains (`+4.78 pp` and `+7.08 pp` over the best fixed 2-arm mixture).
3. **FP32 ONNX required:** Uncalibrated PTQ INT8 degrades Granite-107M embeddings (`cosine = 0.62146`). Use the shipped FP32 ONNX.
4. **Licensing:** Apache-2.0 (`LICENSE`).
