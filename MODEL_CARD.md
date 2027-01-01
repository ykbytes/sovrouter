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
  - irt-cold-start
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
  - brier_score
---

# Model Card — `SynapseGate v9.1` (`Domain6 v9.1` + `IRT v7` + `CARROT-Ridge v6`)

> **v9.1 Update (`reports/v9/domain6_v9_report.json`):** Rebalanced and trained **`domain_6class_v9.json`** (`12,979` SPDX-clean rows: `9,751 / 1,509 / 1,719`, `0` collisions vs `routing_300` / `guard_100` / `expanded`). Blind `routing_300` coarse accuracy jumped **`51.67% → 65.33%`** (`+13.66 pp`, `macro-F1 0.4505 → 0.5477`, `ECE 0.2268 → 0.1603`, **`0` regressions across `10/10` subjects**, multilingual coding `0/6 → 6/6`), `v9.1_test` hit **`89.99%`** (`EN 89.90%` / `non-EN 90.34%`), and live Rust `ort` parity passed **`64/64` (`max_prob_err = 1.32e-7`)**. `irt_coldstart_v7.json` was retained honestly after all 6 v9 IRT ablations regressed on `val_mse` or pool AUC.

> **v9 Runtime & Security Hardening (`reports/v9/v9_summary.json`):** Fixed `carrot_router.rs` prompt-token indexing (`struct8[0]` `n_chars` → `struct8[1]` `tok_count`, eliminating ~3–4× prompt cost inflation; verified `64/64` parity `max_pred_cost_err = 7.06e-10` with `v6_legacy_prompt_tok_adjusted = true`), enforced `require_tools`/`context_window`/`replica_urls` during failover, gated streaming `permit.record_success()` and budget updates on status codes, hardened `mcp_pinner`/`egress`/`rules`/tool-shield against Unicode/backslash/obfuscation bypasses, and raised Rust workspace tests from **`24 → 37` passing**.

- **Model Hub:** [`tokens/synapsegate-router`](https://huggingface.co/tokens/synapsegate-router) (public, Apache-2.0)
- **Companion Security Guard:** [`tokens/synapseguard-v4`](https://huggingface.co/tokens/synapseguard-v4) ([`ykbytes/synapseguard`](https://github.com/ykbytes/synapseguard))
- **Source Code, Rust Proxy & Dashboard:** [`ykbytes/synapsegate`](https://github.com/ykbytes/synapsegate)
- **Base Encoder:** [`ibm-granite/granite-embedding-107m-multilingual`](https://huggingface.co/ibm-granite/granite-embedding-107m-multilingual) (Apache-2.0, `107M` params, frozen FP32 ONNX)
- **Production Runtime:** Zero-unsafe Rust gateway & CLI (`ort = "=2.0.0-rc.15"`, `tokenizers = "0.23"`, `GraphOptimizationLevel::Level3`)

## What Changed in v8 (`Domain6 v8` + Unified `IRT` + Concave `log_rate` Cost + `L1/L3a` Hardening)

Building on v7's leak-free `CARROT-Ridge + Residual MLP` + `IRT Cold-Start v7` foundation:
1. **De-biased Prose/Code/Multilingual `Domain6 v8` (`domain_6class_v8.json`, `115 KB`):** Added **`5,373` SPDX-permissive rows** (`ise-uiuc/Magicoder-OSS-Instruct-75K` MIT, `jalpan04/devops-sft-dataset` Apache-2.0, `TIGER-Lab/TheoremQA` MIT, `openai/gsm8k` MIT, `coastalcph/lex_glue:eurlex` CC-BY-4.0, multilingual `OpenAssistant/oasst1` Apache-2.0, and disjoint synthetic SRE logs) while capping noisy prose `camel-ai/aiops` (`827 → 280`). More than doubled blind `routing_300` coarse domain accuracy from **`23.33% → 51.67%` (`50.00%` proxy incl. Stage-0)** while achieving **`90.49%` acc / `90.43%` macro-F1** on `v8_test` (`n = 1,682`) and **`64/64` Rust `ort` parity (`max|Δp| = 1.11e-7`)**.
2. **Concave `log_rate` Cost & Unified Mixed-Pool IRT Scoring:** Eliminated the `8.5×` CARROT-vs-IRT token asymmetry and `20×` linear log-length penalty that previously inverted `balanced` routing (`easy→80B / hard→7B` and `easy→glm-5.2 / hard→haiku-5.5`). Blind `routing_300` `balanced` mode is now strictly monotonic across both profiles (`R291` `22.9 KB` `etcd` SEV-1 routes to `claude-sonnet-5` / `claude-opus-4.8` on Universal and `Qwen3-Next-80B` on Local EU).
3. **Deterministic `L1/L3a` Obfuscation Hardening:** Added `\xHH` escaped-byte decoding (`canonicalizer.rs`), `>= 3` zero-width smuggling escalation (`L1_canonicalizer`), and hyphen-spaced word deobfuscation (`rules.rs`), raising `G061..G070` deterministic pre-neural detection from `L1 3/10 → 5/10` and `L3a 2/10 → 3/10`.
4. **Honest `IRT Cold-Start v7` Retention:** An experimental pool-centered `irt_coldstart_v8` ablation doubled `val diff_mse` (`2.30 → 4.65`) and regressed `r2_openweight_budget` Brier gain (`+6.66% → +2.48%`), so **`irt_coldstart_v7.json`** remains the production default (archived ablation: `reports/v8/synapsegate_v8_irt_and_domain.json`).

## Shipped Artifacts (Hugging Face)

| File | Size | Format | Role |
| :--- | ---: | :--- | :--- |
| `granite_107m_multi_fp32.onnx` | `428.10 MB` | ONNX FP32 | **Production default** frozen multilingual encoder (`SHA-256: 387e6f91...`) |
| `tokenizer.json` | `17.08 MB` | HF JSON | Offline/air-gapped tokenizer (`SHA-256: cda40601...`) |
| `router_v6_flagship_13.json` | `2.5 MB` | JSON | Tariff-decoupled Ridge+MLP head for `flagship_13` (`13` models) |
| `router_v6_local_8b.json` | `2.6 MB` | JSON | Tariff-decoupled Ridge+MLP head for `local_8b` (`20` open-weight models) |
| `router_v6_r2_openweight_budget.json` | `2.7 MB` | JSON | Tariff-decoupled Ridge+MLP head for `r2_openweight_budget` (`12` model×budget arms) |
| `router_v6_wmo_routerbench_9.json` | `2.3 MB` | JSON | Tariff-decoupled Ridge+MLP head for `wmo_routerbench_9` (`9` frontier models) |
| **`domain_6class_v8.json`** | `115 KB` | JSON | **De-biased prose/code/EU-legal/math/log 6-domain head (`T=1.05`)** (`90.49%` `v8_test`, **`51.67%` blind `300`**) |
| **`irt_coldstart_v7.json`** | `91 KB` | JSON | **Universal IRT cold-start head** (`36,606` prompts, `+6.66%` to `+9.87%` Brier gain; kept over rejected `v8` ablation) |
| `domain_6class_v7.json` | `141 KB` | JSON | Legacy v7 6-domain classifier (`93.21%` old_test acc, `23.33%` blind `300`) |
| `domain_6class_v6.json` | `149 KB` | JSON | Legacy v6 6-domain classifier (`93.29%` acc / `92.78%` macro-F1) |

## Verified Results & Live Rust `ort` Parity (`reports/v6/`, `reports/v7/`, & `reports/v8/`)

| Artifact | Budget Cap | Retained / Metric | Cost Saved / Gain | Δ vs Best Fixed Mix `[95% CI]` | Rust Parity | Max Parity Error | Rust p50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `router_v6_flagship_13.json` | `50%` | **`102.14%`** | **`60.89%`** | **`+4.78 pp`** `[+3.19, +6.36]` | `64/64` | `1.73e-7` (`q`) | `7.06 ms` |
| `router_v6_local_8b.json` | `75%` | **`101.35%`** | **`35.11%`** | **`+7.08 pp`** `[+5.43, +8.73]` | `64/64` | `2.68e-7` (`q`) | `16.06 ms` |
| `router_v6_r2_openweight_budget.json` | `75%` | **`99.84%`** | **`25.53%`** | **`+1.88 pp`** `[+1.28, +2.47]` | `64/64` | `3.78e-7` (`q`) | `12.43 ms` |
| `router_v6_wmo_routerbench_9.json` | `75%` | **`100.00%`** | **`57.87%`** | `+0.75 pp` `[-0.98, +2.82]` | `64/64` | `7.77e-8` (`q`) | `22.60 ms` |
| **`domain_6class_v8.json`** | — | **`90.49%` `v8_test`** | **`51.67%` blind `300`** | `+28.34 pp` vs `v7` blind `300`, `0` leakage | **`64/64`** | `1.11e-7` (`prob`) | — |
| **`irt_coldstart_v7.json`** | — | `0.683–0.741` hard AUC | `+6.66–9.87%` Brier | Unseen-model zero-shot calibration | **`64/64`** | `3.12e-7` (`diff`) | — |

## Honest Limitations

1. **Small-N coding pools (`CodeRouterBench ood176`, `n = 176`):** Under matched spend on 5-fold nested CV (`112` inner train rows), multi-arm routing overfits (`35.23%` vs `gpt-5.4` `64.20%`). Fall back to `m_ref` when labeled pool size is `< 500`.
2. **Ceiling-saturated pool under zero-shot IRT:** On `wmo_routerbench_9` (`n = 176`, mean accuracy `~92%+`), zero-shot IRT Brier is `0.0991` vs `0.0963` constant prior (`-2.90%`). Those models are routed via their matched CARROT-Ridge heads, while IRT delivers `+6.66%` to `+9.87%` Brier gains on realistic unseen pools (`flagship_13`, `local_8b`, `r2_openweight_budget`).
3. **FP32 ONNX required:** Uncalibrated PTQ INT8 degrades Granite-107M embeddings (`cosine = 0.62146`). Use the shipped FP32 ONNX.
4. **Licensing:** Apache-2.0 (`LICENSE`).
