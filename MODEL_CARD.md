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

# Model Card — `SynapseGate v7`

- **Model Hub:** [`tokens/synapsegate-router`](https://huggingface.co/tokens/synapsegate-router) (public, Apache-2.0)
- **Companion Security Guard:** [`tokens/synapseguard-v4`](https://huggingface.co/tokens/synapseguard-v4) ([`ykbytes/synapseguard`](https://github.com/ykbytes/synapseguard))
- **Source Code, Rust Proxy & Dashboard:** [`ykbytes/synapsegate`](https://github.com/ykbytes/synapsegate)
- **Base Encoder:** [`ibm-granite/granite-embedding-107m-multilingual`](https://huggingface.co/ibm-granite/granite-embedding-107m-multilingual) (Apache-2.0, `107M` params, frozen FP32 ONNX)
- **Production Runtime:** Zero-unsafe Rust gateway & CLI (`ort = "=2.0.0-rc.15"`, `tokenizers = "0.23"`, `GraphOptimizationLevel::Level3`)

## What Changed in v7 (Universal IRT Cold-Start + Rebalanced Domain6 + Self-Healing Failover)

Building on v6's leak-free `CARROT-Ridge + Residual MLP` foundation:
1. **Universal IRT Cold-Start Capability Router (`irt_coldstart_v7.json`, `91 KB`):** Trained jointly across all `36,606` de-leaked prompts from all 4 pools on frozen Granite-107M FP32 embeddings with zero extra ONNX pass. Predicts query difficulty `b(q)`, discrimination `a(q)`, Duan-smeared output token length (`smear = 1.311`), and `needs_reasoning` (`val AUC = 0.6428`), giving **any brand-new unseen model** prompt-adaptive quality estimation (`P(correct|q,m) = sigmoid(a(q)*(logit(prior_q) - b(q)))`, anchored to the active CARROT pool's logit scale).
2. **Class-Balanced `Domain6 v7` (`domain_6class_v7.json`, `141 KB`):** Trained with `class_weight="balanced"` + validation temperature scaling (`T = 0.90`, `C = 8.0`) on `4,804` zero-leakage training rows (`93.21%` test acc / `92.70%` macro-F1, `64/64` Rust parity, `max|Δp| = 3.26e-7`).
3. **Live-Tariff Enforcement & Modes:** Computes real-time USD cost from predicted output tokens × live `ModelProfile` prices (`use_live_tariffs: true`), adds `0.1 ms` mode-aware Stage-0 fast path for trivial chat, `frugal`/`auto`/`quality` virtual models, credential-gated auto-eligibility, and automatic `402`/`429`/`401`/`403`/`5xx` failover.

## Shipped Artifacts (Hugging Face)

| File | Size | Format | Role |
| :--- | ---: | :--- | :--- |
| `granite_107m_multi_fp32.onnx` | `428.10 MB` | ONNX FP32 | **Production default** frozen multilingual encoder (`SHA-256: 387e6f91...`) |
| `tokenizer.json` | `17.08 MB` | HF JSON | Offline/air-gapped tokenizer (`SHA-256: cda40601...`) |
| `router_v6_flagship_13.json` | `2.5 MB` | JSON | Tariff-decoupled Ridge+MLP head for `flagship_13` (`13` models) |
| `router_v6_local_8b.json` | `2.6 MB` | JSON | Tariff-decoupled Ridge+MLP head for `local_8b` (`20` open-weight models) |
| `router_v6_r2_openweight_budget.json` | `2.7 MB` | JSON | Tariff-decoupled Ridge+MLP head for `r2_openweight_budget` (`12` model×budget arms) |
| `router_v6_wmo_routerbench_9.json` | `2.3 MB` | JSON | Tariff-decoupled Ridge+MLP head for `wmo_routerbench_9` (`9` frontier models) |
| **`domain_6class_v7.json`** | `141 KB` | JSON | **Balanced + temp-calibrated (`T=0.90`) 6-domain classifier** (`93.21%` acc / `92.70%` macro-F1) |
| **`irt_coldstart_v7.json`** | `91 KB` | JSON | **Universal IRT cold-start head** (`36,606` prompts, `+6.66%` to `+9.87%` Brier gain) |
| `domain_6class_v6.json` | `149 KB` | JSON | Legacy v6 6-domain classifier (`93.29%` acc / `92.78%` macro-F1) |

## Verified Results & Live Rust `ort` Parity (`reports_v6/` & `reports_v7/`)

| Artifact | Budget Cap | Retained / Metric | Cost Saved / Gain | Δ vs Best Fixed Mix `[95% CI]` | Rust Parity | Max Parity Error | Rust p50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `router_v6_flagship_13.json` | `50%` | **`102.14%`** | **`60.89%`** | **`+4.78 pp`** `[+3.19, +6.36]` | `64/64` | `1.73e-7` (`q`) | `7.06 ms` |
| `router_v6_local_8b.json` | `75%` | **`101.35%`** | **`35.11%`** | **`+7.08 pp`** `[+5.43, +8.73]` | `64/64` | `2.68e-7` (`q`) | `16.06 ms` |
| `router_v6_r2_openweight_budget.json` | `75%` | **`99.84%`** | **`25.53%`** | **`+1.88 pp`** `[+1.28, +2.47]` | `64/64` | `3.78e-7` (`q`) | `12.43 ms` |
| `router_v6_wmo_routerbench_9.json` | `75%` | **`100.00%`** | **`57.87%`** | `+0.75 pp` `[-0.98, +2.82]` | `64/64` | `7.77e-8` (`q`) | `22.60 ms` |
| **`domain_6class_v7.json`** | — | `93.21%` acc | `92.70%` macro-F1 | Balanced + `T=0.90`, `0` leakage | **`64/64`** | `3.26e-7` (`prob`) | — |
| **`irt_coldstart_v7.json`** | — | `0.683–0.741` hard AUC | `+6.66–9.87%` Brier | Unseen-model zero-shot calibration | **`64/64`** | `3.12e-7` (`diff`) | — |

## Honest Limitations

1. **Small-N coding pools (`CodeRouterBench ood176`, `n = 176`):** Under matched spend on 5-fold nested CV (`112` inner train rows), multi-arm routing overfits (`35.23%` vs `gpt-5.4` `64.20%`). Fall back to `m_ref` when labeled pool size is `< 500`.
2. **Ceiling-saturated pool under zero-shot IRT:** On `wmo_routerbench_9` (`n = 176`, mean accuracy `~92%+`), zero-shot IRT Brier is `0.0991` vs `0.0963` constant prior (`-2.90%`). Those models are routed via their matched CARROT-Ridge heads, while IRT delivers `+6.66%` to `+9.87%` Brier gains on realistic unseen pools (`flagship_13`, `local_8b`, `r2_openweight_budget`).
3. **FP32 ONNX required:** Uncalibrated PTQ INT8 degrades Granite-107M embeddings (`cosine = 0.62146`). Use the shipped FP32 ONNX.
4. **Licensing:** Apache-2.0 (`LICENSE`).
