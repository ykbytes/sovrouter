---
license: apache-2.0
language:
  - en
pipeline_tag: text-classification
library_name: onnx
tags:
  - llm-routing
  - onnx
  - rust
  - aiops
  - itops
  - eu-sovereign
  - ettin
  - cost-optimization
  - conformal-prediction
  - calibration
base_model: jhu-clsp/ettin-encoder-68m
datasets:
  - Wikit/RoutingCompendium-perf
  - routellm/gpt4_dataset
metrics:
  - roc_auc
  - brier_score
  - accuracy
---

# Model Card — `SovRouter` (`v4.0`)

- **Model Hub:** [`tokens/sovrouter`](https://huggingface.co/tokens/sovrouter) (public, Apache-2.0 code & model weights)
- **Source Code, Rust Proxy, Paper & UI:** [`ykbytes/sovrouter`](https://github.com/ykbytes/sovrouter)
- **Base Encoder:** [`jhu-clsp/ettin-encoder-68m`](https://huggingface.co/jhu-clsp/ettin-encoder-68m) (MIT, `68.2M` params)
- **Release Status (`K1..K9`):**
  - Pure-Rust Stage-0 Proxy + `B2_v3` / `B6_v3` + Hot-Updatable `ModelProfileRegistry`: **`PROMOTED_STAGE0_V4_0`**
  - `ettin-68m` v4 Fused FP32 ONNX (`273.15 MB`): **`PROMOTED_GPU_FP32_V4_0`**
  - Post-Training Dynamic INT8 ONNX (`69.07 MB`): **`NOT_PROMOTED_NEEDS_QAT`** (omitted from default promoted directory)

## Intended Use (Plain English)

SovRouter predicts how hard an incoming prompt is and which model (plus thinking mode) delivers the best quality per unit cost — while deterministic Rust rules enforce outage safety (`SEV-1` floors), block leaked secrets (`403`), and shrink repetitive logs before routing. It is built for **self-hosted, EU-sovereign IT operations, coding, SRE, and general LLM gateways**.

It is **not** a general-purpose text generator and must **not** replace deterministic security controls or human review for high-risk decisions.

## Shipped Artifacts

| Path | Size | Format | Role |
| :--- | ---: | :--- | :--- |
| `onnx/ettin-68m-v4-fused/model_fp32.onnx` | `273.15 MB` | ONNX FP32 | Fused `192+64`-tok encoder + `39` full-prompt scalars (`AUC = 0.8810`, `r = 1.00000`) |
| `onnx/ettin-68m-v4-fused/scaler_stats.json` | — | JSON | StandardScaler statistics for the 39 scalar features + calibration metadata |
| `onnx/ettin-68m-v4-fused/tokenizer/` | — | HF JSON | Tokenizer files for offline/air-gapped loading |
| `models/b2_v3_tfidf_logreg.json` | `1.17 MB` | JSON | Pure-Rust `20K`-vocab TF-IDF + LogisticRegression |
| `models/b6_v3_lgbm_stack.json` | `1.20 MB` | JSON | Pure-Rust `395`-tree LightGBM + PAVA isotonic calibrator (`58.7 µs` p50) |
| `models/model_profiles_sprout_v4.json` | `12 KB` | JSON | `14`-model empirical benchmark profile registry (Sprout train split) |
| `models/model_profiles_eu_openrouter_v4.json` | `37 KB` | JSON | Sample `44`-model metadata sync output (OpenRouter public catalog) |

## Evaluation Summary (`seed = 1337`, Template-Disjoint Splits)

- **Clean training corpus:** `247,022` unique real LLM-outcome rows (`train = 175,832`, `test = 28,300` excluding noisy `LMArena55K`; zero heuristic labels; `0` cross-split template collisions).
- **`ettin-68m` v4 Fused:** `ROC-AUC = 0.8810 [0.8768, 0.8850]`, `Acc = 0.8180`, `Brier = 0.1314`, **`ECE_platt = 0.0158`**, `Wikit 6-bench = 0.8385` (`ECE = 0.0132`).
- **Conformal Risk Control (`n_hard_crc = 10,906`):** `α=0.01 → 0.0066` (PASS), `α=0.03 → 0.0281` (PASS), `α=0.05 → 0.0469` (PASS).
- **Unseen OOD:**
  - `RouteWorks/RouterArena` (`CC-BY-4.0`, `n = 8,396`): **`0.6439 [0.6308, 0.6576]`** (`Language 0.7618`, `CS/IT 0.7557`, `Science 0.7146`).
  - `AutoBench Wave 3` (`CC-BY-4.0`, `n = 252`): **`0.5748 [0.5042, 0.6417]`** (`gap = 0.6413`, `STEM = 0.6229`; raw `len = 0.6504`).
- **Model-Profile Real-Cost Replay vs. Undominated Single-Model Frontier:**
  - `RouterBench`: `CARROT Ridge` `0.6932 @ 0.885` (`+0.90 pp`, `-14.5%` vs `Yi-34B-Chat`).
  - `Sprout`: `Ensemble` `0.8053 @ $0.245/M` (`+0.13 pp`, `-6.9%` vs `gpt-4o-mini`); `CARROT` `0.8258 @ $0.350/M`.
  - `FusionBench` (`40` models, `20` `_think`): `CARROT` `0.7149 @ $0.240/M` (`+3.12 pp` vs hull, `-73.4%` vs `$0.90/M`); `Ensemble` `0.7202 @ $0.420/M` (thinking OFF `34.4%`).
- **Updatability:** `400`-probe cold-start onboarding `r = 0.9971` (`RouterBench`), `r = 0.9870` (`Sprout`); simulated `-0.60` outage drained share `58.5% → 1.5%`.
- **ONNX FP32 Parity (`32..512` tok):** `r = 1.00000`, `max|Δ| ≤ 1.01e-4`, `top-1 = 100%`.

## Limitations, Bias & Licensing Disclosures

1. **Prompt-length baseline on long open-ended prompts:** On `AutoBench Wave 3` (`n = 252`), raw `len(prompt)` achieves `0.6504` vs `ettin-68m` v4 `0.5748` because the encoder sees a `256`-token head+tail window.
2. **INT8 PTQ degraded correlation:** Post-training dynamic INT8 (`69.07 MB`) dropped to `r = 0.9074–0.9301` (`top-1 = 96–100%`), below the `r ≥ 0.99` gate. QAT training is required before deploying INT8.
3. **Training dataset SPDX note:** `routellm/gpt4_dataset` is `Apache-2.0`. **`Wikit/RoutingCompendium-perf` does not declare an SPDX license tag on its Hugging Face card** — downstream commercial users should review constituent dataset terms before redistribution.
4. **Conformal exchangeability:** Changing chat templates, quantization, or downstream LLM checkpoints invalidates cached CRC quantiles; re-calibrate on disjoint traffic.
5. **EU license flags:** Benchmark fixture `model_profiles_sprout_v4.json` and `sync_openrouter_catalog.py` heuristic flags are conveniences only, not legal determinations. Verify model licenses individually.
6. **Language skew:** Training prompts are predominantly English; verify calibration on non-English EU workloads (FR/DE/ES/IT/PL/etc.) before production routing.
