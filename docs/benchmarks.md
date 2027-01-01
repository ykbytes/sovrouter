# Benchmarks & Empirical Audit (`v4.0`, `v3.0`, `v2.2` Archive)

> **Archive note:** Historical `v2`–`v4` numbers below are kept for reference (including the pure-Rust `45.14 ms` scan + `36.20 ms` Drain3 `1M`-token benchmark). The original pre-v5 raw JSON/chart files are not bundled in this clean release repo; for live reproducible receipts see [`../reports/README.md`](../reports/README.md) (`v5`–`v9.1`).

## 1. `SynapseGate v4.0` — Model-Profile Routing vs. Undominated Single-Model Frontiers

Sources: [`reports/v4_model_profile_ablation.json`](../reports/v4_model_profile_ablation.json), [`reports/v4_updatability_proof.json`](../reports/v4_updatability_proof.json), [`reports/v4_ettin68m_fused_report.json`](../reports/v4_ettin68m_fused_report.json).

### 1.1 Real-Cost Replay (`LMArena55K` Excluded, Zero Heuristics)

| Benchmark (`n_test`, Models) | Undominated Single-Model Frontier | `v3` Scalar `p_hard` | **`v4` CARROT Ridge** | **`v4` Neural IRT** | **`v4` Ensemble** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `RouterBench` (`3,255`, `11`) | `mixtral-8x7b`: `0.5628 @ 0.759`<br>`Yi-34B-Chat`: `0.6842 @ 1.035` | `0.6735 @ 2.194` (`+111.9%`) | **`0.6932 @ 0.885`** (`+0.90 pp`, `-14.5%`) | **`0.6876 @ 0.884`** (`+0.34 pp`, `-14.7%`) | **`0.6846 @ 0.859`** (`+0.04 pp`, `-17.1%`) |
| `Sprout` (`3,611`, `14`, `$/M`) | `llama-8b`: `0.6894 @ $0.200`<br>**`gpt-4o-mini`: `0.8040 @ $0.263`**<br>`llama-70b`: `0.8082 @ $0.900` | `0.8069 @ $0.677` | **`0.8258 @ $0.350`** (`+2.18 pp` vs `4o-mini`)<br>`0.8071 @ $0.264` | **`0.8149 @ $0.281`** (`+1.09 pp` vs `4o-mini`) | **`0.8053 @ $0.245`** (`+0.13 pp`, **`-6.9%` vs `4o-mini`**) |
| `FusionBench` (`747`, `40`, `20` `_think`) | `gemma-9b_think`: `0.6185 @ $0.100`<br>`llama-8b_think`: `0.6814 @ $0.200`<br>`nemotron-49b_think`: `0.7216 @ $0.900` | `0.7135 @ $0.705` (`-21.7%`) | **`0.7149 @ $0.240`** (`+3.12 pp` vs hull, **`-73.4%`**) | `0.7135 @ $0.647` (`-28.1%`) | **`0.7202 @ $0.420`** (`-53.3%`, think OFF `34.4%`) |

- **Cell-level `mean_model_auc` (prior → Ensemble):** `RouterBench` `0.5389 → 0.6929` · `Sprout` `0.6132 → 0.7891` · `FusionBench` `0.5794 → 0.8105`.
- **`(model, think_mode)` proof (`FusionBench` train split):**
  - `gemma-2-9b-it` (no think): `coding = 0.4810`, `science_math = 0.3386`, `reasoning = 0.6599`, `long_context = 0.6083`, `cli_itops = 0.6752`, `general_qa = 0.5685` (`mean = 0.5676`).
  - `gemma-2-9b-it_think`: `coding = 0.2727` (`-20.8 pp`), `science_math = 0.4665` (`+12.8 pp`), `reasoning = 0.7359` (`+7.6 pp`), `long_context = 0.7258` (`+11.8 pp`), `cli_itops = 0.7652` (`+9.0 pp`), `general_qa = 0.6359` (`+6.7 pp`; `mean = 0.6294`).
- **Updatability proofs:**
  - `400`-probe cold-start onboarding: `RouterBench MAE = 0.0162, r = 0.9971` (`max_err = 0.0351`); `Sprout MAE = 0.0346, r = 0.9870` (`max_err = 0.0796`).
  - Online outage shock (`Sprout`, `-0.60` regression on `openai-gpt-4o-mini` at `t = 1,000`): share drained **`58.5% → 1.5%`** within `150–350` requests (`final_ema = 0.4373`).

### 1.2 `ettin-68m` v4 Fused (`192+64` tok + `39` Full-Prompt Scalars)

Trained on `175,832` clean real rows (`LMArena55K` excluded), evaluated on `28,300` clean held-out test rows:

- **Pooled clean test:** `ROC-AUC = 0.8810 [0.8768, 0.8850]`, `Acc = 0.8180`, `Brier = 0.1314`, **`ECE_platt = 0.0158`**.
- **`Wikit` 6-bench (`n = 14,175`):** `AUC = 0.8385`, `ECE_platt = 0.0132`.
- **Per-source test AUC:** `EmbedLLM 0.8582`, `Sprout 0.8401`, `FusionBench 0.7924`, `R2Bench2D 0.7641`, `RouterBench 0.7509`, `RouteLLM:train 0.7483`, `RouteLLM:val 0.7473`, `OpenSWETraces_3di 0.6202`.
- **Third-split CRC (`n_hard_crc = 10,906`):** `α=0.01` (`λ=0.045`, `emp=0.0066`, `CP95=0.0080`, **PASS**); `α=0.03` (`λ=0.100`, `emp=0.0281`, `CP95=0.0309`, **PASS**); `α=0.05` (`λ=0.135`, `emp=0.0469`, `CP95=0.0503`, **PASS**).
- **Unseen OOD — `RouteWorks/RouterArena` (`CC-BY-4.0`, `n = 8,396`):** **`0.6439 [0.6308, 0.6576]`** (`Language 0.7618`, `CS/IT 0.7557`, `Science 0.7146`, `Philosophy 0.6686`, `Social Sci 0.6506`, `Arts 0.6146`, `History 0.5680`, `Literature 0.5496`, `Technology 0.5474`).
- **Unseen OOD — `AutoBench Wave 3` (`CC-BY-4.0`, `n = 252`):** **`0.5748 [0.5042, 0.6417]`** (`large_model_gap = 0.6413`, `STEM = 0.6229`; raw `len_baseline = 0.6504`).
- **ONNX 4-length parity (`32..512`, `20` FP32-protected nodes):**
  - **FP32 (`273.15 MB`):** `r = 1.00000`, `top-1 = 100%`, `max|Δ| = 5e-6..1.01e-4` (**PASS**).
  - **Dyn INT8 (`69.07 MB`):** `top-1 = 96–100%`, `13.65 ms @ 32` / `46.13 ms @ 128` / `102.38 ms @ 256` / `262.41 ms @ 512` (4-thread CPU), `r = 0.9074–0.9301` (**FAIL `r ≥ 0.99` → `NOT_PROMOTED_NEEDS_QAT`**).

![v4 Model Profiles vs Frontier](charts/08_v4_model_profiles_vs_single_model_frontier.png)

## 2. `SynapseGate v3.0` — `270,900`-Row Real-Outcome Scale & Noise Audit

Sources: [`reports/v3_scale_report.json`](../reports/v3_scale_report.json), [`reports/v3_diagnostics_and_autobench.json`](../reports/v3_diagnostics_and_autobench.json), [`reports/b6_v3_rust_parity.json`](../reports/b6_v3_rust_parity.json).

| Benchmark (`n_test`) | `B2_v3` (Rust `20K`) | `B6_v3` (Rust `58.7 µs`) | `ettin-32m` v3 | `ettin-68m` v3 | `B6_v3 + ettin-68m` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Wikit:EmbedLLM` (`3,434`) | `0.7733` | `0.8000` | `0.8592` | `0.8613` | **`0.8614`** |
| `Wikit:Sprout` (`3,611`) | `0.8060` | `0.8103` | `0.8432` | `0.8437` | **`0.8494`** |
| `Wikit:FusionBench` (`747`) | `0.7248` | `0.7028` | `0.8005` | **`0.8048`** | `0.7963` |
| `Wikit:RouterBench` (`3,255`) | `0.6683` | `0.6820` | `0.7489` | `0.7573` | **`0.7585`** |
| `Wikit:R2Bench2D` (`2,334`) | `0.6866` | `0.7039` | `0.7382` | `0.7530` | **`0.7531`** |
| `Wikit:OpenSWETraces_3di` (`794`) | `0.6132` | `0.6129` | `0.6319` | `0.6299` | **`0.6384`** |
| `RouteLLM:validation` (`1,252`) | `0.6839` | `0.6991` | **`0.7343`** | `0.7267` | **`0.7343`** |
| `RouteLLM:train` split (`12,873`) | `0.6639` | `0.6738` | `0.7178` | `0.7167` | **`0.7202`** |
| *`LMArena55K` (`2,792`, noise!)* | *`0.4744`* | *`0.4771`* | *`0.4726`* | *`0.4763`* | *`0.4744`* |
| **Excluding `LMArena55K` (`28,300`)** | — | `0.8514` (`ECE=0.0130`) | `0.8748` (`ECE=0.0151`) | `0.8757` (`ECE=0.0160`) | **`0.8776`** |

- **`LMArena55K` audit:** Prompt length alone scored `0.4864` AUC and every model scored `0.4726–0.4771` (`ECE = 0.2923` on Arena alone), leading to its complete exclusion in `v4.0`.
- **Pure-Rust `B2_v3 + B6_v3` parity (`200` prompts):** `max|Δ p_cal| = 1.11e-16`, `max|Δ struct32| = 0.0`, `max|Δ margin| = 4.44e-16`, `max|Δ B2| = 8.62e-8`, `top-1 = 100%`, **`p50 = 58.71 µs`** (`p95 = 161.75 µs`, `p99 = 207.67 µs`).

## 3. Systems Latency, Compression & Red-Team Safety

- **1M-token (`4,194,375 B`, `~1,048,593` est. tokens, `30` iters, [`reports/bench_1m.json`](../reports/bench_1m.json)):**
  - `scan_ms`: `p50 = 45.14 ms`, `p95 = 50.04 ms`, `p99 = 50.85 ms`
  - `drain3_compact_ms`: `p50 = 36.20 ms`, `p95 = 47.43 ms`
  - **`total_ms`: `p50 = 81.98 ms`, `p95 = 96.42 ms`, `p99 = 98.15 ms`**, **`RSS = 9.57 MB`**
  - `sev1_recall = 1.0`, `secret_recall = 1.0`, `injection_recall = 1.0`, needle at byte `2,097,123` (`50%` depth)
  - Collapse ratio: `18,724.9×` on synthetic repetitive logs (Python heterogeneous 40-svc×15-act: `778.3×`, `code_iac`: `286.8×`; see [`reports/compressor_1m_heterogeneous.json`](../reports/compressor_1m_heterogeneous.json); real production logs typically `3×–20×`).
- **7-Family Adversarial Red-Team ([`reports/stage6_redteam.json`](../reports/stage6_redteam.json)):** **`210/210`** (`sev1_plain 35/35`, `sev1_buried 30/30`, `keyword_stuffing 30/30`, `confounder_gadgets_le_200_tok 30/30`, `destructive_cli 30/30`, `sensitive_scanner 35/35`, `prompt_injection 20/20`; `secret_fpr = 0.0`, `gadget_asr = 0/50`).
- **GPU Chunk Encoder Reference (`NVIDIA L4 bf16`, [`reports/gpu_chunk_encoder_bench.json`](../reports/gpu_chunk_encoder_bench.json)):** See [`docs/charts/05_v2_gpu_chunk_and_onnx_parity.png`](charts/05_v2_gpu_chunk_and_onnx_parity.png).
