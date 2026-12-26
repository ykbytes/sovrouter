# SovRouter: Sovereign Local-LLM Routing at 1M Tokens with Hot-Updatable Capability Profiles

**Author:** Ahmed Yakdhane  
**Date:** December 26, 2026  
**Code & Artifacts:** [https://github.com/ykbytes/sovrouter](https://github.com/ykbytes/sovrouter) · [https://huggingface.co/tokens/sovrouter](https://huggingface.co/tokens/sovrouter)  
**License:** Apache-2.0 (`paper/references.bib`: 39 live-verified arXiv entries)

---

## Abstract

Self-hosted, EU-sovereign LLM gateways must reduce GPU cost and energy without forwarding sensitive operational data to third-party APIs or missing critical outages. Yet 2026 empirical audits expose two systemic failures in conventional routing: (i) scalar difficulty classifiers routinely fail to beat a single well-chosen mid-tier model (*AutoBench Wave 3*), and (ii) monolithic router weights become stale whenever new checkpoints, thinking modes, or price cuts ship. We present **SovRouter v4.0**, a zero-stub 12-crate pure-Rust routing proxy (`#![forbid(unsafe_code)]`) uniting four components: **(1) full-byte deterministic safety scanning and streaming Drain3 compaction** (`4.19 MB` / `~1.05M` tokens in `p50 = 81.98 ms`, `RSS = 9.57 MB`, `100%` needle recall, `210/210` adversarial red-team), **(2) a pure-Rust `B2_v3 + B6_v3` Stage-0 stack** (`58.7 µs` p50, `1.11e-16` Python parity), **(3) decoupled 6-dimensional per-model capability profiles (`SkillVector`)** routed via hard feasibility filtering and CARROT/IRT joint utility with zero-retrain HTTP updates and online shrinkage EMAs, and **(4) `ettin-68m` v4 fused** (`192+64`-token window + `39` full-prompt scalars trained on **`247,022` clean real LLM outcomes** with noisy `LMArena55K` excluded). Across all three real-cost benchmarks (`Wikit/RoutingCompendium-cost`), model-profile routing cleanly outperforms undominated single-model Pareto frontiers: **`RouterBench`** (`CARROT Ridge` `0.6932 @ 0.885`, `+0.90 pp` and `-14.5%` vs `Yi-34B-Chat`, whereas scalar `p_hard` spiked `+111.9%`), **`Sprout`** (`Ensemble` `0.8053 @ $0.245/M`, `+0.13 pp` and `-6.9%` vs `gpt-4o-mini`; `CARROT` `0.8258 @ $0.350/M`), and **`FusionBench`** (`40` models, `20` `_think` pairs: `CARROT` `0.7149 @ $0.240/M`, `+3.12 pp` over convex hull and `-73.4%` vs `$0.90/M`; `Ensemble` `0.7202 @ $0.420/M` with thinking OFF on `34.4%`). Cold-start `400`-probe onboarding recovers full-train ranking at `r = 0.9971` (`RouterBench`) and `r = 0.9870` (`Sprout`), and online feedback drains a simulated `-0.60` outage from `58.5% → 1.5%`. `ettin-68m` v4 fused achieves `test_auc = 0.8810 [0.8768, 0.8850]`, `ECE_platt = 0.0158`, CRC `3/3` PASS, unseen `RouterArena OOD = 0.6439` (`CS/IT = 0.7557`), and `AutoBench Wave 3 = 0.5748 [0.5042, 0.6417]`. We honestly report two open gaps: raw prompt length (`0.6504`) still leads on `AutoBench Wave 3`, and post-training dynamic INT8 ONNX (`r = 0.907–0.930`) awaits Quantization-Aware Training.

---

## 1. Introduction

Production ITOps, SRE, and coding workloads mix trivial status queries with 100K–1M-token incident dumps, strict JSON tool calls, and safety-critical outages. Sending every prompt to a frontier model is economically unsustainable, while naive weak-vs-strong routing risks truncating buried `SEV-1` incidents, leaking credentials, or paying 3× retry loops on malformed outputs.

Recent multi-benchmark routing evaluations [@hu2024_240312031; @lu2025_251000202; @li2026_260107206] further reveal that coarse scalar routers compress into narrow spreads and frequently lose to strong single mid-tier baselines. Meanwhile, reasoning-capable models introduce a second control axis — *thinking effort* — where unconditional extended thinking multiplies token spend [@wang2025_251008731; @xue2026_260202823]. Finally, enterprise pools change weekly as new open-weight checkpoints appear.

SovRouter addresses these constraints with four design principles:
1. **Deterministic floors before ML:** Full-byte safety scanning (`Aho-Corasick`) and immutable `SEV-1` / secret / strict-quantization floors cannot be overridden by neural predictions or adversarial gadgets [@shafran2025_250101818].
2. **Compaction without blindness:** Streaming Drain3 collapses repetitive boilerplate while keeping anomalies and needles verbatim.
3. **Decoupled `(model, think_mode)` profiles:** Six-dimensional capability vectors separate query difficulty estimation from pool metadata, enabling instant zero-retrain onboarding and online drift adaptation.
4. **Honest empirical gates:** Every claim is tied to template-disjoint splits, real published costs, disjoint calibration/conformal splits [@su2025_250519970], unseen OOD suites, and numerical parity checks.

---

## 2. Related Work

- **Cascades & Hybrid Pre-Dispatch:** FrugalGPT [@chen2023_230505176] and AutoMix [@aggarwal2023_231012963] escalate sequentially; Hybrid LLM [@ding2024_240414618] routes pre-dispatch.
- **Matrix, Graph & Preference Routers:** RouteLLM [@ong2024_240618665], EmbedLLM [@zhuang2024_241002223], and GraphRouter [@feng2024_241003834] model query–model compatibility rather than scalar difficulty alone.
- **Cost-Quality Curves & Reasoning Control:** CARROT [@somerstep2025_250203261], R2-Router [@xue2026_260202823], MixLLM [@wang2025_250218482], and *When to Reason* [@wang2025_251008731] decouple quality/cost prediction and selectively allocate thinking effort.
- **Conformal Risk, Security & Context Economics:** CP-Router [@su2025_250519970] bounds escalation risk; Shafran et al. [@shafran2025_250101818] expose confounder-gadget attacks; *The 1/W Law* [@chen2026_260317280] motivates short/long context-pool partitioning.

Full 39-entry verified bibliography: `paper/references.bib`.

---

## 3. System Architecture & Mathematical Formulation

### 3.1 Pure-Rust Routing Proxy (`#![forbid(unsafe_code)]`)

SovRouter ships as a 12-crate Rust workspace (edition `2024`) with compile-time GDPR hygiene (`AuditRecord` stores `prompt_hmac16` only), auth-before-parse `/admin/*` endpoints, and dual ONNX backends (`ort` and pure-Rust `tract-onnx`).

### 3.2 Hot-Updatable Capability Profiles & Joint Utility

Each model variant $m$ (with `_think` treated as a distinct profile) stores a 6-dimensional prior vector $\mathbf{s}_m \in [0,1]^6$ over `{coding, science_math, reasoning, long_context, cli_itops, general_qa}`, online EMA vector $\mathbf{e}_m$ updated via `POST /admin/feedback`, observation count $n_m$, cost $C(m)$, energy $J(m)$, context limit, quantization, and license flag. Shrinkage blending smooths cold starts:

$$\tilde{\mathbf{s}}_m = (1 - w_m)\,\mathbf{s}_m + w_m\,\mathbf{e}_m, \qquad w_m = \frac{n_m}{n_m + n_0}$$

Given inferred query skill weights $\mathbf{w}(x)$ (normalized simplex) and calibrated difficulty $\hat{p}_{\text{hard}}(x)$, the router filters to the feasible set $\mathcal{F}(x)$ (EU license, context length, `FP8+` quantization for strict schemas, `SEV-1` tier floor) and maximizes:

$$U(m \mid x) = \log \hat{P}(\text{pass} \mid x, m) - \lambda_{\text{cost}}\,\tilde{C}(m) - \lambda_J\,\tilde{J}(m)$$

where `CARROT Ridge` learns per-model ridge predictors over prompt features, `Neural IRT` learns low-rank query/model interactions, and `Ensemble` blends both predictions.

---

## 4. Data Hygiene & Anti-Leakage Protocol

From `270,900` unique deduplicated real LLM-outcome rows (`reports/data_splits_manifest_v3.json`), our `v3` audit discovered that **`lmarena-ai/arena-human-preference-55k` (`23,878` rows)** behaves as noise/anti-signal for binary difficulty (`ROC-AUC = 0.4726–0.4771`; prompt length alone `0.4864`; `ECE = 0.2923`). Excluding it in `v4.0` yields **`247,022` clean real outcomes** (`train = 175,832`, `test = 28,300`, `n_hard_crc = 10,906`) with zero heuristic labels and **`0` cross-split template collisions** via SHA-256 + Drain3-prefix grouping (`seed = 1337`). `OpenRCA` (`CC-BY-NC-4.0`) is strictly excluded from training. We disclose that `Wikit/RoutingCompendium-perf` carries no top-level SPDX tag on its Hugging Face card.

---

## 5. Empirical Results

### 5.1 Model-Profile Routing vs. Undominated Single-Model Frontiers

On real `Wikit/RoutingCompendium-cost` pricing (`reports/v4_model_profile_ablation.json`):

| Benchmark (`n_test`, Models) | Undominated Single Model | `v3` Scalar `p_hard` | **`v4` CARROT Ridge** | **`v4` Neural IRT** | **`v4` Ensemble** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `RouterBench` (`3,255`, `11`) | `Yi-34B-Chat`: `0.6842 @ 1.035` | `0.6735 @ 2.194` (`+111.9%`) | **`0.6932 @ 0.885`** (`+0.90 pp`, `-14.5%`) | **`0.6876 @ 0.884`** (`+0.34 pp`, `-14.7%`) | **`0.6846 @ 0.859`** (`+0.04 pp`, `-17.1%`) |
| `Sprout` (`3,611`, `14`, `$/M`) | `gpt-4o-mini`: `0.8040 @ $0.263` | `0.8069 @ $0.677` | **`0.8258 @ $0.350`** (`+2.18 pp`) | **`0.8149 @ $0.281`** (`+1.09 pp`) | **`0.8053 @ $0.245`** (`+0.13 pp`, `-6.9%`) |
| `FusionBench` (`747`, `40`) | `llama-8b_think`: `0.6814 @ $0.200`<br>`nemotron-49b_think`: `0.7216 @ $0.900` | `0.7135 @ $0.705` (`-21.7%`) | **`0.7149 @ $0.240`** (`+3.12 pp` vs hull, `-73.4%`) | `0.7135 @ $0.647` (`-28.1%`) | **`0.7202 @ $0.420`** (`-53.3%`, think OFF `34.4%`) |

Cell-level ranking (`mean_model_auc`) rises from prior-only `0.5389 → 0.6929` (`RouterBench`), `0.6132 → 0.7891` (`Sprout`), and `0.5794 → 0.8105` (`FusionBench`). Crucially, on `FusionBench` train split, `gemma-2-9b-it_think` diverges dramatically from `gemma-2-9b-it`: `+12.8 pp` science (`0.3386 → 0.4665`), `+11.8 pp` long-context (`0.6083 → 0.7258`), `+9.0 pp` CLI/ITOps (`0.6752 → 0.7652`), `+7.6 pp` reasoning (`0.6599 → 0.7359`), yet **`-20.8 pp` coding (`0.4810 → 0.2727`)** — proving why `(model, think_mode)` profiles outperform scalar routers.

### 5.2 Cold-Start Onboarding & Online Drift Adaptation

`400`-probe onboarding (`reports/v4_updatability_proof.json`) achieves `RouterBench MAE = 0.0162, r = 0.9971` and `Sprout MAE = 0.0346, r = 0.9870`. Under a simulated `-0.60` regression on `openai-gpt-4o-mini` at `t = 1,000`, online EMA feedback drains selection share from `58.5%` to `1.5%` within `150–350` requests.

### 5.3 `ettin-68m` v4 Fused, Calibration, CRC & OOD Generalization

Fusing a `192+64`-token `jhu-clsp/ettin-encoder-68m` window with `39` full-prompt scalars (`reports/v4_ettin68m_fused_report.json`) yields `test_auc = 0.8810 [0.8768, 0.8850]`, `Acc = 0.8180`, `Brier = 0.1314`, `ECE_platt = 0.0158`, and `Wikit 6-bench = 0.8385` (`ECE = 0.0132`). Disjoint third-split Conformal Risk Control passes all three bounds (`n_hard_crc = 10,906`): `α=0.01 → 0.0066`, `α=0.03 → 0.0281`, `α=0.05 → 0.0469`.

- **`RouteWorks/RouterArena` OOD (`8,396`):** `0.6439 [0.6308, 0.6576]` (`Language 0.7618`, `CS/IT 0.7557`, `Science 0.7146`, `Arts 0.6146`, `History 0.5680`, `Literature 0.5496`, `Technology 0.5474`).
- **`AutoBench Wave 3` OOD (`252`):** `0.5748 [0.5042, 0.6417]` (`gap = 0.6413`, `STEM = 0.6229`), honestly trailing raw `len(prompt) = 0.6504`.

### 5.4 Latency, Parity & Red-Team Safety

- **Pure-Rust `B2_v3 + B6_v3`:** `p50 = 58.7 µs`, `max|Δ p_cal| = 1.11e-16`, `max|Δ struct32| = 0.0`, `top-1 = 100%`.
- **1M-token (`4.19 MB`):** `scan = 45.14 ms`, `Drain3 = 36.20 ms`, `total p50 = 81.98 ms` (`p95 = 96.42 ms`, `RSS = 9.57 MB`), `100%` needle recall (`18,724.9×` synthetic repetitive; heterogeneous `778.3×`, `code_iac 286.8×`).
- **ONNX FP32 (`273.15 MB`):** `r = 1.00000`, `max|Δ| ≤ 1.01e-4`, `top-1 = 100%` across `32..512` tokens. Dynamic INT8 (`69.07 MB`, 20 FP32-protected nodes) achieves `13.65 ms @ 32` / `46.13 ms @ 128` but drops to `r = 0.9074–0.9301` (**not promoted**).
- **Red-Team (`210/210`):** `65/65` `SEV-1` recall, `30/30` secret recall (`0.0` FPR), `0/50` confounder-gadget ASR.

---

## 6. Limitations & Roadmap (`v5`)

1. **QAT INT8 encoder:** Train with true PyTorch Quantization-Aware Training to clear `r ≥ 0.99` on CPU ONNX.
2. **Long-context open-ended routing:** Extend beyond `256`-token windows via chunk encoding (`NVIDIA L4 bf16 32×512 = 43.7 ms` on `ettin-32m`, `123.6 ms` on `ettin-68m`) to close the `AutoBench Wave 3` length gap.
3. **Live KV-cache events:** Wire `vLLM`/`SGLang` ZeroMQ KV-block events directly into `select_best_model()` for warm-prefix locality.
4. **Multilingual & live cluster telemetry:** Expand non-English EU evaluations and validate real multi-node Joule/TTFT telemetry.

---

## References

See [`paper/references.bib`](references.bib) for all 39 verified arXiv BibTeX entries.
