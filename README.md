<div align="center">

# SovRouter

**A fast, self-hosted, EU-sovereign LLM router that cuts inference cost without sacrificing outage safety — even on 1-million-token log dumps.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Rust: #![forbid(unsafe_code)]](https://img.shields.io/badge/Rust-no__unsafe_12_crates-10B981.svg)](Cargo.toml)
[![Hugging Face: tokens/sovrouter](https://img.shields.io/badge/HF-tokens%2Fsovrouter-F59E0B.svg)](https://huggingface.co/tokens/sovrouter)
[![Paper: v4.0](https://img.shields.io/badge/Paper-sovrouter__paper.md-8B5CF6.svg)](paper/sovrouter_paper.md)

[Quickstart](#quickstart-5-minutes) · [How It Works (Plain English)](#what-sovrouter-does-in-30-seconds) · [Interactive UI](ui/index.html) · [AI/ML Deep Dive](#technical-deep-dive-for-aiml-specialists) · [Paper](paper/sovrouter_paper.md) · [Model Card](MODEL_CARD.md)

</div>

---

## What SovRouter Does (in 30 Seconds)

If your company runs AI assistants for IT operations, coding, or log analysis, sending **every** prompt to your biggest GPU model wastes money and power — yet naively sending prompts to a tiny model risks missing a critical outage, leaking an API key, or choking on repetitive logs.

**SovRouter** sits in front of your OpenAI-compatible LLM servers (`vLLM`, `SGLang`, or optional EU APIs) as a single pure-Rust proxy binary and solves four problems automatically:

1. **Protects you first (`45 ms` on `4.19 MB`):** Scans 100% of every prompt for leaked secrets (`403` blocked), critical `SEV-1` outages (pinned to strong models), destructive CLI commands, and prompt injections.
2. **Shrinks huge repetitive logs (`36 ms` on `4.19 MB`):** Uses streaming Drain3 templates to collapse duplicate log lines while keeping errors and needles verbatim (`100%` recall).
3. **Picks the right model *and* thinking mode:** Routes easy tasks to small, fast models (with slow "thinking" turned off) and hard coding, science, or long-context tasks to stronger models — **beating every single fixed model** on real published benchmarks.
4. **Never goes stale when new models launch:** Add new checkpoints, update pricing from public catalogs (zero user prompts ever sent out), or absorb a live model outage via HTTP APIs with **zero restarts and zero retraining**.

> **Who is this README for?**
> Start below for the plain-English overview, architecture diagram, and copy-paste deployment guide (for any IT/DevOps engineer). Scroll to [Technical Deep Dive](#technical-deep-dive-for-aiml-specialists) for IRT/CARROT equations, ablation tables, calibration/conformal guarantees, ONNX parity audits, and honest limitations.

---

## Architecture at a Glance

```mermaid
flowchart LR
    Cat["Public Catalog Metadata<br/>(OpenRouter /api/v1/models)<br/>0 prompts leave your network"] --> Reg["Hot-Reloadable Model Registry<br/>GET /v1/models/profiles<br/>POST /admin/models/profile<br/>POST /admin/feedback"]
    User["IT / Dev / SRE App<br/>(32 tok to 1M tok / 4 MB)"] --> S0A["1. Full-Byte Safety Scan<br/>Pure Rust Aho-Corasick<br/>45 ms / 4.19 MB · 210/210 red-team"]
    S0A --> C["2. Drain3 Log Compaction<br/>36 ms / 4.19 MB · 100% needle recall"]
    C --> S0B["3. Fast CPU Scorer (B2 + B6)<br/>58.7 µs · 2.37 MB JSON"]
    S0B --> S1["4. Optional Neural Encoder<br/>ettin-68m v4 fused (FP32 ONNX)<br/>AUC = 0.8810 · ECE = 0.0158"]
    Reg --> Dec["5. Hard Filters + Utility Picker<br/>EU license · Context · FP8+ quant<br/>SEV-1 floor · Online EMA drift"]
    S0B --> Dec
    S1 --> Dec
    Dec --> LLM["Your LLM Pool<br/>(vLLM / SGLang / local tiers)"]
```

### Hardware You Need

| Mode | Footprint | Latency | Best For |
| :--- | :--- | :--- | :--- |
| **Pure-Rust CPU-Only** (`B2_v3` + `B6_v3` + Registry) | `2.37 MB` model JSONs, `~10 MB` RSS | `58.7 µs` short prompt · `82 ms` for `4.19 MB` (`~1M` tok) | Default production proxy, air-gapped & edge nodes |
| **CPU + Small GPU** (`+ ettin-68m` v4 fused FP32) | `273.15 MB` ONNX on [Hugging Face](https://huggingface.co/tokens/sovrouter) | `43.7–123.6 ms` L4 `bf16` chunk encoding (`32×512`) | Maximum accuracy (`0.8810` AUC, `RouterArena CS/IT 0.7557`) |

---

## Quickstart (5 Minutes)

### 1. Build & verify with Docker (no local Rust install needed)

```bash
git clone https://github.com/ykbytes/sovrouter.git
cd sovrouter

# Run full workspace tests + Python↔Rust parity check
docker run --rm -v "$PWD":/ws -w /ws rust:1.98-bookworm \
  cargo test --workspace --profile dev-fast

docker run --rm -v "$PWD":/ws -w /ws rust:1.98-bookworm \
  cargo run --profile dev-fast --bin sovrouter-cli -- parity-b6 \
    --b2 models/b2_v3_tfidf_logreg.json \
    --b6 models/b6_v3_lgbm_stack.json \
    --fixture models/b6_v3_parity_fixture.json
```

### 2. Start the OpenAI-compatible routing proxy

```bash
export SOVROUTER_ADMIN_TOKEN="replace-with-a-strong-secret"

./target/dev-fast/sovrouter-cli serve \
  --listen 127.0.0.1:8088 \
  --upstream http://127.0.0.1:8000 \
  --b2 models/b2_v3_tfidf_logreg.json \
  --b6 models/b6_v3_lgbm_stack.json \
  --registry models/model_profiles_openweight_2026.json
```

> **Live December 2026 Open-Weight Catalog:** `models/model_profiles_openweight_2026.json` ships with **80 canonical open-weight models across 19 families** — Mistral (`mistral-5-flash`, `mistral-5-nano`, `mistral-large-4-0`, `mistral-small-2603`, `ministral-3/8/14b`), Qwen4 (`qwen4-35b-a3b`, `qwen3.8-27b`), DeepSeek (`deepseek-v4.1-flash-1214`), Gemma 4 (`26b-a4b`, `31b`), NVIDIA Nemotron 3.5 (`lightning`, `super-vl`, `ultra-550b`), OpenAI `gpt-oss-20b/120b`, Z.ai GLM (`5.3-flash`, `5.3`), Kimi K3.2, MiniMax M3.1/M4, IBM Granite 4.2-8B, Microsoft Phi-4, Xiaomi MiMo-V2.6, Tencent HY4.1, Step-5, INTELLECT-4, LiquidAI LFM3, Upstage Solar Pro 4, plus explicit `eu_blocked` flags for Llama 4 & Codestral (`MNPL`). Use `models/model_profiles_eu_openrouter_v4.json` for strict Apache-2.0 / MIT only (50 models). See [`examples/`](examples/README.md) to run offline or against a local vLLM pool.

Check health and inspect loaded models (filterable by `?family=`, `?license_tier=`, `?min_ctx=`, `?thinking=`):

```bash
curl -s http://127.0.0.1:8088/readyz
curl -s "http://127.0.0.1:8088/v1/models/profiles?family=mistralai" | head -c 400
```

### 3. Route a request (OpenAI-compatible)

```bash
curl -s -X POST http://127.0.0.1:8088/v1/route \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Fix asyncpg pool exhaustion in FastAPI and return a JSON patch."}'
```

### 4. Add a new model live (zero restart) or report real outcomes

```bash
# Hot-upsert a brand-new model profile
curl -s -X POST http://127.0.0.1:8088/admin/models/profile \
  -H "Authorization: Bearer $SOVROUTER_ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "model_id": "mistralai/devstral-small-2512",
    "tier": "tier1_fast",
    "quant": "fp8",
    "max_ctx_tokens": 262144,
    "cost_blended_per_m": 0.22,
    "joules_per_query": 38.0,
    "eu_license_ok": true,
    "supports_thinking": false,
    "profile_source": "manual_probe",
    "skills": {"coding":0.93,"science_math":0.72,"reasoning":0.79,"long_context":0.90,"cli_itops":0.85,"general_qa":0.76},
    "bias": 0.0,
    "obs_count": 400,
    "emp_pass_ema": 0.82,
    "skill_ema": {"coding":0.93,"science_math":0.72,"reasoning":0.79,"long_context":0.90,"cli_itops":0.85,"general_qa":0.76},
    "last_updated_epoch_s": 1798300000
  }'

# Stream outcome feedback (privacy-safe: skill vector + pass/fail only, NO prompt text)
curl -s -X POST http://127.0.0.1:8088/admin/feedback \
  -H "Authorization: Bearer $SOVROUTER_ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"model_id":"mistralai/devstral-small-2512","passed":true,"cost_blended_per_m":0.22,"skill_weights":{"coding":0.7,"cli_itops":0.3}}'
```

### 5. Sync new public model prices & context limits (zero prompts sent)

```bash
# Refresh all Dec 2026+ open-weight families (fail-closed EU license tiers)
python3 -m training.sovrouter.sync_openrouter_catalog \
  --out models/model_profiles_openweight_2026.json \
  --eu-policy all --max-new 80

# Strict unmodified Apache-2.0 / MIT only, optionally hot-pushed via POST /admin/models/bulk
python3 -m training.sovrouter.sync_openrouter_catalog \
  --out models/model_profiles_eu_openrouter_v4.json \
  --eu-policy permissive --max-new 50 \
  --push-to-proxy http://127.0.0.1:8088
```

> **Note:** OpenRouter's public `/api/v1/models` endpoint requires no API key and never receives user prompts. Newly discovered models start marked `openrouter_catalog_sync_unprobed` with conservative `license_tier` flags (`permissive_eu` / `review_required` / `eu_blocked`) — operators must verify licensing and score them with a ~400-query probe before production use.

### 6. Open the Interactive Control Plane UI

Open [`ui/index.html`](ui/index.html) directly in any browser (or serve it with `python3 -m http.server`). It is **100% self-contained** — zero external CDNs, zero telemetry, dark & light mode — with a live Dec 2026 Open-Weight **Route Simulator** (`128` to `1M` tokens, family pills, license policy switcher), **Sync Live OpenRouter** & offline **Import JSON** buttons, **Hot-Onboard Custom / Local vLLM Model** form with auto-generated `curl`, an interactive **Open-Weight Cost vs. Capability Landscape**, and measured `v4.0` Pareto frontier charts.

---

## EU Sovereignty & Safety Summary

- **Zero raw prompts in audit logs:** `AuditRecord` stores `prompt_hmac16` digests only (enforced at compile time in Rust).
- **Hard fail-closed safety floors:** Deterministic rules lower-bound ML decisions; `SEV-1` outages cannot be downgraded, secrets return `403`, and `/admin/*` validates Bearer auth *before* JSON parsing (`401`).
- **Memory safety & supply chain:** All 12 Rust crates set `#![forbid(unsafe_code)]` (Rust edition `2024`). Kubernetes manifests (`deploy/`) run `nonroot`, `readOnlyRootFilesystem`, dropped capabilities, seccomp, and egress-deny `NetworkPolicy`.
- **Regulatory mapping:** Engineering hooks for EU AI Act Digital Omnibus Reg. `(EU) 2026/1744`, CRA Art. 14, GDPR, and NIS2 are documented in [`docs/eu-compliance.md`](docs/eu-compliance.md) *(engineering reference, not legal advice)*.

---

## Technical Deep Dive (for AI / ML Specialists)

### Headline Results vs. Undominated Single-Model Pareto Frontiers

Earlier 2026 audits (*AutoBench Wave 3*) showed that scalar difficulty routers often lose to a single well-chosen mid-tier model. SovRouter v4.0 replaces scalar routing with **decoupled per-model 6-dimensional capability profiles (`SkillVector`)** — covering `coding`, `science_math`, `reasoning`, `long_context`, `cli_itops`, and `general_qa` — combined with hard feasibility filtering and CARROT/IRT joint utility scoring:

$$U(m \mid x) = \log \hat{P}(\text{pass} \mid x, m) - \lambda_{\text{cost}} \cdot \tilde{C}(m) - \lambda_{J} \cdot \tilde{J}(m)$$

Measured strictly on held-out template-disjoint splits using real `Wikit/RoutingCompendium-cost` pricing (`LMArena55K` excluded, zero heuristic labels, `0` cross-split collisions):

| Benchmark (`n_test`, Models) | Undominated Single-Model Frontier | `v3` Scalar `p_hard` | **`v4` CARROT Ridge** | **`v4` Neural IRT** | **`v4` Ensemble** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`RouterBench`** (`3,255`, `11`) | `Yi-34B-Chat`: `0.6842 @ 1.035` | `0.6735 @ 2.194` (`+111.9%`) | **`0.6932 @ 0.885`** (`+0.90 pp`, `-14.5%`) | **`0.6876 @ 0.884`** (`+0.34 pp`, `-14.7%`) | **`0.6846 @ 0.859`** (`+0.04 pp`, `-17.1%`) |
| **`Sprout`** (`3,611`, `14`, `$/M`) | **`gpt-4o-mini`: `0.8040 @ $0.263`** (`llama-70b`: `0.8082 @ $0.900`) | `0.8069 @ $0.677` | **`0.8258 @ $0.350`** (`+2.18 pp` vs `4o-mini`)<br>`0.8071 @ $0.264` | **`0.8149 @ $0.281`** (`+1.09 pp` vs `4o-mini`) | **`0.8053 @ $0.245`** (`+0.13 pp`, **`-6.9%` vs `4o-mini`**) |
| **`FusionBench`** (`747`, `40`, `20` `_think`) | `llama-8b_think`: `0.6814 @ $0.200`<br>`nemotron-49b_think`: `0.7216 @ $0.900` | `0.7135 @ $0.705` (`-21.7%`) | **`0.7149 @ $0.240`** (`+3.12 pp` vs hull, **`-73.4%`**) | `0.7135 @ $0.647` (`-28.1%`) | **`0.7202 @ $0.420`** (`-53.3%`, think OFF `34.4%`) |

- **Cell-level ranking (`mean_model_auc`, prior → Ensemble):** `RouterBench` `0.5389 → 0.6929` · `Sprout` `0.6132 → 0.7891` · `FusionBench` `0.5794 → 0.8105`.
- **Empirical proof for `(model, think_mode)` profiles (`FusionBench` train split):** Enabling thinking on `gemma-2-9b-it` **raises** science (`0.3386 → 0.4665`, `+12.8 pp`), long-context (`0.6083 → 0.7258`, `+11.8 pp`), CLI/ITOps (`0.6752 → 0.7652`, `+9.0 pp`), and reasoning (`0.6599 → 0.7359`, `+7.6 pp`), while **hurting** coding (`0.4810 → 0.2727`, **`-20.8 pp`**). Treating `_think` variants as separate profiles lets the router skip thinking on coding and turn it on selectively.
- **Zero-retrain updatability (`reports/v4_updatability_proof.json`):** `400`-probe cold-start onboarding recovers full-train rankings at **`r = 0.9971`** (`MAE = 0.0162`) on RouterBench and **`r = 0.9870`** (`MAE = 0.0346`) on Sprout. A simulated `-0.60` regression on `openai-gpt-4o-mini` drains traffic share from **`58.5% → 1.5%`** within `150–350` requests.

![v4 Model Profiles vs Undominated Single-Model Frontier](docs/charts/08_v4_model_profiles_vs_single_model_frontier.png)

### Neural Stage-1 (`ettin-68m` v4 Fused), Calibration, Conformal Risk & OOD

Trained on **`175,832` clean real LLM-outcome rows** (`247,022` total after excluding `LMArena55K` — empirically flagged as noise with `0.473–0.486` AUC even for prompt length) using a `192`-tok head + `64`-tok tail window fused with `39` full-prompt scalars:

- **Held-out clean test (`n = 28,300`):** **`ROC-AUC = 0.8810 [0.8768, 0.8850]`**, `Acc = 0.8180`, `Brier = 0.1314`, **`ECE_platt = 0.0158`**, `Wikit 6-bench = 0.8385` (`ECE = 0.0132`).
- **Third-split Conformal Risk Control (`n_hard_crc = 10,906`):** **3/3 PASS** (`α=0.01`: `0.0066`, `α=0.03`: `0.0281`, `α=0.05`: `0.0469`).
- **Unseen OOD — `RouteWorks/RouterArena` (`CC-BY-4.0`, `n = 8,396`):** **`0.6439 [0.6308, 0.6576]`** (`Language 0.7618`, `CS/IT 0.7557`, `Science 0.7146`, `Arts 0.6146`, `History 0.5680`, `Literature 0.5496`, `Technology 0.5474`).
- **Unseen OOD — `AutoBench Wave 3` (`CC-BY-4.0`, `n = 252`):** **`0.5748 [0.5042, 0.6417]`** (95% CI strictly `> 0.50`; `large_model_gap = 0.6413`, `STEM = 0.6229`).
- **Parity Audits:** Pure-Rust `B6_v3` `max|Δ p_cal| = 1.11e-16`, `max|Δ struct32| = 0.0`, `top-1 = 100%`. FP32 ONNX (`273.15 MB`) **`r = 1.00000`, `max|Δ| ≤ 1.01e-4`, `top-1 = 100%`** across `32..512` tokens.
- **1M-Token Pure-Rust Hot Path (`4.19 MB` / `~1.05M tok`):** `scan p50 = 45.14 ms`, `Drain3 p50 = 36.20 ms`, **`total p50 = 81.98 ms` (`p95 = 96.42 ms`, `RSS = 9.57 MB`)**, `100%` needle recall (`18,724.9×` synthetic repetitive collapse; heterogeneous logs `778.3×`, `code_iac 286.8×`; real production logs typically `3×–20×`).
- **Adversarial Red-Team (`reports/stage6_redteam.json`):** **`210/210`** (`65/65` SEV-1 recall, `30/30` secret recall, `0.0` FPR, `0/50` confounder-gadget ASR).

| Per-Benchmark ROC-AUC (`v3.0`, incl. `LMArena` Noise Audit) | Real Cost Replay & `AutoBench` OOD (`v3.0`) |
| :---: | :---: |
| ![v3 Per-Benchmark AUC](docs/charts/06_v3_scale_per_benchmark_auc.png) | ![v3 Real Cost Replay and OOD](docs/charts/07_v3_real_cost_replay_and_ood.png) |

| 4.19 MB Pure-Rust Latency & Recall | 7-Family Adversarial Red-Team (`210/210`) |
| :---: | :---: |
| ![1M Latency and Recall](docs/charts/02_v2_1m_latency_and_recall.png) | ![Red-Team](docs/charts/04_v2_redteam_7family.png) |

### Honest Limitations (Read Before Production)

1. **`AutoBench Wave 3` length baseline:** Raw prompt length (`AUC = 0.6504`) still outperforms `ettin-68m` v4 (`0.5748`) on long open-ended prompts truncated to `256` tokens. Longer windows / chunk encoding (`docs/1m-context-compression.md`) are recommended for open-ended prose.
2. **INT8 PTQ is *not* promoted:** Even with 20 fusion/head nodes kept in FP32, post-training dynamic INT8 (`69.07 MB`) hits `r = 0.9074–0.9301 < 0.99`. Ship FP32 ONNX or pure-Rust `B6_v3` until QAT closes `r ≥ 0.99`.
3. **Dataset SPDX disclosure:** `Wikit/RoutingCompendium-perf` does not declare a top-level SPDX tag on its Hugging Face card; verify constituent dataset terms before commercial redistribution of trained weights (`docs/datasets-and-licenses.md`).
4. **Benchmark fixture flags:** `models/model_profiles_sprout_v4.json` and `sync_openrouter_catalog.py` heuristic `eu_license_ok` hints are **not** legal sign-off. Review every model's license (e.g., Llama Community EU multimodal restrictions, MNPL, CC-BY-NC) before enabling it.
5. **Single-machine replay:** Cost savings are evaluated on real published outcome matrices, not live multi-node GPU cluster telemetry; KV-cache ZMQ event integration is next (`v5`).

---

## Documentation Index

| Document | Audience | Contents |
| :--- | :--- | :--- |
| [`docs/architecture.md`](docs/architecture.md) | IT & AI | 12-crate map, request lifecycle, HTTP endpoints, security invariants |
| [`docs/benchmarks.md`](docs/benchmarks.md) | AI / Eval | Full measured tables (`v4.0`, `v3.0`, `v2.2`), CIs, parity & red-team logs |
| [`docs/updatability-and-openrouter.md`](docs/updatability-and-openrouter.md) | IT & AI | Adding new models, `400`-probe onboarding, OpenRouter/Arena/LiveBench comparison |
| [`docs/datasets-and-licenses.md`](docs/datasets-and-licenses.md) | Legal & AI | Source datasets, anti-leakage split protocol, SPDX disclosures |
| [`docs/eu-compliance.md`](docs/eu-compliance.md) | Legal / Sec | EU AI Act Reg. `(EU) 2026/1744`, CRA Art. 14, GDPR, NIS2 mapping |
| [`docs/threat-model.md`](docs/threat-model.md) | Security | Primary 2025–2026 threat evidence & 6-row fail-safe degradation matrix |
| [`docs/model-pool-eu.md`](docs/model-pool-eu.md) | Infra / IT | Reference EU-sovereign 4-tier open-weight pool & exclusions |
| [`docs/1m-context-compression.md`](docs/1m-context-compression.md) | AI / Systems | Drain3, prefill/KV compression literature, L4 chunk-encoder timings |
| [`paper/sovrouter_paper.md`](paper/sovrouter_paper.md) | Research | Full technical paper + LaTeX ([`.tex`](paper/sovrouter_paper.tex)) + 39-entry [`references.bib`](paper/references.bib) |
| [`MODEL_CARD.md`](MODEL_CARD.md) | All | Shipped weights, promotion verdict (`K1..K9`), intended use & limits |

---

## Citation & License

Released under the **Apache License 2.0** ([`LICENSE`](LICENSE)). Copyright 2026 Ahmed YAKDHANE.

```bibtex
@misc{yakdhane2026sovrouter,
  title  = {SovRouter: Sovereign Local-LLM Routing at 1M Tokens with Hot-Updatable Capability Profiles},
  author = {Yakdhane, Ahmed},
  year   = {2026},
  url    = {https://github.com/ykbytes/sovrouter},
  note   = {Apache-2.0; model weights at https://huggingface.co/tokens/sovrouter}
}
```
