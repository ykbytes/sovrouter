# SynapseGate v9 — EU-Sovereign Zero-Unsafe Rust ONNX AI Gateway & SynapseGuard

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**SynapseGate v9** builds on the v8 zero-unsafe Rust ONNX gateway with verified security, routing, failover, and test-coverage hardening (`reports_v9/v9_summary.json`, **`37/37` Rust tests** up from `24/24`, **`0` clippy warnings**, **`64/64` live ONNX parity**):
- **Fixed `struct8[1]` prompt-token cost calculation** (`carrot_router.rs`): eliminated ~3–4× prompt token/cost inflation caused by reading `struct8[0]` (`log1p(n_chars)`) instead of `struct8[1]` (`log1p(tok_count)`), verified against live `synapsegate parity` (`max_pred_cost_err = 7.06e-10`, `v6_legacy_prompt_tok_adjusted = true`).
- **Failover & streaming correctness** (`proxy/src/lib.rs`): `build_failover_attempts` now enforces `require_tools` and `min_context_window` on every fallback model and includes fallback `replica_urls`; streaming requests gate `permit.record_success()` on `2xx/3xx` and budget/positive bandit updates on `2xx`.
- **Hardened L1–L4 MCP & egress defenses**: `mcp_pinner.rs` canonicalizes tool descriptions/schemas (incl. `decoded_previews`) before shadowing checks; `inspect_chat_request_shield` blocks zero-width floods (`>= 3`) and homoglyphs on tools and passes `tc.cleaned_text` to `guard_v2`; `egress.rs` expands `SENSITIVE_PATHS` (`.kube/config`, `.docker/config.json`, `/proc/self/environ`, `id_ed25519`) and normalizes backslash schemes; `rules.rs` generalizes separated-letter deobfuscation and adds `sk-or-`, `xoxb-`, and `AIza` secret patterns.
- **Model retention (honest):** `domain_6class_v8.json`, `irt_coldstart_v7.json`, and `router_v6_*` remain unchanged in production (no unverified CPU retraining shipped).

**SynapseGate v8/v9** is a self-hosted, air-gapped-ready, **zero-unsafe Rust** OpenAI-compatible AI gateway combining:
1. **Tariff-decoupled `CARROT-Ridge + Residual MLP` routing** over frozen FP32 `ibm-granite/granite-embedding-107m-multilingual` ONNX (`ort = "=2.0.0-rc.15"`, `tokenizers = "0.23"`, `GraphOptimizationLevel::Level3`), with live-editable per-token tariffs (`use_live_tariffs: true`), concave **`cost_mode: "log_rate"`** cost scaling, Duan smearing, UCB-guarded budget enforcement, and bit-tight Python↔Rust parity (`64/64` top-1 agreement across every artifact, `max|Δq| ≤ 3.78e-7`).
2. **De-biased `Domain6 v8` + Universal `IRT Cold-Start v7`:** Zero-extra-ONNX-pass Item Response Theory head (`irt_coldstart_v7.json`, `91 KB`, `36,606` de-leaked prompts, `+6.66%` to `+9.87%` Brier improvement, `0.9500` blind hard-vs-easy AUC; kept over a rejected `v8` ablation) paired with **`domain_6class_v8.json`** (`+5,373` SPDX-clean prose/code/EU-legal/math/log rows, doubling blind `routing_300` coarse match from `23.33% → 50.00%` proxy / `51.67%` Python, `64/64` Rust parity `max|Δp| = 1.11e-7`), **`mixed_pool_irt_unified: true`** symmetric mixed-pool scoring, and a **`0.06 ms` Stage-0 fast path**.
3. **Two First-Class Profiles & Self-Healing Universal Failover:**
   - **`local-openweight`** ([`examples/profile_local_openweight.json`](examples/profile_local_openweight.json)): 100% air-gapped EU-sovereign Apache-2.0 / MIT models only (`Qwen3-8B`, `Qwen2.5-Coder-7B`, `DeepSeek-R1-0528-Qwen3-8B`, `Qwen3-30B-A3B`, `Qwen3-Next-80B-A3B`, `Mistral-Small-3.2-24B`, optional Ollama).
   - **`universal`** ([`examples/profile_universal_aggregator.json`](examples/profile_universal_aggregator.json)): Multi-provider aggregator (OpenRouter, OpenCode Zen, Mistral, local Ollama) with **credential-gated eligibility** (skips unsubscribed paid providers automatically), **`frugal` / `auto` / `quality`** routing presets, live price/context catalog sync (`scripts/laptop/sync-models.py`), `supports_tools` & context-window hard filtering, `min_reasoning_max_tokens` protection, and **automatic `402` / `429` / `401` / `403` / `5xx` failover** with instant circuit-breaker tripping.
4. **Integrated SynapseGuard L1–L4 security pipeline + `GuardV4` direct-logit ONNX runtime support**: Unicode smuggling canonicalizer, SHA-256 MCP tool pinner, low-FPR rules, bidirectional URL/numeric egress firewall, and strict SHA-256 encoder/tokenizer startup binding (`mmBERT-small` 1536-token sliding windows).
5. **Enterprise proxy hardening**: SSRF/IPv6/userinfo blocking, tenant-scoped KV cache with eviction, CSPRNG GDPR log hashing, fail-closed guard/admin auth, Prometheus cardinality caps, RAII circuit breakers, and streaming timeouts.

- **Model weights (Hugging Face):** [`tokens/synapsegate-router`](https://huggingface.co/tokens/synapsegate-router) (public, Apache-2.0)
- **Companion security guard & benchmark:** [`tokens/synapseguard-v4`](https://huggingface.co/tokens/synapseguard-v4) / [`ykbytes/synapseguard`](https://github.com/ykbytes/synapseguard)
- **Live 300-Prompt Routing + 100-Prompt Injection Evaluation Report:** [`docs/evaluation-300-routing-and-guard-report.md`](docs/evaluation-300-routing-and-guard-report.md)
- **Standalone zero-CDN dashboard:** [`ui/index.html`](ui/index.html) (open directly in any browser)
- **Model card & honest limitations:** [`MODEL_CARD.md`](MODEL_CARD.md)

---

## Architecture

![SynapseGate Zero-Unsafe Rust ONNX AI Gateway](docs/assets/synapsegate_architecture.png)

## Verified Routing Results (`reports_v6/` & `reports_v7/`)

![SynapseGate Routing Savings and Gains Over Fixed Baselines](docs/assets/synapsegate_v6_savings_and_gains.png)

Every pool is evaluated on strict, de-leaked splits (`0` cross-task overlap, ambiguous/non-positive prices excluded), with UCB-guarded budget selection tuned **strictly on validation** and evaluated once on test against the **best feasible fixed 2-arm mixture** via **10,000-sample paired bootstrap 95% CIs**.

### 1. Deployed Zero-Unsafe Rust Scorecard & Live `ort` Parity (`64` fixtures/artifact)

| Artifact (`train / val / test × M`) | Reference (`m_ref`) | Budget Cap | Quality / Accuracy | Cost Saved / Gain | Δ vs Best Fixed 2-Arm Mix `[95% CI]` | Rust `ort` Parity | Max Parity Error | Rust p50 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `router_v6_flagship_13` (`6,101 / 1,503 / 1,551 × 13`) | `gemini-2.5-pro` (`0.6634`) | `50%` | **`102.14%`** ret. | **`60.89%`** | **`+4.78 pp`** `[+3.19, +6.36]` | `64/64` | `1.73e-7` (`q`) | `7.06 ms` |
| `router_v6_local_8b` (`8,636 / 2,045 / 2,186 × 20`) | `Qwen3-8B` (`0.6969`) | `75%` | **`101.35%`** ret. | **`35.11%`** | **`+7.08 pp`** `[+5.43, +8.73]` | `64/64` | `2.68e-7` (`q`) | `16.06 ms` |
| `router_v6_r2_openweight_budget` (`21,044 / 4,521 / 4,551 × 12`) | `Qwen3-Next-80B@b2000` (`0.7998`) | `75%` | **`99.84%`** ret. | **`25.53%`** | **`+1.88 pp`** `[+1.28, +2.47]` | `64/64` | `3.78e-7` (`q`) | `12.43 ms` |
| `router_v6_wmo_routerbench_9` (`825 / 177 / 176 × 9`) | `opus-4-8` (`0.9545`) | `75%` | **`100.00%`** ret. | **`57.87%`** | `+0.75 pp` `[-0.98, +2.82]` | `64/64` | `7.77e-8` (`q`) | `22.60 ms` |
| **`domain_6class_v8`** (`8,562` clean train, prose+code+EU+logs, `T=1.05`) | 6 operational domains | — | **`90.49%` `v8_test`** | **`51.67%` blind `300`** | `+28.34 pp` vs `v7` blind `300`, `0` leakage | **`64/64`** | `1.11e-7` (`prob`) | — |
| **`irt_coldstart_v7`** (`36,606` prompts across 4 pools) | Unseen cold-start models | — | **`0.683–0.741`** hard AUC | **`+6.7–9.9%`** Brier gain | Zero extra ONNX pass | **`64/64`** | `3.12e-7` (`diff`) | — |

### 2. Universal IRT Cold-Start v7 Evaluation (`reports_v7/synapsegate_v7_irt_and_domain.json`)

Treating every model as completely unseen (only its scalar prior accuracy is given, combined with `IRT(q)` difficulty & discrimination):

| Held-Out Pool (`n_test × M`) | Hard-Prompt AUC | Mean Per-Model AUC | IRT Brier ↓ | Constant-Prior Brier ↓ | Brier Gain |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `flagship_13` (`1,551 × 13`) | **`0.6831`** | `0.6767` | **`0.2285`** | `0.2455` | **`+6.92%`** |
| `local_8b` (`2,186 × 20`) | **`0.7362`** | `0.6833` | **`0.2167`** | `0.2404` | **`+9.87%`** |
| `r2_openweight_budget` (`4,551 × 12`) | **`0.7406`** | `0.6716` | **`0.1821`** | `0.1951` | **`+6.66%`** |
| `wmo_routerbench_9` (`176 × 9`, ceiling-saturated) | `0.4591` | `0.5198` | `0.0991` | `0.0963` | `-2.90%` *(matched via CARROT directly)* |

### 3. External Transfer, Action-Space Decomposition, and Cold-Start Audits

![RouterArena Zero-Shot Live-Tariff Transfer](docs/assets/synapsegate_routerarena_transfer.png)

- **RouterArena Zero-Shot Live-Tariff Transfer (`6,402` zero-overlap queries, `reports_v6/router_v6_routerarena.json`):** Decoupling expected output token prediction from live per-token tariffs eliminated the v5 pricing-shift collapse (`0.6602 @ $0.1034/1k` baked stale R2 tariff → **`0.6769 @ $0.0700/1k`** live frugal tariff, `-32.3%` cheaper and statistically tied with `always_235b` `0.6793`, `Δ = -0.24 pp`, 95% CI `[-0.74, +0.25] pp`).
- **BULLPEN 300-Probe Cold-Start (`reports_v6/router_v6_routerarena_bullpen.json`):** 300 probe rows immediately identified and dropped the dominated `80B` arm (`0` queries routed to `80B`), achieving `3.28%` lower spend than `always_235b`.
- **R2 Action-Space Decomposition (`reports_v6/router_v6_r2_openweight_budget.json`):** On `r2_openweight_budget` at 75% cap, single-model adaptive token budgeting on `Qwen3-Next-80B` (`@b200` vs `@b2000`) alone retains **`100.28%`** quality at **`27.07%`** savings (`+2.23 pp` vs fixed mix), while cross-model routing at fixed `b2000` delivers **`+7.01 pp`** over fixed mix — proving both adaptive token budgeting and genuine multi-model routing contribute independently.

## Quickstart

```bash
git clone https://github.com/ykbytes/synapsegate.git
cd synapsegate

# 1. Verify Rust build, clippy, and unit/E2E tests (17/17 passing)
cargo clippy --workspace --all-targets -- -D warnings
cargo test --locked --workspace
cargo build --locked --release --bins

# 2. Verify Python hygiene & SPDX license compliance (10/10 passing)
python3 -m pytest tests/ -v
python3 scripts/check_licenses.py .

# 3. Download FP32 Granite-107M ONNX + SynapseGate v6/v7 heads from Hugging Face
hf download tokens/synapsegate-router --local-dir models_v6

# 4. Prove bit-tight live Rust <-> Python ort parity (64/64 across CARROT + Domain6 v8 + IRT v7)
./target/release/synapsegate parity \
  --onnx-model models_v6/granite_107m_multi_fp32.onnx \
  --tokenizer models_v6/tokenizer.json \
  --router-artifact models_v6/router_v6_wmo_routerbench_9.json \
  --domain-artifact models_v6/domain_6class_v8.json \
  --irt-artifact models_v6/irt_coldstart_v7.json \
  --tol 0.0001 --threads 4
```

## Run on Your Laptop Behind OpenCode (Universal or Local Open-Weight)

No GPU required (**measured `1.4 GB` RSS RAM** with both FP32 ONNX models loaded; **`0.1 ms`** Stage-0 trivial chat, **`4.9–10.0 ms`** full ONNX route, **`23 ms`** SynapseGuard v4 scan on AMD Ryzen 5 5600H CPU). Full guide: [`docs/laptop-opencode-guide.md`](docs/laptop-opencode-guide.md).

```bash
# Option A: Universal multi-provider profile (OpenRouter + OpenCode + Mistral + local Ollama)
./scripts/laptop/install-laptop.sh --profile universal --sync-live --guard v4 --wire-opencode

# Option B: 100% air-gapped EU-sovereign local open-weight profile (vLLM/SGLang/Ollama only)
./scripts/laptop/install-laptop.sh --profile local-openweight --guard v4 --wire-opencode

# Add ONLY the API keys you own to ~/.config/synapsegate/env (unsubscribed providers are skipped automatically)
./scripts/laptop/run-laptop.sh --daemon
./scripts/laptop/run-laptop.sh --check
```

In OpenCode, pick **`synapsegate/auto`** (balanced), **`synapsegate/frugal`** (4× cost penalty, free-first), or **`synapsegate/quality`** (frontier-first). If a paid model returns `402` or a free tier returns `429`, SynapseGate trips its circuit open and automatically fails over to the next highest-utility healthy model.

## Honest Limitations & Disclosures

- **Small-N matched-spend routing (`CodeRouterBench ood176`, `n = 176`):** On 5-fold nested CV (`112` inner train rows per fold), `gpt-5.4` (`64.20% @ $18.27`) strongly dominates all cheaper arms (`19.9%–33.0%`). Unregularized multi-arm routing overfits (`35.23%`), confirming that production gateways should fall back to `m_ref` when labeled pool size is `< 500`.
- **Ceiling-saturated `wmo_routerbench_9` under cold-start IRT:** Because `wmo_routerbench_9` has `~92%+` average accuracy across only `176` test prompts, zero-shot IRT Brier trails constant priors by `-2.90%` on that small pool; those models are matched directly by `CARROT-Ridge`, while IRT boosts unseen-model calibration by `+6.66%` to `+9.87%` on realistic heterogeneous pools (`flagship_13`, `local_8b`, `r2_openweight_budget`).
- **Why FP32 ONNX is mandatory on Granite-107M:** Dynamic PTQ INT8 drops embedding cosine similarity to `0.62146` vs FP32. SynapseGate binds `encoder_sha256` and `tokenizer_sha256` at startup and rejects unverified or mismatched binaries fail-closed.
- **License:** Apache-2.0 (`LICENSE`).
