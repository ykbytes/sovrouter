# SovRouter v6 — EU-Sovereign Zero-Unsafe Rust ONNX AI Gateway & MCPShield

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**SovRouter v6** is a self-hosted, air-gapped-ready, **zero-unsafe Rust** OpenAI-compatible AI gateway combining:
1. **Tariff-decoupled `CARROT-Ridge + Residual MLP` routing** over frozen FP32 `ibm-granite/granite-embedding-107m-multilingual` ONNX (`ort = "=2.0.0-rc.15"`, `tokenizers = "0.23"`, `GraphOptimizationLevel::Level3`), with live-editable per-token tariffs, Duan smearing, UCB-guarded budget enforcement, and bit-tight Python↔Rust parity (`64/64` top-1 agreement across all 5 artifacts, `max|Δq| ≤ 3.78e-7`, `7.06–22.60 ms` p50 CPU).
2. **Zero-leakage 6-domain operational classifier (`Domain6 v6`)**: `93.29%` accuracy / `92.78%` macro-F1 on `4,804` de-leaked training rows (`0` cross-task prompt overlap), `64/64` Rust parity (`max|Δp| = 3.01e-7`).
3. **Integrated MCPShield L1–L4 security pipeline + `GuardV3` direct-logit ONNX runtime support**: Unicode smuggling canonicalizer, SHA-256 MCP tool pinner, low-FPR rules, bidirectional URL/numeric egress firewall, and strict SHA-256 encoder/tokenizer startup binding (`requires_encoder: true`, `direct_logit_onnx: true` supporting `mmBERT-small` 1536-token sliding windows).
4. **Enterprise proxy hardening**: SSRF/IPv6/userinfo blocking, tenant-scoped KV cache with eviction, CSPRNG GDPR log hashing, fail-closed guard/admin auth, Prometheus cardinality caps, RAII circuit breakers, and streaming timeouts.

- **Model weights (Hugging Face):** [`tokens/sovrouter`](https://huggingface.co/tokens/sovrouter) (public, Apache-2.0)
- **Companion security guard & benchmark:** [`tokens/mcpshield-guard-v3`](https://huggingface.co/tokens/mcpshield-guard-v3) / [`ykbytes/mcpshield-bench`](https://github.com/ykbytes/mcpshield-bench)
- **Standalone zero-CDN dashboard:** [`ui/index.html`](ui/index.html) (open directly in any browser)
- **Model card & honest limitations:** [`MODEL_CARD.md`](MODEL_CARD.md)

---

## Architecture

![SovRouter v6 Zero-Unsafe Rust ONNX AI Gateway](docs/assets/sovrouter_architecture.png)

## Verified SovRouter v6 Results (`reports_v6/`)

![SovRouter v6 Routing Savings and Gains Over Fixed Baselines](docs/assets/sovrouter_v6_savings_and_gains.png)

Every pool is evaluated on strict, de-leaked splits (`0` cross-task overlap, ambiguous/non-positive prices excluded), with UCB-guarded budget selection tuned **strictly on validation** and evaluated once on test against the **best feasible fixed 2-arm mixture** via **10,000-sample paired bootstrap 95% CIs**.

### 1. Deployed Zero-Unsafe Rust v6 Scorecard & Live `ort` Parity (`64` fixtures/artifact)

| Pool (`train / val / test × M`) | Reference Model (`m_ref`) | Budget Cap | Quality Retained | Cost Saved | Δ vs Best Fixed 2-Arm Mix `[95% CI]` | Rust `ort` Parity | `max\|Δq\|` | Rust p50 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `flagship_13` (`6,101 / 1,503 / 1,551 × 13`) | `gemini-2.5-pro` (`0.6634`) | `50%` | **`102.14%`** | **`60.89%`** | **`+4.78 pp`** `[+3.19, +6.36]` | `64/64` | `1.73e-7` | `7.06 ms` |
| `local_8b` (`8,636 / 2,045 / 2,186 × 20`) | `Qwen3-8B` (`0.6969`) | `75%` | **`101.35%`** | **`35.11%`** | **`+7.08 pp`** `[+5.43, +8.73]` | `64/64` | `2.68e-7` | `16.06 ms` |
| `r2_openweight_budget` (`21,044 / 4,521 / 4,551 × 12`) | `Qwen3-Next-80B@b2000` (`0.7998`) | `75%` | **`99.84%`** | **`25.53%`** | **`+1.88 pp`** `[+1.28, +2.47]` | `64/64` | `3.78e-7` | `12.43 ms` |
| `wmo_routerbench_9` (`825 / 177 / 176 × 9`) | `opus-4-8` (`0.9545`) | `75%` | **`100.00%`** | **`57.87%`** | `+0.75 pp` `[-0.98, +2.82]` | `64/64` | `7.77e-8` | `22.60 ms` |
| `domain_6class_v6` (`4,804` clean train) | 6 operational domains | — | **`93.29%` acc** | **`92.78%` F1** | Zero cross-task leakage | `64/64` | `3.01e-7` (`prob`) | — |

### 2. External Transfer, Action-Space Decomposition, and Cold-Start Audits

![RouterArena Zero-Shot Live-Tariff Transfer](docs/assets/sovrouter_routerarena_transfer.png)

- **RouterArena Zero-Shot Live-Tariff Transfer (`6,402` zero-overlap queries, `reports_v6/router_v6_routerarena.json`):** Decoupling expected output token prediction from live per-token tariffs eliminated the v5 pricing-shift collapse (`0.6602 @ $0.1034/1k` baked stale R2 tariff → **`0.6769 @ $0.0700/1k`** live frugal tariff, `-32.3%` cheaper and statistically tied with `always_235b` `0.6793`, `Δ = -0.24 pp`, 95% CI `[-0.74, +0.25] pp`).
- **BULLPEN 300-Probe Cold-Start (`reports_v6/router_v6_routerarena_bullpen.json`):** 300 probe rows immediately identified and dropped the dominated `80B` arm (`0` queries routed to `80B`), achieving `3.28%` lower spend than `always_235b`.
- **R2 Action-Space Decomposition (`reports_v6/router_v6_r2_openweight_budget.json`):** On `r2_openweight_budget` at 75% cap, single-model adaptive token budgeting on `Qwen3-Next-80B` (`@b200` vs `@b2000`) alone retains **`100.28%`** quality at **`27.07%`** savings (`+2.23 pp` vs fixed mix), while cross-model routing at fixed `b2000` delivers **`+7.01 pp`** over fixed mix — proving both adaptive token budgeting and genuine multi-model routing (validated on `flagship_13` & `local_8b`) contribute independently.

## Quickstart

```bash
git clone https://github.com/ykbytes/sovrouter.git
cd sovrouter

# 1. Verify Rust build, clippy, and unit/E2E tests (14/14 passing)
cargo clippy --workspace --all-targets -- -D warnings
cargo test --locked --workspace
cargo build --locked --release --bins

# 2. Verify Python hygiene & SPDX license compliance (10/10 passing)
python3 -m pytest tests/ -v
python3 scripts/check_licenses.py .

# 3. Download FP32 Granite-107M ONNX + SovRouter v6 heads from Hugging Face
hf download tokens/sovrouter --local-dir models_v6

# 4. Prove bit-tight live Rust <-> Python ort parity (64/64)
./target/release/sovrouter-cli parity \
  --onnx-model models_v6/granite_107m_multi_fp32.onnx \
  --tokenizer models_v6/tokenizer.json \
  --router-artifact models_v6/router_v6_flagship_13.json \
  --domain-artifact models_v6/domain_6class_v6.json \
  --tol 0.0001 --threads 4

# 5. Run the unified OpenAI-compatible proxy
SOVROUTER_CONFIG=examples/proxy_config_openweight_vllm.json ./target/release/sovrouter-proxy
```

## Run on Your Laptop Behind OpenCode (OpenRouter + OpenCode Models)

No GPU required (**measured `1,422 MB` RSS RAM** with both FP32 ONNX models loaded; **`6.85 ms` route / `22 ms` shield** on short prompts, `~78 ms` p50 on mixed/long fixtures on AMD Ryzen 5 5600H CPU). Full guide: [`docs/laptop-opencode-guide.md`](docs/laptop-opencode-guide.md).

```bash
# 1. Install models, OpenRouter/OpenCode preset config, and dual V2/V1 OpenCode plugin
./scripts/laptop/install-laptop.sh --preset hybrid --guard v4 --wire-opencode

# 2. Add keys to ~/.config/sovrouter/env (or use --preset free for $0/$0 models)
#    OPENROUTER_API_KEY=...
#    OPENCODE_API_KEY=...

# 3. Start proxy on 127.0.0.1:8787 & run smoke check
./scripts/laptop/run-laptop.sh --daemon
./scripts/laptop/run-laptop.sh --check
```

Select **`sovrouter/auto`** in OpenCode to route automatically across OpenRouter & OpenCode models with live MCPShield protection.

## Honest Limitations & Disclosures

- **Small-N matched-spend routing (`CodeRouterBench ood176`, `n = 176`):** On 5-fold nested CV (`112` inner train rows per fold), `gpt-5.4` (`64.20% @ $18.27`) strongly dominates all cheaper arms (`19.9%–33.0%`). Unregularized multi-arm routing overfits (`35.23%`), confirming that production gateways should fall back to `m_ref` when labeled pool size is `< 500`.
- **Why FP32 ONNX is mandatory on Granite-107M:** Dynamic PTQ INT8 drops embedding cosine similarity to `0.62146` vs FP32. SovRouter v6 binds `encoder_sha256` and `tokenizer_sha256` at startup and rejects unverified or mismatched binaries fail-closed.
- **Frozen embeddings beat multi-task fine-tuning:** Across all 4 routing pools and de-leaked `Domain6`, frozen `granite-embedding-107m-multilingual` FP32 embeddings + ridge/MLP residual heads outperformed v5 multi-task fine-tuning (which suffered mild negative transfer) while enabling zero-retraining tariff edits.
- **License:** Apache-2.0 (`LICENSE`).
