# SovRouter v5 — EU-Sovereign Zero-Unsafe Rust ONNX AI Gateway & MCPShield

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**SovRouter v5** is a self-hosted, air-gapped-ready, **zero-unsafe Rust** OpenAI-compatible AI gateway that combines:
1. **Multi-model cost/quality routing (`CARROT-Ridge`)** on top of a `107M`-parameter multilingual encoder (`ibm-granite/granite-embedding-107m-multilingual`, Apache-2.0) in **FP32 ONNX** (`ort = "=2.0.0-rc.15"`, `tokenizers = "0.23"`), with verified Python↔Rust numerical parity (`max|Δ| ≤ 3.87e-6`, `32/32` top-1 agreement across all 5 artifacts).
2. **Real-token selective thinking control** (routing between `think-off` and `think-on` model variants with val-tuned `λ`).
3. **Integrated MCPShield L1–L4 security pipeline + optional `mcpshield-guard-v2` neural guard** (Unicode canonicalization, MCP tool schema pinning, low-FPR structural rules, bidirectional URL/numeric egress firewall).
4. **Enterprise proxy hardening**: SSRF/IPv6/userinfo blocking, tenant-scoped KV cache with eviction, CSPRNG GDPR log hashing, fail-closed guard/admin auth, Prometheus escaping + cardinality caps, circuit breakers with RAII `ProbePermit`, and streaming timeouts.

- **Model weights (Hugging Face):** [`tokens/sovrouter`](https://huggingface.co/tokens/sovrouter) (public, Apache-2.0)
- **Companion security guard & benchmark:** [`tokens/mcpshield-guard-v2`](https://huggingface.co/tokens/mcpshield-guard-v2) / [`ykbytes/mcpshield-bench`](https://github.com/ykbytes/mcpshield-bench)
- **Standalone zero-CDN dashboard:** [`ui/index.html`](ui/index.html) (open directly in any browser)
- **Model card & limitations:** [`MODEL_CARD.md`](MODEL_CARD.md)

---

## Architecture

```mermaid
flowchart LR
  REQ[OpenAI-Compatible Request] --> AUTH[Admin / Tenant Auth & SSRF Check]
  AUTH --> L1["L1: Unicode Canonicalizer<br/>(Tags, Bidi, Homoglyphs)"]
  L1 --> L2["L2: MCP Tool Pinner<br/>(SHA-256 Schema Binding)"]
  L2 --> L3a["L3a: Low-FPR Rules"]
  L3a --> L3b["L3b: Optional Guard v2 ONNX<br/>(mcpshield-guard-v2 FP32)"]
  L3b --> ENC["Granite-107M-Multi FP32 ONNX<br/>(Rust ort, Level3 opt)"]
  ENC --> HEAD["CARROT-Ridge + Domain6<br/>([embedding, struct8] features)"]
  HEAD --> LLM[Selected Local / Open-Weight Model<br/>+ Thinking Mode]
  LLM --> L4["L4: Bidirectional Egress Firewall<br/>(URL & Numeric Tamper Check)"]
  L4 --> RES[Response]
```

## Workspace Layout

| Path | Description |
| :--- | :--- |
| `crates/sovrouter-core/` | Core routing math, `CARROT-Ridge`, structural features, tenant KV cache, circuit breakers |
| `crates/sovrouter-ml/` | Zero-unsafe `ort` ONNX Runtime (`GraphOptimizationLevel::Level3`) + `tokenizers` wrapper |
| `crates/sovrouter-shield/` | Pure-Rust L1–L4 MCPShield pipeline (1:1 parity with `mcpshield-bench` Python implementation) |
| `crates/sovrouter-proxy/` | Axum OpenAI-compatible HTTP proxy with streaming timeouts, fail-closed auth & Prometheus metrics |
| `crates/sovrouter-cli/` | Unified CLI (`serve`, `route`, `shield`, `parity`, `probe`) |
| `training/sovrouter/` | Reproducible CPU/GPU training, `dynamo=True` ONNX export, multi-pool & CodeRouterBench evaluation |
| `scripts/` | `check_licenses.py`, `build_dashboard.py`, `colab_train_all.py` |
| `deploy/` | Hardened `Dockerfile.distroless`, `k8s-deployment.yaml`, `networkpolicy-egress-deny.yaml` |
| `examples/` | Open-weight vLLM proxy configuration (`proxy_config_openweight_vllm.json`) |
| `ui/index.html` | Self-contained zero-CDN benchmark & parity dashboard |

## Verified Results

All routing baselines share the exact same `[embedding, struct8]` features, with `λ` tuned **strictly on validation** before single-shot test evaluation. Full raw JSON reports live in `reports_v5/`.

### Multi-Model Routing (`frozen` CPU INT8 vs `GPU fine-tuned` FP32)

| Pool (`train / val / test × M`) | Best Single Model (`perf`) | Frozen `CARROT-Ridge` | Frozen Ensemble | GPU FT FP32 `CARROT-Ridge` | GPU FT FP32 Ensemble | RoRF (FT / Frozen) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `flagship_13` (`8,785 / 1,899 / 1,882 × 13`) | `gemini-2.5-pro` (`0.6076`) | `0.6193` | **`0.6216`** | `0.6150` | `0.6215` | `0.6005` / `0.6078` |
| `local_8b` (`10,346 / 2,185 / 2,186 × 20`) | `Qwen3-8B` (`0.6969`) | `0.6972` | **`0.6982`** | `0.6949` | **`0.6982`** | `0.6969` / `0.7000` |
| `r2_openweight_budget` (`21,233 / 4,549 / 4,551 × 12`) | `Qwen3-Next-80B@b2000` (`0.7998`) | `0.7845` | `0.7910` | `0.7908` | `0.7903` | **`0.7936`** / `0.7883` |
| `wmo_routerbench_9` (`839 / 179 / 181 × 9`) | `opus-4-8` (`0.9448`) | **`0.9643`** | `0.9596` | `0.9558` | `0.9580` | `0.9509` / `0.9606` |

- **Real-token Selective Thinking (`flagship_13`, `qwen3-235b-a22b-2507` vs `thinking-2507`):** val-tuned `λ = 0.56489` achieves **`0.5284`** (`102.47%` of always-think-on `0.5157`), saving **`86.7%` USD** (`$0.00101` vs `$0.00759`) and **`61.2%` completion tokens** (`1,251.4` vs `3,226.0`, `97.6%` think-off).
- **AutoBench 2026 (5-fold CV, fold-local median):** Frozen `hard_auc = 0.6816`, GPU FT `0.6702` (both beat raw prompt length `0.6507`).
- **Domain6 (`7,666` rows, 6 operational domains):** Frozen `0.9329` acc (`0.9287` macro-F1), GPU FT `0.9155` acc (`0.9058` macro-F1).
- **CodeRouterBench `ood176` (5-fold nested CV on the 176 real prompts):** GPU FT `AUACC = 0.6527` (`high_quality_98`: `67.05% @ $90.34`, `Δ = +2.85 pp`, 95% CI `[-2.29, +7.95] pp` vs `gpt-5.4` `64.20% @ $18.27`).

### Live Rust `ort` Numerical Parity (`sovrouter_granite_v5_fp32.onnx`)

| Artifact | Match | `max_emb_err` | `max_pred_q_err` | `max_pred_cost_err` | Rust `ort` p50 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `router_flagship_13_v5_ft.json` | `32/32` | `5.30e-7` | `3.87e-6` | `1.68e-7` | `32.00 ms` |
| `router_local_8b_v5_ft.json` | `32/32` | `5.18e-7` | `3.42e-6` | `1.01e-8` | `8.49 ms` |
| `router_r2_openweight_budget_v5_ft.json` | `32/32` | `5.25e-7` | `2.77e-6` | `6.52e-9` | `17.36 ms` |
| `router_wmo_routerbench_9_v5_ft.json` | `32/32` | `5.59e-7` | `3.23e-6` | `2.39e-8` | `25.22 ms` |
| `domain_6class_v5_ft.json` | `32/32` | — | `1.47e-6` (`prob`) | — | — |

### Why FP32 ONNX Is the Production Default

Post-training dynamic INT8 quantization (`reduce_range=True`, `107.51 MB`) degraded `sovrouter_granite_v5` embeddings to **`mean cosine = 0.62146`** vs FP32 (`428.03 MB`, PyTorch↔ONNX `max|Δ| = 1.59e-5`). Huge `.onnx` model binaries are hosted on Hugging Face rather than committed to git.

## Quickstart

```bash
git clone https://github.com/ykbytes/sovrouter.git
cd sovrouter

# 1. Verify Rust build & unit/E2E tests (14/14 passing)
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release

# 2. Verify Python hygiene & SPDX license compliance
pytest tests/test_hygiene.py -v
python3 scripts/check_licenses.py .

# 3. Download FP32 ONNX & router heads from Hugging Face
hf download tokens/sovrouter --local-dir models_v5

# 4. Prove bit-tight live Rust <-> Python ort parity
./target/release/sovrouter-cli parity \
  --onnx-model models_v5/sovrouter_granite_v5_fp32.onnx \
  --tokenizer models_v5/tokenizer.json \
  --router-artifact models_v5/router_local_8b_v5_ft.json \
  --domain-artifact models_v5/domain_6class_v5_ft.json \
  --tol 0.0001 --threads 4

# 5. Run the unified OpenAI-compatible proxy
./target/release/sovrouter-cli serve --config examples/proxy_config_openweight_vllm.json
```

## Honest Limitations

- **Multi-task fine-tuning showed mild negative transfer** vs frozen `granite-embedding-107m-multilingual` embeddings on 3 of 4 routing pools and `Domain6`, while tying `local_8b` Ensemble (`0.6982`). Both numbers are reported above without cherry-picking.
- **`CodeRouterBench` ID splits omit `"prompt"` upstream**, so evaluation uses honest 5-fold nested CV on `ood176_tasks.jsonl` (`n = 176`). Achieving `+2.85 pp` over `gpt-5.4` costs ~5x more (`$90.34` vs `$18.27`) due to routing harder prompts to `claude-opus-4-6`.
- **INT8 PTQ is unsafe on Granite-107M** (`cosine = 0.62146`) — deploy FP32 ONNX unless running QAT.
- **License:** Apache-2.0 (`LICENSE`).
