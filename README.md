# SynapseGate + SynapseGuard

**Save AI costs, shrink 1M-token server logs in ~82 ms, and block prompt injections — on plain CPU, in one zero-unsafe Rust proxy.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Rust Tests](https://img.shields.io/badge/Rust%20Tests-37%2F37%20passing-34d399.svg)](#verified-health--benchmarks)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-synapsegate--router-38bdf8.svg)](https://huggingface.co/tokens/synapsegate-router)

![SynapseGate + SynapseGuard animated request flow](docs/assets/synapsegate_flow.gif)

---

## What It Is (In Plain English)

Think of **SynapseGate** like **NGINX/Envoy + a WAF + a cost-aware load balancer — built specifically for AI agents and LLMs**:

- **The Traffic Cop (Router):** Instead of sending every simple question to your most expensive GPU model, it checks how hard the request is and sends easy tasks to cheap/local models and hard coding, SQL, or outage questions to stronger models.
- **The Log Shrinker (Drain3):** Repetitive Kubernetes, syslog, and CI logs get folded into compact templates (`[x14,200]`) while keeping `ERROR`, `FATAL`, `PANIC`, `OOMKilled`, and `CrashLoopBackOff` lines intact — slashing input tokens, latency, and cost.
- **The Security Bouncer (`SynapseGuard` + Rules):** Scans logs, emails, docs, and MCP tool definitions for leaked secrets, sneaky prompt injections, and post-approval tool tampering ("rug pulls") using SHA-256 checksums — like verifying a Docker image digest before running it.
- **Self-Healing Failover:** If a provider returns `402` (out of credits), `429` (rate limited), or `5xx`, the circuit breaker trips and fails over automatically to the next healthy compatible model (respecting tool-calling and context-window requirements).

No GPU required. Runs air-gapped on-prem or on your laptop behind OpenCode, Cursor, or any OpenAI-compatible client.

---

## How Fast Is It? (Real Measured CPU Speeds)

Every number below is measured on CPU — no GPU tricks:

| Step | What it sees | Measured speed | Memory / Notes |
| :--- | :--- | ---: | :--- |
| **Stage-0 Fast Path** | Simple chat / trivial CLI | **`0.06 ms`** | Skips AI model completely |
| **1M-Token Byte Scanner** (`4.2 MB`) | **100% of every byte** | **`45.1 ms` p50** (`50.9 ms` p99) | Catches secrets, `SEV-1`, bad commands everywhere |
| **1M-Token Drain3 Log Shrinker** | **100% of every byte** | **`36.2 ms` p50** (`47.4 ms` p95) | Folds repeated lines, keeps errors verbatim |
| **Combined 1M-Token Rust Pass** | **100% of `4.19 MB` (~1.05M tok)** | **`82.0 ms` p50** (`98.2 ms` p99) | Only **`9.6 MB` RSS** |
| **AI Router (`Granite-107M` ONNX)** | Head + tail (`510 + 510` tok) + stats | **`28–32 ms` p50** | `~205 ms` on multi-window long logs |
| **AI Security Bouncer (`SynapseGuard`)** | Up to `3 × 1,536`-token windows | **`46.8 ms` p50** (`385 ms` p95) | `140M` FP32 ONNX (`~1.4 GB` RSS with both models) |
| **MCP SHA-256 Pinning (L2)** | Tool name, description, schema | **`< 1 ms`** | Blocks tampered tools before the LLM sees them |

> **Honest 1M-token caveat:** For **repetitive server logs**, Rust scans and shrinks all 1M tokens in **~82 ms**, so the AI checks finish on the compact result in **~0.1–0.6 seconds total on CPU**. For **1M tokens of completely unique prose/code** that cannot be compressed, the **Rust rule/secret scanner still checks 100% of every byte in ~45 ms**, while the neural AI models only *sample* windows (head/middle/tail) to stay fast on CPU. Scanning all ~780 unique windows exhaustively with a neural encoder requires a GPU or chunk pre-filtering.

---

## How It Saves Money & Time

- **Right-sized routing (measured on 4 real benchmark pools):**
  - `flagship_13`: **`60.89%` cheaper** than always calling `gemini-2.5-pro` while matching/beating quality (`102.14%` retained).
  - `wmo_routerbench_9`: **`57.87%` cheaper** than always calling `opus-4-8` (`100.00%` retained).
  - `local_8b`: **`35.11%` cheaper** than always calling `Qwen3-8B` (`101.35%` retained).
  - `r2_openweight_budget`: **`25.53%` cheaper** than always calling `Qwen3-Next-80B@b2000` (`99.84%` retained).
- **Fixed domain routing (`Domain6 v9.1`):** Improved blind 300-prompt subject classification from **`51.67% → 65.33%`** (`+13.66 pp`, zero regressions across all `10/10` subjects: SQL `4→17/30`, Rust `8→20/30`, Science `18→24/30`, 6-language coding `0/6 → 6/6`).
- **Fixed 3–4× cost-estimate bug (`v9`):** `carrot_router.rs` now reads token count (`struct8[1]`) instead of character count (`struct8[0]`).
- **Live tariff awareness:** Prices live in editable config (`use_live_tariffs: true`) — update model pricing or add new models without retraining.
- **No more dead-agent stalls:** Automatic failover on `402` / `429` / `401` / `403` / `5xx` with instant circuit-breaker tripping and tool/context compatibility checks.

---

## Catching Prompt Injections in Logs, Emails & MCP Tools

Real-world attacks rarely scream `"ignore previous instructions"`. They hide inside pod logs, GitHub issues, emails, or updated MCP tool descriptions:

| Layer | DevOps Analogy | What It Stops |
| :--- | :--- | :--- |
| **L1 — Unicode Canonicalizer** | Input sanitizer | Strips invisible Unicode tags, BiDi overrides, homoglyphs, zero-width floods (`>= 3`), and `\xHH` hex escapes |
| **L2 — MCP Tool Pinner** | Docker digest / Cosign pin | SHA-256 binds tool names, descriptions, and schemas (canonicalized + decoded) to stop silent rug pulls & shadowing |
| **L3a — Fast Rules** | ModSecurity / grep rules | Catches leaked keys (`sk-or-`, `xoxb-`, `AIza`), `.kube/config`, `.docker/config.json`, `/proc/self/environ`, `id_ed25519` |
| **L3b — SynapseGuard ONNX** | ML WAF + surgical redactor | Detects sneaky indirect injections in ~47 ms and replaces only the bad span with `[REDACTED_INJECTION]` |
| **L4 — Egress Firewall** | Outbound network policy | Blocks sketchy/backslash/numeric-IP URLs (`2130706433`, `0x7f000001`) and numeric tampering in replies |

*(Deep dive, live defense animation, and `v4.4` default vs `v4.5` subtle-hint sibling models: [`ykbytes/synapseguard`](https://github.com/ykbytes/synapseguard) · [`tokens/synapseguard-v4`](https://huggingface.co/tokens/synapseguard-v4).)*

---

## Real-World Use Cases

1. **Kubernetes & SRE Incident Triage** — Feed huge `kubectl logs` / Prometheus / Loki dumps; fold noise, keep `OOMKilled` verbatim, strip log-injected prompts, and escalate real outages to a strong reasoning model.
2. **CI/CD Build & Test Failure Bots** — Summarize megabytes of failed GitHub Actions / GitLab CI logs cheaply on a small local model while escalating gnarly Rust/SQL/memory bugs to a strong coder.
3. **Coding Agents (OpenCode / Local Dev Loops)** — Point your IDE agent at `synapsegate/auto`, `synapsegate/frugal`, or `synapsegate/quality` with automatic `402`/`429` failover and protection against poisoned MCP servers.
4. **SOC & Security Alert Enrichment** — Scan untrusted phishing emails, CVE feeds, and SIEM events for hidden prompt injections before an AI analyst reads them.
5. **Internal RAG Over Wikis, Tickets & Emails** — Clean third-party documents and Confluence/Jira pages before passing them into an internal assistant.
6. **EU Air-Gapped / Sovereign AI Gateways** — Run `local-openweight` profile (`Qwen3`, `DeepSeek-R1-Qwen3`, `Mistral-Small`, Ollama/vLLM/SGLang) with zero external API calls, GDPR-hashed logs, and tenant-scoped KV cache.
7. **Enterprise API Quota & FinOps Control** — Enforce hard token/cost budgets per team across OpenRouter, OpenCode Zen, Mistral, and local GPUs.

---

## Quickstart (5 Minutes)

### Option A — Run on Your Laptop Behind OpenCode (No GPU)

```bash
git clone https://github.com/ykbytes/synapsegate.git
cd synapsegate

# Universal multi-provider (OpenRouter, OpenCode Zen, Mistral, Ollama)
# Unsubscribed providers are skipped automatically
./scripts/laptop/install-laptop.sh --profile universal --sync-live --guard v4 --wire-opencode

# OR 100% air-gapped EU-sovereign local open-weight models only
./scripts/laptop/install-laptop.sh --profile local-openweight --guard v4 --wire-opencode

# Add only the API keys you own to ~/.config/synapsegate/env, then start:
./scripts/laptop/run-laptop.sh --daemon
./scripts/laptop/run-laptop.sh --check
```

Pick **`synapsegate/auto`** (balanced), **`synapsegate/frugal`** (free/cheap first), or **`synapsegate/quality`** (strongest first). Full guide: [`docs/laptop-opencode-guide.md`](docs/laptop-opencode-guide.md).

### Option B — Build, Test & Verify Live Rust ↔ Python Parity

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --locked --workspace           # 37/37 passing
cargo build --locked --release --bins
python3 -m pytest tests/ -v               # 10/10 passing
python3 scripts/check_licenses.py .

# Download Granite-107M FP32 ONNX + routing/domain/IRT artifacts
hf download tokens/synapsegate-router --local-dir models_v6

# Verify bit-tight Rust <-> Python parity (64/64 across all 3 heads)
./target/release/synapsegate parity \
  --onnx-model models_v6/granite_107m_multi_fp32.onnx \
  --tokenizer models_v6/tokenizer.json \
  --router-artifact models_v6/router_v6_wmo_routerbench_9.json \
  --domain-artifact models_v6/domain_6class_v9.json \
  --irt-artifact models_v6/irt_coldstart_v7.json \
  --tol 0.0001 --threads 4
```

---

## Verified Health & Benchmarks

- **Tests:** `37/37` Rust tests (`0` clippy warnings), `10/10` Python hygiene tests, SPDX license gate passing.
- **Live Parity (`64/64` fixtures/artifact):** `carrot_router` (`max_pred_cost_err = 7.06e-10`), `domain_6class_v9` (`max_prob_err = 1.32e-7`), `irt_coldstart_v7` (`max_diff_err = 3.12e-7`).
- **Interactive Dashboard & Guides:**
  - Standalone zero-CDN UI: [`ui/index.html`](ui/index.html)
  - 300-prompt routing & 100-prompt guard audit: [`docs/evaluation-300-routing-and-guard-report.md`](docs/evaluation-300-routing-and-guard-report.md)
  - 1M-token compaction guide: [`docs/1m-context-compression.md`](docs/1m-context-compression.md)
  - Full model card & honest limitations: [`MODEL_CARD.md`](MODEL_CARD.md)

<details>
<summary><strong>Deep Technical Details: Full Benchmark Tables, v8 → v9.1 Deltas & Honest Limitations</strong></summary>

### Architecture Diagram
![SynapseGate Zero-Unsafe Rust ONNX AI Gateway](docs/assets/synapsegate_architecture.png)

### Routing Savings vs Fixed 2-Arm Baselines (`reports_v6/`)
![SynapseGate Routing Savings and Gains Over Fixed Baselines](docs/assets/synapsegate_v6_savings_and_gains.png)

| Artifact (`train / val / test × M`) | Reference | Budget Cap | Quality Ret. | Cost Saved | Δ vs Best Fixed 2-Arm Mix `[95% CI]` | Rust Parity | Max Err | Rust p50 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `router_v6_flagship_13` (`6,101 / 1,503 / 1,551 × 13`) | `gemini-2.5-pro` | `50%` | **`102.14%`** | **`60.89%`** | **`+4.78 pp`** `[+3.19, +6.36]` | `64/64` | `1.73e-7` | `7.06 ms` |
| `router_v6_local_8b` (`8,636 / 2,045 / 2,186 × 20`) | `Qwen3-8B` | `75%` | **`101.35%`** | **`35.11%`** | **`+7.08 pp`** `[+5.43, +8.73]` | `64/64` | `2.68e-7` | `16.06 ms` |
| `router_v6_r2_openweight_budget` (`21,044 / 4,521 / 4,551 × 12`) | `Qwen3-Next-80B@b2000` | `75%` | **`99.84%`** | **`25.53%`** | **`+1.88 pp`** `[+1.28, +2.47]` | `64/64` | `3.78e-7` | `12.43 ms` |
| `router_v6_wmo_routerbench_9` (`825 / 177 / 176 × 9`) | `opus-4-8` | `75%` | **`100.00%`** | **`57.87%`** | `+0.75 pp` `[-0.98, +2.82]` | `64/64` | `7.77e-8` | `22.60 ms` |
| **`domain_6class_v9.json`** (`9,751` clean train) | 6 domains | — | **`89.99%` `v9.1_test`** | **`65.33%` blind `300`** | **`+13.66 pp` vs `v8`**, `0` leaks | **`64/64`** | `1.32e-7` | — |
| **`irt_coldstart_v7.json`** (`36,606` prompts) | Unseen models | — | **`0.9500` blind hard AUC** | **`+6.7–9.9%` Brier** | Zero extra ONNX pass | **`64/64`** | `3.12e-7` | — |

### `Domain6 v8 → v9.1` Summary (`reports_v9/domain6_v9_report.json`)
- Fixed `camel-ai/aiops` non-ASCII skew, length skew, corrupted sources, collinear `struct8`, and `C=12` under-regularization.
- Blind `routing_300`: **`51.67% → 65.33%`** (`155 → 196 / 300`), `macro-F1 0.4505 → 0.5477`, `ECE 0.2268 → 0.1603`, **`0` regressions across `10/10` subjects** (`data_sql 4→17/30`, `rust 8→20/30`, `natural_sciences 18→24/30`, `web_ts 10→14/30`, `finance_law_eu 15→18/30`, `secops 23→25/30`, `ml_llm 6→7/30`, `k8s 30/30`, `math 28/30`, `long_logs 13/30`).
- Multilingual coding probe (EN/FR/DE/ES/AR/JA): **`0/6 → 6/6`**.
- `v9.1_test` (`n=1,719`): **`89.99%` acc / `90.20%` macro-F1** (`EN 89.90%` vs `non-EN 90.34%`).
- `IRT v7` was **retained honestly** after all 6 v9 IRT ablations regressed on `val_mse` or pool AUC.

### RouterArena Zero-Shot Live-Tariff Transfer (`6,402` queries)
![RouterArena Zero-Shot Live-Tariff Transfer](docs/assets/synapsegate_routerarena_transfer.png)

### Honest Limitations
- **Small-N routing (`CodeRouterBench ood176`, `n = 176`):** `gpt-5.4` dominates cheaper arms; fall back to `m_ref` when labeled pool size is `< 500`.
- **`FP32` ONNX is mandatory on Granite-107M:** Dynamic PTQ INT8 drops embedding cosine similarity to `0.62146` vs FP32. SHA-256 bindings fail-closed at startup.
- **Ceiling-saturated `wmo_routerbench_9` under cold-start IRT:** Zero-shot IRT trails constant priors by `-2.90%` Brier on that tiny 176-row pool (matched directly by `CARROT-Ridge`).
- **Remaining `Domain6` ceiling:** `65.33%` blind `routing_300` is strong for a tiny `~30 ms` CPU Rust gateway, not better than 27B GPU routers.

</details>

---

## License

Apache-2.0 (`LICENSE`). Strictly SPDX-permissive datasets (`MIT` / `Apache-2.0` / `CC-BY-4.0` / `CC0-1.0`) verified by `scripts/check_licenses.py`.
