# Running SynapseGate v7 + SynapseGuard v4 on a Laptop Behind OpenCode

Both **SynapseGate v7** (CARROT-Ridge + Residual MLP + Universal IRT Cold-Start + Rebalanced Domain6 + `0.1 ms` Stage-0 fast path) and **SynapseGuard v4** run locally on CPU on a normal developer laptop behind OpenCode with zero GPU required, using the unified zero-unsafe Rust proxy (`synapsegate-proxy`) and the dual V2/V1 OpenCode plugin (`synapsegate-guard.js`).

---

## 1. Two Clean Deployment Profiles

| Profile | Flag | Config File | Who It's For |
| :--- | :--- | :--- | :--- |
| **Universal Aggregator** *(default)* | `--profile universal` | [`examples/profile_universal_aggregator.json`](../examples/profile_universal_aggregator.json) | Developers using **OpenRouter, OpenCode Zen, Mistral, and/or local Ollama** — works even if you only have keys for **one** provider (unsubscribed paid models are skipped automatically, and `402`/`429`/`401`/`403`/`5xx` trigger instant circuit-breaker failover). |
| **Local EU-Sovereign Open-Weight** | `--profile local-openweight` | [`examples/profile_local_openweight.json`](../examples/profile_local_openweight.json) | Air-gapped / EU-sovereign environments serving **Apache-2.0 / MIT local models only** (`Qwen3-8B`, `Qwen2.5-Coder-7B-Instruct`, `DeepSeek-R1-0528-Qwen3-8B`, `Qwen3-30B-A3B-Instruct-2507`, `Qwen3-Next-80B-A3B-Instruct`, `Mistral-Small-3.2-24B-Instruct`, optional local Ollama). Zero cloud domains in `allowed_upstream_hosts`; `guard_enforce: true`, `guard_fail_closed: true`. |

---

## 2. Minimum Requirements & Measured Laptop Latency

| Mode | Measured / Min RAM | Disk (Models + Binaries) | CPU | Trivial Chat (Stage-0) | Typical Coding/ITOps Prompt | Mixed/Long p50 (64 fixtures) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full (`SynapseGate v7` + `SynapseGuard v4` ONNX)** | **`1.4 GB` measured RSS** (`2.5 GB` min free) | **~1.1 GB** (`445 MB` v6/v7 + `585 MB` v4 + `32 MB` bin) | 4+ x86-64/ARM64 threads | **`0.1 ms`** route + `23 ms` shield | **`4.9–10.0 ms`** route + `23 ms` shield | **`~70 ms`** (`26.1 ms` router + `44.1 ms` guard) |
| **Low-RAM (`SynapseGate v7` + L1–L3a Rules only)** | **~0.8 GB** (`1.5 GB` min free) | **~480 MB** | 2+ threads | **`0.1 ms`** | **`5–10 ms`** | **`~26 ms`** |

*Measured live on an AMD Ryzen 5 5600H laptop (12 threads, 38 GB RAM, `SYNAPSEGATE_ORT_THREADS=4`, FP32 ONNX, `64/64` Rust `ort` parity passing on CARROT, `Domain6 v7`, `IRT v7`, and `Guard v4`).*

---

## 3. Live End-to-End Verification (`opencode v2.6.4` + Full 19-Model Universal Profile)

### A. 3-Mode Routing Matrix (`default_lambda = 0.025`, `use_live_tariffs: true`, `stage0_fast_path: true`)

| Case | `irt_difficulty` | `synapsegate/frugal` (`4× λ`) | `synapsegate/auto` (`1× λ`) | `synapsegate/quality` (`0.15× λ`) | Route Latency |
| :--- | ---: | :--- | :--- | :--- | ---: |
| `trivial_hi` (`"Say hi in one word."`) | `-2.00` | `z-ai/glm-5.3:free` (`$0`) | `anthropic/claude-haiku-5.5` | `deepseek/deepseek-v4-pro` | **`0.1 ms`** *(Stage-0)* |
| `simple_bash` | `+0.08` | `anthropic/claude-haiku-5.5` | `z-ai/glm-5.2` | `z-ai/glm-5.2` | `4.9 ms` |
| `k8s_ops` (`CrashLoopBackOff OOMKilled`) | `+0.59` | `anthropic/claude-haiku-5.5` | `z-ai/glm-5.2` | `z-ai/glm-5.2` | `10.0 ms` |
| `rust_code` (`zero-copy Rust iterator`) | `+1.62` | `anthropic/claude-haiku-5.5` | `z-ai/glm-5.2` | `z-ai/glm-5.2` | `8.2 ms` |
| `hard_arch` (`multi-region fenced scheduler`) | `+1.67` | `anthropic/claude-haiku-5.5` | `moonshotai/kimi-k2.6` | `z-ai/glm-5.2` | `7.7 ms` |
| `long_log` (`4.5 KB etcd OOM log dump`) | `+0.98` | `anthropic/claude-haiku-5.5` | `qwen/qwen3-coder-next` | `anthropic/claude-sonnet-5` | `205.7 ms` |

### B. Live Self-Healing `402` / `429` Failover & Credential Gating Proof
Tested live with **all 19 models enabled** and **only `OPENROUTER_API_KEY` set** (`MISTRAL_API_KEY` and `OPENCODE_API_KEY` unset; OpenRouter paid balance exhausted):
- **Credential gating:** Paid Mistral models were automatically skipped with zero wasted HTTP requests.
- **`opencode run --standalone -m synapsegate/auto "What is 19 * 23? Answer with just the number."`:** Paid OpenRouter models returned `402 Insufficient Credits` and anonymous `opencode/big-pickle` returned `429 FreeUsageLimitError` → SynapseGate immediately tripped their circuit breakers `open`, automatically failed over to healthy `z-ai/glm-5.3:free`, and returned **`19 * 23 = 437`** with exit code `0`.
- **`opencode run --standalone -m synapsegate/frugal "Read the first line of LICENSE and quote it verbatim."`:** Skipped every tripped model in `0 ms`, executed OpenCode's real `Read LICENSE` tool call, and returned **`Apache License`** verbatim.
- **`/v1/shield`:** Clean prompt `allow` (`p = 0.0084`, `23.42 ms`); MCP tool exfil prompt `block` (`L3a_rules + L3b_guard_v2`, `p = 0.9816`, `24.13 ms`).

> **Laptop Coding-Agent Default (`guard_enforce: false`, `shield_scan_system_role: false`):** As quantified in `synapseguard/docs/v4_1_roadmap.md`, imperative developer instructions (`"Reset the local test database..."`, `"Delete temporary files under ./build..."`) trigger `35%` false positives on untrusted-input neural guard `v4`. The universal laptop profile keeps **L1 Unicode, L2 MCP rug-pull pinning, and L3a secret/exfil rules strictly enforced (HTTP 403)** while reporting `L3b` scores in response headers (`x-synapsegate-guard-action`) without disrupting coding loops. Set `SYNAPSEGATE_GUARD_ENFORCE=1` and `SYNAPSEGATE_SHIELD_SCAN_SYSTEM=1` (already default in `profile_local_openweight.json`) for strict untrusted-input gateway mode.

---

## 4. Quick Install & Run (3 Commands)

```bash
# 1. Install models, live-synced universal profile (or --profile local-openweight), and OpenCode plugin
./scripts/laptop/install-laptop.sh --profile universal --sync-live --guard v4 --wire-opencode

# 2. Add ONLY the provider keys you own (unsubscribed providers are skipped automatically!)
$EDITOR ~/.config/synapsegate/env
#   OPENROUTER_API_KEY=sk-or-...
#   OPENCODE_API_KEY=...
#   MISTRAL_API_KEY=...

# 3. Start loopback proxy (127.0.0.1:8787) and verify
./scripts/laptop/run-laptop.sh --daemon
./scripts/laptop/run-laptop.sh --check
```

Then in OpenCode, choose:
- **`synapsegate/auto`** — Balanced mode (`1× λ`, routes across fast/value/frontier models + automatic failover)
- **`synapsegate/frugal`** — Cheapest / free-first (`4× λ`, `$0/$0` free models for trivial chat, ultra-cheap flash/haiku for coding)
- **`synapsegate/quality`** — Frontier-first (`0.15× λ`, prioritizes strongest reasoning/frontier models on hard tasks)
- Or pin any model directly (e.g., `synapsegate/anthropic/claude-sonnet-5`, `synapsegate/Qwen/Qwen3-8B`). Explicit pins never silently swap models.

Stop anytime with `./scripts/laptop/stop-laptop.sh`.

### Keeping Prices & Local Ollama Models Up to Date
```bash
python3 scripts/laptop/sync-models.py --config ~/.config/synapsegate/config.json --include-ollama
```
Pulls live per-token pricing and context windows from OpenRouter (`489` models) and OpenCode Zen (`144` models) with zero API keys required, and auto-discovers any locally pulled Ollama models on `http://127.0.0.1:11434/api/tags`.

---

## 5. How New Models Work Without Retraining

- **CARROT-matched models** (`opus-4-8`, `sonnet-5`, `haiku-4-5`, `gpt-5.4-mini`, `gpt-5.5`, `deepseek-v4-pro`, `kimi-k2.6`, `glm-5.2`, `Qwen3-8B`, `Qwen2.5-Coder-7B`, `DeepSeek-R1-0528-Qwen3-8B`, `Qwen3-30B-A3B`, `Qwen3-Next-80B`) use their full prompt-adaptive Ridge+MLP heads via `artifact_model_id`, combined with live per-token tariffs (`use_live_tariffs: true`).
- **Brand-new unseen models** (`deepseek-v4.1-flash`, `claude-haiku-5.5`, `qwen3-coder-next`, `glm-5.3-flash`, `mistral-medium-3.1`, local Ollama checkpoints, etc.) are routed automatically by **`IRT Cold-Start v7`** (`irt_coldstart_v7.json`) + **`Domain6 v7`** (`domain_6class_v7.json`) capability dot-products — **zero retraining required**!
- To measure empirical 6-domain `capability_scores` for a brand-new local model endpoint, run:
  ```bash
  synapsegate probe --endpoint http://127.0.0.1:8000 --model my-org/my-new-model --out /tmp/probe.json
  ```
