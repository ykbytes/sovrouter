# Running SovRouter v6 + MCPShield v4 on a Laptop Behind OpenCode

Yes — **both SovRouter v6 and MCPShield v4 run locally on CPU on a normal developer laptop** behind OpenCode with zero GPU required, using the unified zero-unsafe Rust proxy (`sovrouter-proxy`) and the dual V2/V1 OpenCode plugin (`sovrouter-mcpshield.js`).

## 1. Minimum Requirements & Measured Laptop Latency

| Mode | Measured / Min RAM | Disk (Models + Binaries) | CPU | Typical Short Prompt | Mixed/Long p50 (64 fixtures) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Full (`SovRouter v6` + `MCPShield v4` ONNX)** | **`1.4 GB` measured RSS** (`2.5 GB` min free) | **~1.1 GB** (`445 MB` v6 + `585 MB` v4 + `32 MB` bin) | 4+ x86-64/ARM64 threads | **`~28–30 ms`** (`6.85 ms` route + `21.5–23.0 ms` shield) | **`~78 ms`** (`26.01 ms` router + `51.59 ms` guard) |
| **Low-RAM (`SovRouter v6` + L1–L3a Rules only)** | **~0.8 GB** (`1.5 GB` min free) | **~480 MB** | 2+ threads | **`~7 ms`** | **`~26 ms`** |

*Measured live on an AMD Ryzen 5 5600H laptop (12 threads, 38 GB RAM, `SOVROUTER_ORT_THREADS=4`, FP32 ONNX, `64/64` parity passing on both models; cold startup `6.76 s` with SHA-256 verification and 2-row spot parity).*

### Live End-to-End OpenCode Results (`opencode v2.6.4` + `sovrouter/auto`)
- **`/v1/route` (12 diverse coding/ITOps prompts):** `min 7.1 ms`, **`p50 8.0 ms`**, `max 221.0 ms` (4.5 KB log dump).
- **`/v1/shield` (9 clean + attack cases):** `min 14.3 ms`, **`p50 20.2 ms`**, `max 28.6 ms` — blocked `5/5` attacks (direct override, RAG IPI, MCP exfil, Unicode tag smuggling, secret path) and allowed `clean_hi`, `clean_notinject`, `clean_code` (`clean_devops` flagged `review` at `0.558`).
- **`opencode run --standalone -m sovrouter/auto` (via `nvidia/nemotron-3.5-lightning:free`):**
  - Chat (`17 * 23` + Rust proxy summary): **`14.7 s` wall-clock** (`391` correct).
  - Tool-calling (`Read LICENSE`): **`27.0 s` wall-clock** (2 LLM turns + tool execution, returned `"Apache License"` verbatim).
  - Direct SSE streaming: **`301 ms` TTFT** (`6.18 ms` route time, `217` chunks).
- **Important laptop default (`guard_enforce: false`, `shield_scan_system_role: false`):** OpenCode sends trusted coding-agent `system` prompts and built-in `bash`/`edit`/`read` tool descriptions that trigger false positives on untrusted-input neural guards (and even `"Reply with exactly: SOVROUTER_OK"` triggered `L3b`). The laptop config keeps **L1 (Unicode tags/BiDi), L2 (MCP rug-pull pinning), and L3a (secret/exfil rules) strictly enforced (HTTP 403)** while logging `L3b` neural verdicts in headers/metrics without breaking coding loops. Set `SOVROUTER_GUARD_ENFORCE=1` and `SOVROUTER_SHIELD_SCAN_SYSTEM=1` for strict untrusted-input gateway mode.
Compared with typical cloud LLM TTFT (`500–3,000 ms`), the `~26–78 ms` local CPU overhead is barely noticeable in interactive coding loops.

---

## 2. Quick Install & Run (3 Commands)

```bash
# 1. Install models, preset config, and OpenCode plugin (pass --wire-opencode to merge provider)
./scripts/laptop/install-laptop.sh --preset hybrid --guard v4 --wire-opencode

# 2. Add your API keys (optional if using --preset free!)
$EDITOR ~/.config/sovrouter/env
#   OPENROUTER_API_KEY=sk-or-...
#   OPENCODE_API_KEY=...

# 3. Start the loopback proxy (127.0.0.1:8787) and verify
./scripts/laptop/run-laptop.sh --daemon
./scripts/laptop/run-laptop.sh --check
```

Then in OpenCode, pick model **`sovrouter/auto`** (or pin a specific model like `sovrouter/anthropic/claude-sonnet-5`). Stop anytime with `./scripts/laptop/stop-laptop.sh`.

### Useful Flags
- `--preset free` — enables only `$0/$0` OpenCode & OpenRouter models (`deepseek-v4.1-flash-free`, `big-pickle`, `mimo-v2.6-flash-free`, `nemotron-3.5-lightning:free`, `z-ai/glm-5.3:free`, etc.).
- `--no-guard` — low-RAM / fastest mode (skips `mmBERT-small` neural guard, keeps deterministic L1 Unicode, L2 MCP tool pinning, L3a secret/injection rules, and L4 egress checks).
- `--lambda 0.05` — push router toward cheaper models; `--lambda 0.005` — favor top quality.
- `--pool flagship_13 | local_8b | r2_openweight_budget | wmo_routerbench_9` — switch the loaded CARROT v6 routing head.

---

## 3. Supported OpenRouter & OpenCode Models

Config: [`examples/proxy_config_laptop_openrouter_opencode.json`](../examples/proxy_config_laptop_openrouter_opencode.json) (prices verified against live OpenRouter & OpenCode Zen catalogs).

### OpenRouter (`https://openrouter.ai/api/v1`, `OPENROUTER_API_KEY`)
- **Direct trained `wmo_routerbench_9` head matches** (via `artifact_model_id` — zero retraining!):
  `anthropic/claude-opus-4.8` (`opus-4-8`), `anthropic/claude-sonnet-5` (`sonnet-5`), `anthropic/claude-haiku-4.5` (`haiku-4-5`), `openai/gpt-5.5` (`gpt-5.5`), `openai/gpt-5.4-mini` (`gpt-5.4-mini`), `deepseek/deepseek-v4-pro` (`deepseek-v4-pro`), `moonshotai/kimi-k2.6` (`kimi-k2.6`), `z-ai/glm-5.2` (`glm-5.2`).
- **Additional value & free models** (routed via live tariffs + `probe_quality`):
  `anthropic/claude-haiku-5.5`, `deepseek/deepseek-v4.1-flash`, `z-ai/glm-5.3-flash`, `qwen/qwen3-coder-next`, `nvidia/nemotron-3.5-lightning:free`, `z-ai/glm-5.3:free`.

### OpenCode Zen (`https://opencode.ai/inference/openai/v1`, `OPENCODE_API_KEY` or anonymous for `*-free`)
- **Free OpenAI-compatible models:**
  `opencode/deepseek-v4.1-flash-free`, `opencode/big-pickle`, `opencode/mimo-v2.6-flash-free`, `opencode/nemotron-3.5-lightning-free`, `opencode/hy4-flash-free`, `opencode/crux-alpha-free`.
- **Paid OpenAI-compatible models:**
  `opencode/deepseek-v4.1-flash`, `opencode/deepseek-v4-pro` (direct `wmo_routerbench_9` head match), `opencode/glm-5.3-flash`, `opencode/glm-5.3`, `opencode/minimax-m3.1-flash`, `opencode/mistral-large-4`.

> **Note:** OpenCode Zen models served over Anthropic `messages`, OpenAI `responses`, or Gemini `interactions` APIs are accessed through **OpenRouter** above, which exposes them uniformly over `/chat/completions`.

---

## 4. How the OpenCode Plugin Works

Plugin: [`integrations/opencode/sovrouter-mcpshield.js`](../integrations/opencode/sovrouter-mcpshield.js) (installed to `~/.config/opencode/plugins/sovrouter-mcpshield.js`).

- **Dual API support:** Exports both the **OpenCode V2** `setup(ctx)` lifecycle (`ctx.tool.hook("execute.before" / "execute.after")` and `ctx.catalog.hook("transform")`, feature-detected safely) and the **OpenCode V1** server hooks (`"chat.headers"`, `"tool.execute.before"`, `"tool.execute.after"`).
- **Pre-tool check:** Scans serialized tool arguments via `POST /v1/shield` (`L1`–`L4` + `Guard v4` ONNX) and blocks dangerous/poisoned calls.
- **Post-tool check:** Scans tool outputs (fetched web pages, MCP responses, file reads) before they re-enter the LLM context; blocks injected outputs and prefixes borderline `review` findings with an untrusted-data notice.
- **Proxy handles LLM routing:** All `/v1/chat/completions` traffic sent to `sovrouter/auto` automatically gets `CARROT-Ridge + Residual MLP` routing, Drain3 log compaction, prompt/schema shielding, circuit breaking, and SSRF protection.

---

## 5. Do We Need Retraining?

- **No retraining needed to use today:**
  - Models matching `wmo_routerbench_9` (`opus-4-8`, `sonnet-5`, `haiku-4-5`, `gpt-5.4-mini`, `gpt-5.5`, `deepseek-v4-pro`, `kimi-k2.6`, `glm-5.2`) use the **full prompt-adaptive v6 neural head immediately** via `artifact_model_id` — including live price edits.
  - `MCPShield v4` requires **zero retraining** and already passes **`64/64` parity** directly inside `sovrouter-proxy`.
- **When you DO want probes / head retraining:**
  - Brand-new models **not** in the trained artifact (`deepseek-v4.1-flash-free`, `big-pickle`, `mimo-v2.6-flash-free`, `glm-5.3`, `claude-haiku-5.5`, `mistral-large-4`, etc.) currently route via `probe_quality` + live per-token price + circuit health rather than prompt-specific quality prediction.
  - To give them true prompt-adaptive quality/cost routing: run `sovrouter-cli probe` (or collect 300–500 outcome probes per model on your own coding/ITOps prompts) and refit **only** the lightweight Ridge/MLP head on top of **frozen Granite-107M embeddings** — that takes seconds on CPU (no GPU required, and no backbone retraining).

---

## 6. Path-Doubling Fix Included

`sovrouter-proxy` now uses `join_upstream_url(base, path)` so upstream bases that already end with `/v1` (`https://openrouter.ai/api/v1`, `https://opencode.ai/inference/openai/v1`) map cleanly to `.../v1/chat/completions` instead of `.../v1/v1/chat/completions`.
