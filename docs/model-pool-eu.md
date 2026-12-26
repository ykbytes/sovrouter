# EU-Sovereign Open-Weight Model Pool (December 2026, Tiers 0–3)

SovRouter ships with a **live-syncable December 2026 open-weight catalog** at [`models/model_profiles_openweight_2026.json`](../models/model_profiles_openweight_2026.json) generated from OpenRouter's public `/api/v1/models` endpoint (zero user prompts sent) and a strict Apache-2.0 / MIT subset at [`models/model_profiles_eu_openrouter_v4.json`](../models/model_profiles_eu_openrouter_v4.json).

Because the Rust router decouples prompt scoring from model metadata (`RwLock<Option<ModelProfileRegistry>>`), **any new open-weight checkpoint** can be added live via `sync_openrouter_catalog.py`, `POST /admin/models/bulk`, or the browser Control Plane UI ([`ui/index.html`](../ui/index.html)) with zero retraining and zero restarts.

## 1. License Tiers (Fail-Closed in Rust)

| `license_tier` | Policy Meaning | Default `eu_license_ok` | Examples |
| :--- | :--- | :---: | :--- |
| **`permissive_eu`** | Unmodified OSI Apache-2.0 or MIT open weights | `true` | Mistral Small 4 (`mistral-small-2603`), Ministral 3 (`3b`/`8b`/`14b`), Qwen4-35B-A3B, Qwen3.8-27B, DeepSeek-V4.1-Flash, OpenAI `gpt-oss-20b`/`120b`, Z.ai GLM-5.3-Flash, IBM Granite 4.2-8B, Microsoft Phi-4 |
| **`review_required`** | Open weights with custom/MaaS/revenue/Gemma/OpenMDW terms | `false` *(opt-in via `--allow-review-eu`)* | Mistral 5 Flash/Nano (`Mistral-Ecosystem-OW-5`: MaaS or >$1B rev agreement), Mistral Large 4 (`Mistral-Ecosystem-OW`), Gemma 4 (`Apache-2.0+Gemma-Terms`), NVIDIA Nemotron 3.5 (`OpenMDW-1.1`), Kimi K3.2, MiniMax M3.1/M4, MiMo-V2.6, HY4.1, Step-5 |
| **`eu_blocked`** | Hard-blocked in `sovrouter-decision` even if `eu_license_ok=true` | `false` *(always blocked)* | Meta Llama 4 Scout/Maverick (EU multimodal restriction), Codestral (`MNPL`), proprietary APIs |

## 2. Reference December 2026 Tier Table

| Tier | Role | Models (`license_tier`) | Context | Notes |
| :--- | :--- | :--- | :---: | :--- |
| **0** | CPU / Nano | `mistralai/ministral-3b-2512` (`permissive_eu`), `ibm-granite/granite-4.2-8b` (`permissive_eu`, think), `microsoft/phi-4` (`permissive_eu`), `liquid/lfm-3-1.7b` (`review_required`) | 16K–262K | Fast edge / low-complexity triage |
| **1** | Fast Workhorse | `qwen/qwen4-35b-a3b` (3B active MoE, `permissive_eu`, think), `mistralai/ministral-8b-2512` / `14b-2512` (`permissive_eu`), `openai/gpt-oss-20b` (3.6B active, `permissive_eu`, think), `google/gemma-4-26b-a4b-it` (3.8B active, `review_required`), `nvidia/nemotron-3.5-lightning` (3B active, `review_required`) | 131K–1M | Primary throughput tier; `qwen4-35b-a3b` handles 1M ctx cheaply |
| **2** | Mid Engineering | `mistralai/mistral-small-2603` (Mistral Small 4, 6.5B active/119B MoE, `permissive_eu`, think), `qwen/qwen3.8-27b` (`permissive_eu`, think), `z-ai/glm-5.3-flash` (18B active/320B MoE, `permissive_eu`, think), `google/gemma-4-31b-it` (`review_required`), `mistralai/mistral-5-nano` (`review_required`) | 262K–1M | Strong coding, reasoning & strict-schema FP8+ default |
| **3** | Sovereign Frontier | `deepseek/deepseek-v4.1-flash-1214` (MIT, `permissive_eu`, think), `openai/gpt-oss-120b` (5.1B active/117B MoE, Apache-2.0, `permissive_eu`, think), `mistralai/mistral-5-flash` (24.1B active/422.1B, `review_required`), `mistralai/mistral-large-4-0` (`review_required`), `nvidia/nemotron-3.5-super-vl` (`review_required`), `nvidia/nemotron-3-ultra-550b-a55b` (`review_required`) | 131K–1M | SEV-1 outages, deep root-cause analysis, complex proofs |

## 3. System-One Encoder Path (`<=150M`) & 1/W Law

- **Compact CPU encoders:** `ettin-32m`/`68m`/`150m` (MIT), `granite-embedding-small-english-r2` (47.7M, Apache-2.0), `bge-small-en-v1.5` (MIT), `mmBERT-small` (MIT), `ModernBERT-base` (Apache-2.0).
- **The 1/W Law (`arXiv:2603.17280`):** Concurrency halves as context doubles. Split routing into short (`<=8K`) and long (`>8K`) pools before model selection.
- **Quantization floor (`arXiv:2411.02355`):** Strict JSON/YAML/MCP tool calls and CLI generation require `FP8`, `Q8_0`, or `Q5_K_M` minimum; `INT4`/`Q4_K_M` is restricted to free-text Tier-0 tasks.
- **Warm KV affinity:** Downgrading a multi-turn SRE follow-up with a 32K warm prefix from Tier-2 to a cold Tier-1 adds ~77x TTFT and ~3.3x energy (*analytical*). Keep warm-prefix affinity where possible.

## 4. Refreshing the Catalog from Live OpenRouter

```bash
# Full Dec 2026 open-weight catalog (conservative EU flags preserved)
python3 -m training.sovrouter.sync_openrouter_catalog \
  --out models/model_profiles_openweight_2026.json \
  --eu-policy all --max-new 80

# Strict unmodified Apache-2.0 / MIT only
python3 -m training.sovrouter.sync_openrouter_catalog \
  --out models/model_profiles_eu_openrouter_v4.json \
  --eu-policy permissive --max-new 50
```
