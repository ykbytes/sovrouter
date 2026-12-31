# SynapseGate v7 Profiles & Examples

SynapseGate ships with two first-class deployment profiles plus live-onboarding helpers:

- **`profile_local_openweight.json`**: **100% EU-sovereign air-gapped open-weight profile** (`Apache-2.0` / `MIT` models only: `Qwen3-8B`, `Qwen2.5-Coder-7B-Instruct`, `DeepSeek-R1-0528-Qwen3-8B`, `Qwen3-30B-A3B-Instruct-2507`, `Qwen3-Next-80B-A3B-Instruct`, `Mistral-Small-3.2-24B-Instruct`, plus optional local `Ollama`). Zero external cloud hosts in `allowed_upstream_hosts`, `guard_enforce: true`, `guard_fail_closed: true`.
- **`profile_universal_aggregator.json`**: **Universal multi-provider aggregator** (OpenRouter, OpenCode Zen, Mistral, plus auto-discovered local Ollama). Automatically skips paid providers whose API keys are unset (`model_has_credentials`), enforces `supports_tools` & context-window constraints, enforces `min_reasoning_max_tokens` for reasoning models, and fails over cleanly on `402` / `429` / `401` / `403` / `5xx` in `auto` / `frugal` / `quality` modes.
- **`proxy_config_openweight_vllm.json`**: Minimal 3-model local vLLM/SGLang pool configuration.
- **`proxy_config_laptop_openrouter_opencode.json`**: Legacy OpenRouter + OpenCode laptop preset (superseded by `profile_universal_aggregator.json`).
- **`hot_onboard_custom_model.sh`**: Demonstrates authenticated `/admin/models` registration (with SSRF allowlist enforcement), `/admin/tools/pin` SHA-256 MCP tool pinning, and `/v1/route` dry-run inspection.

## Quickstart

```bash
# Option A: Air-gapped EU-sovereign open-weight cluster / laptop
SYNAPSEGATE_CONFIG=examples/profile_local_openweight.json \
SYNAPSEGATE_ONNX_MODEL=models_v6/granite_107m_multi_fp32.onnx \
SYNAPSEGATE_TOKENIZER=models_v6/tokenizer.json \
SYNAPSEGATE_ROUTER_ARTIFACT=models_v6/router_v6_r2_openweight_budget.json \
SYNAPSEGATE_DOMAIN_ARTIFACT=models_v6/domain_6class_v7.json \
SYNAPSEGATE_IRT_ARTIFACT=models_v6/irt_coldstart_v7.json \
SYNAPSEGATE_GUARD_ARTIFACT=../synapseguard/models_v4/synapseguard_v4.json \
SYNAPSEGATE_GUARD_ONNX_MODEL=../synapseguard/models_v4/synapseguard_mmbert_v4_fp32.onnx \
SYNAPSEGATE_GUARD_TOKENIZER=../synapseguard/models_v4/tokenizer.json \
./target/release/synapsegate-proxy

# Option B: Laptop installer behind OpenCode (universal or local-openweight)
./scripts/laptop/install-laptop.sh --profile universal --sync-live --wire-opencode
./scripts/laptop/run-laptop.sh --daemon
./scripts/laptop/run-laptop.sh --check

# Profile a brand-new local model across all 6 domains via live BULLPEN probing
./target/release/synapsegate probe \
  --endpoint http://127.0.0.1:8000 \
  --model Qwen/Qwen3-8B \
  --out /tmp/qwen3_8b_probe.json
```
