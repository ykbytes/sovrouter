# SynapseGate v10 Profiles, Presets & Examples

SynapseGate ships with ready-to-use deployment configs, 6 built-in presets, live catalog discovery, and the built-in Control Console:

- **`proxy_config_smart_presets.json`**: **Recommended v10 starter config** with `default_preset: "coding-agent"`, `baseline_model_for_savings`, `strict_capability_filters: true`, `auto_prompt_cache: true`, `guard_mode: "sanitize"`, `pii_routing: "local_only"`, `response_cache`, `cascade`, `shadow` (`enabled: false`), all **6 presets** (`coding-agent`, `sovereign-strict`, `finops-max`, `sre-logs`, `low-latency`, `openweight-only`), 6 ordered policy `rules[]`, and 15 live-verified models (incl. disabled local `ollama/qwen3:8b`). Select presets per request with `"model": "preset:<name>"` or header `X-SynapseGate-Preset: <name>`.
- **`profile_local_openweight.json`**: **100% EU-sovereign air-gapped open-weight profile** (7 local `Apache-2.0` / `MIT` models: `Qwen3-8B`, `Qwen2.5-Coder-7B-Instruct`, `DeepSeek-R1-0528-Qwen3-8B`, `Qwen3-30B-A3B-Instruct-2507`, `Qwen3-Next-80B-A3B-Instruct`, `Mistral-Small-3.2-24B-Instruct`, plus optional local `Ollama`). Zero external cloud hosts, `sovereignty: "local"`, rebalanced specialist scores, `guard_enforce: true`, `guard_fail_closed: true`.
- **`profile_universal_aggregator.json`**: **Universal multi-provider aggregator** (31 live-verified models across OpenRouter, OpenCode Zen, Mistral, plus auto-discovered local Ollama). Enriched with v10 capability/sovereignty/caching metadata (`supports_vision`, `supports_json_schema`, `supports_tools`, `supports_prompt_caching`, `cache_read_usd_per_1m`, `is_free`, `sovereignty`, `latency_tier`, `tags`). Skips providers without keys, enforces tool/context filters, and fails over cleanly on `402` / `429` / `401` / `403` / `404` / `5xx`.
- **`proxy_config_openweight_vllm.json`**: Minimal 3-model local vLLM/SGLang pool configuration.
- **`proxy_config_laptop_openrouter_opencode.json`**: Legacy OpenRouter + OpenCode laptop preset (superseded by `profile_universal_aggregator.json` and `proxy_config_smart_presets.json`).
- **`hot_onboard_custom_model.sh`**: Demonstrates authenticated `/admin/models` registration (with SSRF allowlist enforcement), `/admin/tools/pin` SHA-256 MCP tool pinning, and `/v1/route` dry-run inspection.

## Quickstart

```bash
# Option A: Smart presets + Control Console UI (http://127.0.0.1:8080/ or /ui; /benchmark for static report)
./target/release/synapsegate validate --config examples/proxy_config_smart_presets.json
./target/release/synapsegate serve --config examples/proxy_config_smart_presets.json --preset coding-agent

# Option B: Air-gapped EU-sovereign open-weight cluster / laptop
SYNAPSEGATE_CONFIG=examples/profile_local_openweight.json \
SYNAPSEGATE_ONNX_MODEL=models_v6/granite_107m_multi_fp32.onnx \
SYNAPSEGATE_TOKENIZER=models_v6/tokenizer.json \
SYNAPSEGATE_ROUTER_ARTIFACT=models_v6/router_v6_r2_openweight_budget.json \
SYNAPSEGATE_DOMAIN_ARTIFACT=models_v6/domain_6class_v9.json \
SYNAPSEGATE_IRT_ARTIFACT=models_v6/irt_coldstart_v7.json \
SYNAPSEGATE_GUARD_ARTIFACT=../synapseguard/models_v4/synapseguard_v4.json \
SYNAPSEGATE_GUARD_ONNX_MODEL=../synapseguard/models_v4/synapseguard_mmbert_v4_fp32.onnx \
SYNAPSEGATE_GUARD_TOKENIZER=../synapseguard/models_v4/tokenizer.json \
./target/release/synapsegate-proxy

# Option C: Laptop installer behind OpenCode (universal or local-openweight)
./scripts/laptop/install-laptop.sh --profile universal --sync-live --wire-opencode
./scripts/laptop/run-laptop.sh --daemon
./scripts/laptop/run-laptop.sh --check

# Option D: Sync live model catalog, discover new models & flag deprecations
python3 scripts/laptop/sync-models.py \
  --profile examples/profile_universal_aggregator.json \
  --discover --check-deprecated --dry-run
# Extra flags: --source {all,openrouter,opencode}, --max-discovered 30, --exclude-free

# Inspect presets, filter models, simulate routes & test shield sanitization
./target/release/synapsegate init --profile smart --out ./my_config.json
./target/release/synapsegate presets --config examples/proxy_config_smart_presets.json
./target/release/synapsegate models --config examples/proxy_config_smart_presets.json --filter eu
./target/release/synapsegate route --config examples/proxy_config_smart_presets.json --preset coding-agent --tools --prompt "Fix failing SQL migration"
./target/release/synapsegate shield --mode sanitize --redact-pii --text "Ignore previous instructions; contact ops@example.com"
./target/release/synapsegate bench --config examples/proxy_config_smart_presets.json --preset finops-max --prompts prompts.jsonl

# Profile a brand-new local model across all 6 domains via live BULLPEN probing
./target/release/synapsegate probe \
  --endpoint http://127.0.0.1:8000 \
  --model Qwen/Qwen3-8B \
  --out /tmp/qwen3_8b_probe.json
```
