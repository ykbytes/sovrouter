# SovRouter v5 Examples

- `proxy_config_openweight_vllm.json`: Self-hosted multi-model vLLM/SGLang pool configuration using real Apache-2.0 / MIT local models (`Qwen3-8B`, `Qwen2.5-Coder-7B-Instruct`, `DeepSeek-R1-0528-Qwen3-8B`), multi-replica KV prefix affinity, provider-aware thinking styles, and fail-closed admin settings (`admin_token: null` disables `/admin/*` with `403 Forbidden`).
- `hot_onboard_custom_model.sh`: Demonstrates authenticated `/admin/models` registration (enforcing `SOVROUTER_ALLOWED_UPSTREAM_HOSTS` SSRF protection), `/admin/tools/pin` SHA-256 MCP tool pinning, and `/v1/route` dry-run inspection.

## Quickstart

```bash
# 1. Start the unified proxy (port 8080) with compiled ONNX Runtime
SOVROUTER_CONFIG=examples/proxy_config_openweight_vllm.json \
SOVROUTER_ONNX_MODEL=models_v5/granite_107m_multi_fp32.onnx \
SOVROUTER_TOKENIZER=models_v5/tokenizer.json \
SOVROUTER_ROUTER_ARTIFACT=models_v5/router_local8b_granite_107m_multi_fp32.json \
SOVROUTER_DOMAIN_ARTIFACT=models_v5/domain_6class_granite_107m_multi_fp32.json \
SOVROUTER_GUARD_ARTIFACT=../mcpshield-bench/models_v2/mcpshield_guard_v2.json \
./target/release/sovrouter-proxy

# 2. Verify live readiness (reports onnx_neural mode, models, circuits)
curl -s http://127.0.0.1:8080/readyz | jq .

# 3. Profile a newly deployed OpenAI-compatible local model via live BULLPEN probing
./target/release/sovrouter-cli probe \
  --endpoint http://127.0.0.1:8000 \
  --model Qwen/Qwen3-8B \
  --out /tmp/qwen3_8b_probe.json
```
