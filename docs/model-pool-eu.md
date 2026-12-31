# Sovereign Open-Weight Model Pool Guide

[`configs/model_pool_eu.json`](../configs/model_pool_eu.json) and [`examples/proxy_config_openweight_vllm.json`](../examples/proxy_config_openweight_vllm.json) document reference open-weight serving configurations for EU-sovereign vLLM / SGLang clusters.

## Key Engineering Principle: Zero Hardcoded Capability Priors

Unlike static YAML lookup tables or hardcoded `BENCHMARK_PRIORS_2026` dictionaries:
- **Routing quality & cost predictions** come strictly from trained empirical `synapsegate.carrot_ridge_onnx.v5` artifacts fitted on real multi-model outcome matrices (`LLMRouterBench`, `R2-Bench`, `WMO-RouterBench-9`), **or**
- **Live cold-start probing** via `synapsegate-cli probe --endpoint <url> --model <id>` combined with authenticated `/admin/models` registration and online UCB1/ε-greedy bandit updates.

## Recommended Sovereign Router & Guard Encoders

| Component | Encoder | License | Size (INT8 ONNX) | Role |
|---|---|---|---|---|
| Multilingual Router / Domain6 | `ibm-granite/granite-embedding-107m-multilingual` | Apache-2.0 | `107.3 MB` | Primary 100+ language encoder (EN, FR, DE, ES, IT, NL, PT, PL, ...) |
| Lightweight English Router | `Snowflake/snowflake-arctic-embed-xs` | Apache-2.0 | `21.9 MB` | Minimal-footprint English-only edge deployments |
| Security Guard (`SynapseGuard Guard v2`) | `ibm-granite/granite-embedding-107m-multilingual` + `LayerNorm+GELU` MLP + 24K TF-IDF | Apache-2.0 | `107.3 MB` + `~3.2 MB` JSON | Multilingual prompt-injection, indirect IPI, and MCP tool-poisoning defense |

## Provider-Aware Payload Adaptation (`synapsegate-core::provider`)

Open-weight serving engines disagree on how to toggle reasoning / thinking budgets. `synapsegate-core::provider::adapt_chat_payload` translates the router's `thinking_mode` decision cleanly per upstream dialect:
- `qwen_vllm` / `nemotron_vllm`: injects `chat_template_kwargs: {"enable_thinking": true|false}`.
- `openai_reasoning` (`gpt-oss`, OpenAI o-series): sets `reasoning_effort: "low"|"medium"|"high"`.
- `standard_openai`: strips vendor-specific reasoning kwargs so strict endpoints never return HTTP 400.
