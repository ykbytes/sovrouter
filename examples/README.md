# SovRouter Modern Open-Weight Examples (December 2026)

All examples work with the **live December 2026 open-weight catalog** (`models/model_profiles_openweight_2026.json`: 80 canonical models across 19 families — Mistral, Qwen4, DeepSeek V4.1, Gemma 4, NVIDIA Nemotron 3.5, OpenAI `gpt-oss`, Z.ai GLM-5.3, Kimi K3.2, MiniMax M3.1/M4, IBM Granite 4.2, Microsoft Phi-4, Xiaomi MiMo-V2.6, Tencent HY4.1, StepFun Step-5, Prime Intellect INTELLECT-4, LiquidAI LFM3, Upstage Solar Pro 4, plus explicit `eu_blocked` flags for Llama 4 & Codestral).

## 1. Zero-Dependency Offline Routing Demo

Runs anywhere in `<1s` without starting the Rust binary or calling any API:

```bash
python3 examples/route_openweight_demo.py --mode offline
```

Compare strict OSI Apache-2.0/MIT mode vs self-hostable open-weight mode (blocks `eu_blocked`):

```bash
python3 examples/route_openweight_demo.py --mode offline --license-policy permissive
python3 examples/route_openweight_demo.py --mode offline --license-policy self_hostable
```

## 2. Run the Rust Proxy Against Your Open-Weight Catalog

```bash
export SOVROUTER_ADMIN_TOKEN="replace-with-a-strong-secret"

./target/dev-fast/sovrouter-cli serve \
  --listen 127.0.0.1:8088 \
  --upstream http://127.0.0.1:8000 \
  --b2 models/b2_v3_tfidf_logreg.json \
  --b6 models/b6_v3_lgbm_stack.json \
  --registry models/model_profiles_openweight_2026.json
```

Then run the demo live against the proxy (including hot-onboarding a brand-new model with zero restart):

```bash
python3 examples/route_openweight_demo.py --mode proxy --url http://127.0.0.1:8088
```

## 3. Sync Brand-New Open-Weight Models Daily (Zero Prompts Sent)

```bash
bash examples/hot_onboard_custom_model.sh
```

## 4. Multi-Tier Local vLLM / SGLang Config

See [`proxy_config_openweight_vllm.json`](proxy_config_openweight_vllm.json) for mapping `tier0_cpu_nano`, `tier1_fast`, `tier2_mid`, and `tier3_frontier` to dedicated local vLLM/SGLang ports. Individual models in your registry can also specify an optional `"upstream_url"` field to route straight to a dedicated checkpoint endpoint.
