# Dynamic Model Onboarding, Online Bandits & Counterfactual Evaluation

New open-weight models ship every week. SynapseGate v5 handles model pool churn without hardcoded tables or proxy restarts through three mechanisms:

## 1. Live Cold-Start Probing (`synapsegate-cli probe`)

Before adding a newly deployed vLLM/SGLang model to production traffic, profile it empirically against its live OpenAI-compatible endpoint:

```bash
./target/release/synapsegate-cli probe \
  --endpoint http://127.0.0.1:8000 \
  --model Qwen/Qwen3-8B \
  --out /tmp/qwen3_8b_probe.json
```

This sends deterministic probes across `coding`, `cli_itops`, `science_math`, and `reasoning`, verifying actual response correctness and measuring empirical end-to-end latency.

## 2. Authenticated Runtime Model Registration (`POST /admin/models`)

Operators register or update models at runtime with zero downtime (requires `SYNAPSEGATE_ADMIN_TOKEN` and passes `SYNAPSEGATE_ALLOWED_UPSTREAM_HOSTS` SSRF checks):

```bash
curl -s -X POST http://127.0.0.1:8080/admin/models \
  -H "Authorization: Bearer $SYNAPSEGATE_ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "id": "Qwen/Qwen3-8B",
    "upstream_url": "http://127.0.0.1:8000",
    "dialect": "qwen_vllm",
    "input_usd_per_m": 0.10,
    "output_usd_per_m": 0.30,
    "supports_thinking": true,
    "replicas": ["http://127.0.0.1:8000"]
  }'
```

See [examples/hot_onboard_custom_model.sh](../examples/hot_onboard_custom_model.sh) for a full end-to-end script.

## 3. Online Bandit Adaptation & Logged Propensities

`synapsegate-core::resilience::OnlineBandit` tracks per-model empirical reward counts/means using UCB1 + bounded ε-greedy exploration (`epsilon` default `0.03` on non-critical traffic), logs exact selection propensities (`propensity`) in routing responses for offline **Doubly Robust (DR)** counterfactual policy evaluation, and atomically persists state (`tmp` + `rename`) to `SYNAPSEGATE_BANDIT_STATE_PATH`.
