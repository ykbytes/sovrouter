#!/usr/bin/env bash
set -euo pipefail

# 1. Refresh open-weight metadata from OpenRouter (zero user prompts sent).
python3 -m training.sovrouter.sync_openrouter_catalog \
  --out models/model_profiles_openweight_2026.json \
  --eu-policy all \
  --max-new 80

# 2. Hot-reload the entire catalog into a running sovrouter-cli proxy (0 restarts).
PROXY_URL="${SOVROUTER_PROXY_URL:-http://127.0.0.1:8088}"
ADMIN_TOKEN="${SOVROUTER_ADMIN_TOKEN:-}"

if [[ -n "$ADMIN_TOKEN" ]]; then
  curl -sf -X POST "${PROXY_URL}/admin/models/bulk" \
    -H "Authorization: Bearer ${ADMIN_TOKEN}" \
    -H "Content-Type: application/json" \
    --data-binary @models/model_profiles_openweight_2026.json
  echo

  # 3. Inspect only Mistral models in the live registry.
  curl -sf "${PROXY_URL}/v1/models/profiles?family=mistralai" | head -c 500
  echo

  # 4. Hot-onboard a brand-new local vLLM checkpoint on day zero.
  curl -sf -X POST "${PROXY_URL}/admin/models/profile" \
    -H "Authorization: Bearer ${ADMIN_TOKEN}" \
    -H "Content-Type: application/json" \
    -d '{
      "model_id": "mistralai/mistral-small-2603",
      "family": "mistralai",
      "license_spdx": "Apache-2.0",
      "license_tier": "permissive_eu",
      "tier": "tier2_mid",
      "quant": "fp8",
      "max_ctx_tokens": 262144,
      "cost_blended_per_m": 0.2625,
      "joules_per_query": 115.0,
      "eu_license_ok": true,
      "supports_thinking": true,
      "supports_tools": true,
      "open_weights": true,
      "upstream_url": "http://127.0.0.1:8002",
      "profile_source": "local_vllm_override",
      "skills": {"coding":0.86,"science_math":0.82,"reasoning":0.85,"long_context":0.82,"cli_itops":0.83,"general_qa":0.84}
    }'
  echo
else
  echo "Set SOVROUTER_ADMIN_TOKEN to push to ${PROXY_URL}/admin/models/bulk."
fi
