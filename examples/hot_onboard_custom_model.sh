#!/usr/bin/env bash
set -euo pipefail

# Hot-onboard a new local vLLM model & pin an MCP tool without restarting SynapseGate.
# Requires SYNAPSEGATE_ADMIN_TOKEN to be set on both server and client (fail-closed by default).
PROXY_URL="${PROXY_URL:-http://127.0.0.1:8080}"
: "${SYNAPSEGATE_ADMIN_TOKEN:?set SYNAPSEGATE_ADMIN_TOKEN to call /admin/* endpoints}"

echo "[1/3] Registering new local model via SSRF-checked /admin/models..."
curl -fsS -X POST "${PROXY_URL}/admin/models" \
  -H "Authorization: Bearer ${SYNAPSEGATE_ADMIN_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{
    "id": "ibm-granite/granite-3.3-8b-instruct",
    "upstream_url": "http://127.0.0.1:8004",
    "provider": "vllm",
    "thinking_style": "none",
    "context_window": 131072,
    "supports_tools": true,
    "input_usd_per_1m": 0.10,
    "output_usd_per_1m": 0.30,
    "license": "Apache-2.0",
    "enabled": true
  }' | jq .

echo "[2/3] Pinning approved MCP tool SHA-256 via /admin/tools/pin..."
curl -fsS -X POST "${PROXY_URL}/admin/tools/pin" \
  -H "Authorization: Bearer ${SYNAPSEGATE_ADMIN_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{
    "server": "k8s-ops",
    "tool_name": "get_pods",
    "description": "Lists Kubernetes pods in read-only mode.",
    "input_schema": {"type": "object", "properties": {"namespace": {"type": "string"}}}
  }' | jq .

echo "[3/3] Testing dry-run routing decision on /v1/route..."
curl -fsS -X POST "${PROXY_URL}/v1/route" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Write a PromQL query to alert when pod CPU throttling exceeds 15% over 5m."}' | jq .
