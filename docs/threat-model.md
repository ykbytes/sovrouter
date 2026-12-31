# Threat Model & Security Controls

SynapseGate v5 treats both **untrusted prompts/tool outputs** and **untrusted MCP tool schemas** as hostile inputs, while keeping administrative control-plane surfaces fail-closed by default.

## 1. Threats Mitigated in Code

| Threat | Control in Code | Verification |
|---|---|---|
| **SSRF via dynamic `/admin/models` registration** | `synapsegate_core::schema::validate_upstream_url` rejects non-`http(s)` schemes, cloud metadata endpoints (`169.254.169.254`, `metadata.google.internal`), multicast/link-local/unspecified IPs, and any host not matching `SYNAPSEGATE_ALLOWED_UPSTREAM_HOSTS`. | `synapsegate-core` unit test + `live_proxy_e2e` |
| **Unauthenticated `/admin/*` takeover** | Fail-closed by default: when `SYNAPSEGATE_ADMIN_TOKEN` is unset or empty, all `/admin/*` endpoints return `403 Forbidden`. When set, bearer tokens are verified via constant-time SHA-256 comparison (`subtle::ConstantTimeEq`). | `live_proxy_e2e` |
| **MCP tool rug-pull & cross-server shadowing** | `McpToolPinner` pins SHA-256 digests of `(server, tool_name, schema)` and blocks silent mutation (`rug_pull_blocked`) or cross-server references to another pinned tool (`cross_server_shadowing_blocked`). | `synapsegate-guard` unit test + `live_proxy_e2e` |
| **Invisible Unicode Tag / Bidi smuggling** | `synapsegate_guard::canonicalize` detects & decodes Unicode Tag blocks (`U+E0000..U+E007F`), bidirectional overrides, zero-width characters, homoglyph confusables, and embedded Base64/Hex/URL-encoded payloads before rule and ML scoring. | `synapsegate-guard` unit test + 100% synthetic tag catch |
| **Prompt Injection & Indirect Tool-Output IPI** | Defense-in-depth: L3a deterministic rule engine + L3b `SynapseGuardOnnx` (sliding-window max-chunk multilingual ONNX MLP + 24K TF-IDF lexical ensemble + Platt calibration + finite-sample conformal `Allow`/`Review`/`Block` thresholds). | Audited across 8 locked external holdouts in `synapseguard` |
| **Sensitive data & numeric egress tampering** | L3a validated PII/secret patterns (RFC email syntax, Luhn-checked credit cards, ISO 7064 mod-97 IBANs, typed API keys — no naive `@` matching) + L4 `EgressPolicyFirewall` blocking credential paths, untrusted URLs, and anomalous numeric deltas. | `synapsegate-guard` unit tests |
| **GDPR right-to-erasure in audit trails** | `TenantSaltStore` hashes tenant-attributed audit identifiers with per-tenant `Zeroizing` cryptographic salts; `POST /admin/tenant/rotate-salt` cryptographically shreds prior linkage without breaking aggregate operational counters. | `synapsegate-core` unit test + `live_proxy_e2e` |
| **Container & cluster lateral movement** | Distroless `nonroot` image ([Dockerfile.distroless](../deploy/Dockerfile.distroless)), read-only root filesystem, dropped Linux capabilities, `RuntimeDefault` seccomp, and egress-deny `NetworkPolicy` allowing only cluster DNS (UDP/TCP 53) and explicit inference pool CIDRs/namespaces. | [k8s-deployment.yaml](../deploy/k8s-deployment.yaml), [networkpolicy-egress-deny.yaml](../deploy/networkpolicy-egress-deny.yaml) |

## 2. Explicit Non-Goals & Residual Risks

Honest security engineering requires stating what SynapseGate v5 does **not** solve on its own:
1. **Prompt injection is not 100% solved by any classifier.** `SynapseGuardOnnx` raises attacker cost significantly and provides calibrated `Review`/`Block` probabilities, but novel adaptive semantic attacks can still slip past any classifier. Always combine input classification with least-privilege tool scoping, human-in-the-loop approval for destructive tool calls, and network egress controls.
2. **DNS rebinding against allowlisted hostnames.** Hostname allowlists validate the configured hostname and literal IPs at registration time; in multi-tenant production, pair `SYNAPSEGATE_ALLOWED_UPSTREAM_HOSTS` with Kubernetes `NetworkPolicy` egress rules at L3/L4.
3. **TLS termination.** `synapsegate-proxy` serves plain HTTP on `:8080` inside the cluster; terminate TLS / mTLS at your Ingress controller, Envoy/Istio sidecar, or reverse proxy.
4. **Upstream model safety & hallucination.** Routing optimizes cost/quality trade-offs and inspects inputs/tools; it does not formally verify semantic truthfulness of free-form LLM completions.
