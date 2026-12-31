# EU Sovereignty, GDPR & License Compliance

This document lists only the concrete technical controls implemented in SynapseGate v5 and SynapseGuard v2.5. It is engineering documentation, not legal advice.

## 1. Data Residency & Air-Gapped Operation

- **Zero mandatory cloud calls at runtime:** Once model binaries (`.onnx`, `tokenizer.json`, `.json` head weights) are mounted at `/models`, `synapsegate-proxy` requires zero outbound internet access.
- **No external telemetry or CDN assets:** Standalone HTML dashboards (`ui/index.html`, `synapseguard/ui/scorecard.html`) contain zero external scripts, fonts, or tracking pixels.
- **Egress isolation:** [networkpolicy-egress-deny.yaml](../deploy/networkpolicy-egress-deny.yaml) denies all pod egress except cluster DNS (UDP + TCP 53) and explicitly configured local inference namespaces.

## 2. GDPR Technical Controls Implemented

- **Data minimization in logs:** `AuditLog` (`synapsegate-core/src/audit.rs`) uses a bounded ring buffer (`VecDeque`) and stores salted SHA-256 prompt digests + metadata rather than raw prompt text.
- **Cryptographic erasure (`POST /admin/tenant/rotate-salt`):** `TenantSaltStore` keeps per-tenant 32-byte random salts wrapped in `Zeroizing`. Rotating a tenant's salt irreversibly breaks linkability to previously hashed audit entries.
- **Validated PII detection:** `synapsegate-guard/src/rules.rs` detects Luhn-validated payment card numbers, ISO 7064 mod-97 validated EU IBANs, RFC-like email addresses, and typed credential tokens before forwarding.

## 3. Fail-Closed SPDX License Compliance

Every training corpus, model weight, and Rust/Python runtime dependency is gated by fail-closed SPDX checks (`scripts/check_licenses.py` and `synapseguard/license_gate.py`):
- **Allowed for training & production distribution:** `Apache-2.0`, `MIT`, `BSD-2/3-Clause`, `CC-BY-4.0`, `CC0-1.0`.
- **Evaluation-only (strictly zero training rows):** `RouterArena-ToS` (0 overlap verified), `CC-BY-SA-4.0`.
- **Hard-blocked from training & runtime bundles:** `GPL-*`, `AGPL-*`, `SSPL`, `CC-BY-NC-*`, `MNPL`, `Llama Community`, and `unknown`/unverified SPDX tags.

See [datasets-and-licenses.md](datasets-and-licenses.md) for the exact per-dataset SPDX ledger.
