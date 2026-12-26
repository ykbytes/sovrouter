# EU AI Act, CRA, NIS2 & ISO 27001/SOC 2 Compliance Mapping

> Engineering compliance reference — **not legal advice**. Final classification requires counsel sign-off.

## 1. Regulatory Timeline — Reg. `(EU) 2026/1744` (Digital Omnibus on AI)

Adopted `16 Jun 2026`, Council `29 Jun 2026`. Adjusted the EU AI Act (Reg. `(EU) 2024/1689`) high-risk timelines:

| Obligation | Date | Scope |
|---|---|---|
| GPAI rules applicable | `2 Aug 2025` | Already in force |
| Art. 50 transparency + AI Office enforcement | `2026` (`2 Aug` / `2 Dec 2026`) | Live now |
| **Annex III high-risk obligations** | **`2 Dec 2027`** | Deferred |
| **Annex I product-embedded high-risk** | **`2 Aug 2028`** | Deferred |
| Legacy pre-deadline systems grandfathered | until `2 Aug 2030` | Unless substantially modified |

## 2. Engineering Hooks (Sovereign Router)
- Immutable decision audit log — **no raw prompts** (HMAC-16 digests only).
- Model/system card with calibration + exchangeability caveat (CRC, CORAL).
- Human-oversight `abstain` path (K8 gate) on every decision.
- Versioned GitOps `policy/` YAML with lint + last-known-good rollback.

## 3. Cyber Resilience Act (CRA)
- **Art. 14** vulnerability & severe-incident reporting live **`11 Sep 2026`**.
- Engineering hooks: fail-closed safety floors, signed OCI/model manifests (`sha256`/cosign), SBOM, hash-pinned/vendored deps, no runtime downloads, pure-Rust `tract-onnx` audit SKU.

## 4. GDPR
- HMAC-16 audit digests (never raw prompt/response text).
- Per-tenant salt-rotation erasure (crypto-shredding).
- EU-only / air-gapped replica residency; no cross-border transfer of telemetry.
- Pre-route PII/secret scanner; zero cross-tenant semantic cache for `sensitive > none`.

## 5. NIS2, ISO 27001, SOC 2
- Circuit breakers, fail-safe degradation (6-row matrix).
- GitOps change control over `policy/` & `models/`.
- Per-tenant budget isolation; auditable `K1..K8` gate evidence.
- Signed artifacts, SBOM, hash-pinned deps (supply-chain hardening).

## 6. Fail-Closed License Allow-List (CI Enforced)
- Allowed code/weights: MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, Unlicense.
- Datasets: above + CC-BY-4.0 (attribution).
- Eval-only: CC-BY-NC-4.0, CC-BY-NC-SA-4.0, RouterArena (ToS bans training), ITBench-AA (40 public / 19 private).
- Hard-blocked: GPL-*, AGPL-* (exclude trufflehog), SSPL, MNPL (exclude Codestral), Llama Community (EU multimodal), Jina v3 (CC BY-NC), unknown.
