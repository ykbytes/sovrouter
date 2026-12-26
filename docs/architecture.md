# Architecture

SovRouter is a single-binary, zero-GIL, pure-Rust OpenAI-compatible routing proxy designed for EU-sovereign and air-gapped LLM deployments. Every crate in the workspace enforces `#![forbid(unsafe_code)]` (Rust edition `2024`).

## Request Lifecycle

```mermaid
sequenceDiagram
    participant Client as App / SRE Agent
    participant Proxy as sovrouter-proxy (axum)
    participant San as sovrouter-sanitize
    participant Feat as sovrouter-features
    participant S0 as sovrouter-stage0 (B2+B6)
    participant Dec as sovrouter-decision
    participant Pool as Upstream LLM Pool

    Client->>Proxy: POST /v1/route or /v1/chat/completions
    Proxy->>Feat: Full-byte Aho-Corasick scan (100% of bytes)
    Feat-->>Proxy: SEV-1 / secret / destructive CLI / injection flags
    alt Secret detected
        Proxy-->>Client: 403 Forbidden (never forwarded)
    else Safe to route
        Proxy->>San: NFKC normalize + Drain3 [xN] log compaction
        San-->>Proxy: Compacted prompt (anomalies & needles preserved)
        Proxy->>S0: Compute struct32 + B2_v3 TF-IDF + B6_v3 LightGBM + PAVA
        S0-->>Proxy: Calibrated p_hard (58.7 µs p50)
        Proxy->>Dec: Feasibility filter + IRT/CARROT joint_utility()
        Dec-->>Proxy: Selected model, tier, thinking flag, context pool
        Proxy->>Pool: Forward stream + x-sovrouter-* headers
        Pool-->>Client: Response (SSE supported)
    end
```

## 12-Crate Workspace Map

| Crate | Responsibility |
| :--- | :--- |
| `sovrouter-types` | Shared types: `SkillVector`, `ModelProfile`, `ModelProfileRegistry`, `ProfileFeedback`, `PolicyConfig`, `Ord`-ordered `SeverityRisk` & `Strictness` |
| `sovrouter-features` | Single-pass `O(n)` full-byte safety scanner (`aho-corasick`) and `32`-dim structural feature extractor (exact parity with Python `features.py`) |
| `sovrouter-sanitize` | Streaming NFKC normalization, UTF-8 head+tail slicing, secret/PII detection, and Drain3 `[xN]` log template compaction |
| `sovrouter-stage0` | Pure-Rust `B2_v3` (`20K` TF-IDF + LogReg) and `B6_v3` (`395`-tree LightGBM + PAVA isotonic calibrator) |
| `sovrouter-decision` | Hard safety floors, budget enforcer, `infer_skill_weights()`, `effective_skills()` shrinkage EMA, `select_best_model()`, `joint_utility()`, `apply_feedback()`, `upsert_profile()` |
| `sovrouter-telemetry` | Compile-time privacy-safe `AuditRecord` storing `prompt_hmac16` only (no raw prompt or response field exists) |
| `sovrouter-runtime-ort` | Optional ONNX Runtime (`ort`) backend for GPU/CPU Stage-1 neural encoders (`ettin-68m` v4 fused FP32) |
| `sovrouter-runtime-tract` | Optional pure-Rust `tract-onnx` backend for static `musl` scratch builds |
| `sovrouter-pool` | Engine-accurate KV prefix hashing (SGLang BE vs vLLM `NONE_HASH`) and 2-pool context-length partitioning (`≤8K` vs `>8K`) |
| `sovrouter-cache` | Tenant-salted prefix cache roots (mitigates cross-tenant PromptPeek cache probing) |
| `sovrouter-proxy` | `axum 0.8` + `rustls-tls` HTTP/SSE server, `RwLock<Option<ModelProfileRegistry>>`, auth-before-parse `/admin/*` handlers |
| `sovrouter-cli` | Unified CLI: `serve`, `parity`, `parity-b6`, `policy-lint`, `replay`, `bench-1m`, `certify` |

## HTTP API Surface

| Endpoint | Auth | Purpose |
| :--- | :--- | :--- |
| `GET /healthz` | None | Liveness probe |
| `GET /readyz` | None | Readiness probe (reports `registry_models` count & loaded artifacts) |
| `GET /v1/models/profiles` | None | Inspect live `ModelProfileRegistry` (skills, costs, quant, online EMAs) |
| `POST /v1/route` | None | Compute routing decision & `x-sovrouter-*` headers without calling upstream |
| `POST /v1/chat/completions` | None | OpenAI-compatible forwarding proxy with SSE streaming |
| `POST /admin/models/profile` | `Bearer $SOVROUTER_ADMIN_TOKEN` | Hot-upsert a single model profile (`RwLock`, zero restart) |
| `POST /admin/feedback` | `Bearer $SOVROUTER_ADMIN_TOKEN` | Stream privacy-safe `{model_id, passed, cost_blended_per_m, skill_weights}` feedback (NO prompt text) |

## Security & Privacy Invariants

1. **Auth-before-parse:** Both `/admin/*` endpoints read raw `axum::body::Bytes`, verify `Authorization: Bearer` first (returning `401 Unauthorized`), and only then deserialize JSON (`422` only for authenticated malformed payloads).
2. **Monotone upward floors:** Learned scores may escalate a request to a higher tier, never downgrade below deterministic `SEV-1` or strict-schema quantization (`FP8+`) floors.
3. **Compile-time GDPR hygiene:** `AuditRecord` cannot hold raw prompts or completions.
4. **Zero-egress runtime:** Default Kubernetes manifests (`deploy/networkpolicy-egress-deny.yaml`) permit egress only to local `vLLM`/`SGLang` pools and cluster DNS.
