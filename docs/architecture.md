# SynapseGate v5 Architecture

SynapseGate v5 is a single-binary, zero-unsafe (`#![forbid(unsafe_code)]`) Rust OpenAI-compatible AI gateway combining real compiled ONNX Runtime (`ort`) inference with deterministic multi-layer security (`SynapseGuard L1–L4` + `Guard v2`).

## 1. End-to-End Request Flow

```mermaid
sequenceDiagram
    autonumber
    participant Client as Agent / OpenAI Client
    participant Proxy as synapsegate-proxy (Axum :8080)
    participant Shield as synapsegate-guard (L1–L4)
    participant ML as synapsegate-ml (ort ONNX + tokenizers)
    participant Core as synapsegate-core (Budget / KV / CB / Bandit)
    participant Upstream as Local vLLM / SGLang / OpenAI Endpoint

    Client->>Proxy: POST /v1/chat/completions (or /v1/responses, /v1/embeddings)
    Proxy->>Shield: L1 Canonicalize (Unicode tags, bidi, confusables, base64/hex)
    Proxy->>Shield: L2 MCP Tool Pinning (SHA-256 rug-pull + cross-server shadowing)
    Proxy->>Shield: L3a Deterministic Rules + Validated PII/Secret Scanner
    Proxy->>ML: L3b SynapseGuard Guard v2 (sliding-window max-chunk ONNX + 24K TF-IDF + Platt + 2-tier conformal)
    alt Block (L2 / L3a / L3b >= tau_block)
        Proxy-->>Client: HTTP 403 Forbidden (structured threat report)
    else Allow / Review
        Proxy->>Shield: Message-safe Drain3 log compaction (user/tool messages only; system/assistant/tool_calls untouched)
        Proxy->>ML: Multi-window ONNX encoder (head+tail 512 tok, batch_size=1) + struct8
        Proxy->>ML: CARROT-Ridge (pred_quality, pred_cost_usd) + Domain6 classifier
        Proxy->>Core: Effective lambda = base + budget shadow price; KV-prefix affinity; Half-Open CircuitBreaker; UCB1/ε-greedy bandit
        Proxy->>Core: Provider-aware payload adapter (chat_template_kwargs vs reasoning_effort vs strip)
        Proxy->>Upstream: Forward JSON or true byte-streamed SSE (validated against SSRF allowlist)
        Upstream-->>Proxy: Response / SSE byte stream
        Proxy->>Core: Record real usage/latency/cost, GDPR crypto-shredded audit digest, Prometheus synapsegate_* metrics
        Proxy-->>Client: Response + X-SynapseGate-* telemetry headers
    end
```

## 2. Five-Crate Rust Workspace

| Crate | Purpose | Key Guarantees |
|---|---|---|
| [`synapsegate-core`](../crates/synapsegate-core) | Schemas, SSRF URL validator, 3-state Half-Open `CircuitBreaker`, rolling-window USD `BudgetEnforcer`, UCB1/ε-greedy `OnlineBandit`, `KvPrefixTracker`, `TenantSaltStore` (GDPR crypto-shredding), bounded `VecDeque` `AuditLog`, provider payload adapter, Prometheus `synapsegate_*` metrics | Zero hardcoded `BENCHMARK_PRIORS`; SSRF blocks link-local/cloud metadata (`169.254.169.254`, `metadata.google.internal`, IPv6 link-local/loopback unless allowlisted); `Zeroizing` rotatable tenant salts |
| [`synapsegate-guard`](../crates/synapsegate-guard) | 1:1 Rust port of `synapseguard` L1 canonicalizer (`struct12`), L2 `McpToolPinner`, L3a `scan_rules` + validated RFC email / Luhn CC / ISO 7064 mod-97 IBAN / typed secrets, L4 `EgressPolicyFirewall`, message-safe Drain3 compactor | Never mutates `system`, `assistant`, or `tool_calls`; exact `struct12` float parity (`< 1e-6`) with Python `canonicalizer.py` |
| [`synapsegate-ml`](../crates/synapsegate-ml) | Real compiled `ort` (ONNX Runtime) + Hugging Face `tokenizers` (`fancy-regex`), `OnnxEncoder` (`encode_multi_window` + `encode_sliding_windows`), `CarrotRidgeRouter`, `Domain6Classifier`, `SynapseGuardOnnx` | Single-window `batch_size=1` execution eliminates `DynamicQuantizeLinear` INT8 batch-coupling drift; graceful lexical fallback when ONNX is omitted |
| [`synapsegate-proxy`](../crates/synapsegate-proxy) | Unified Axum HTTP server (`0.0.0.0:8080`) shared by both `synapsegate-proxy` and `synapsegate-cli serve` | Fail-closed `/admin/*` (`403` when `SYNAPSEGATE_ADMIN_TOKEN` unset; constant-time SHA-256 comparison); `/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/route`, `/v1/shield`, `/v1/models`, `/v1/models/profiles`, `/healthz`, `/readyz`, `/metrics` |
| [`synapsegate-cli`](../crates/synapsegate-cli) | Single CLI entrypoint: `serve`, `route`, `shield`, `parity`, `probe` | `parity` proves exact Rust `ort` ↔ Python numerical equivalence on embedded fixtures; `probe` profiles live endpoints empirically |

## 3. Dual-Encoder Deployment Support

Both `synapsegate-proxy` (via `SYNAPSEGATE_ONNX_MODEL` + `SYNAPSEGATE_GUARD_ONNX_MODEL`) and `synapsegate-cli serve` (via `--onnx-model` + `--guard-onnx-model`) support loading:
- A shared base Apache-2.0 multilingual encoder (`ibm-granite/granite-embedding-107m-multilingual`, INT8 `107.3 MB`) for lightweight single-model deployment, **or**
- Two task-specialized fine-tuned encoders side-by-side (`synapsegate_granite_v5_int8.onnx` for routing/domain classification and `synapseguard_granite_v2_int8.onnx` for prompt-injection & MCP security).
