# Long-Context & Message-Safe Log Compaction

SynapseGate v5 separates **long-context input representation for routing/security** from **optional payload compaction for repetitive operational logs**, avoiding two classic failure modes of naive proxies: truncating buried needles and corrupting multi-turn chat structure.

## 1. Multi-Window & Sliding-Window ONNX Encoding (No Naive 512-Token Truncation)

- **Routing (`synapsegate-ml::OnnxEncoder::encode_multi_window`):** Prompts exceeding `510` content tokens are split into a **head window** (`first 510` tokens) and a **tail window** (`last 510` tokens), each encoded independently at `batch_size=1` (eliminating INT8 `DynamicQuantizeLinear` batch coupling), L2-averaged, and paired with `cheap_struct8` full-prompt statistics (log token length, log char length, code-fence count, JSON/brace ratio, non-ASCII ratio, digits, question marks, newlines).
- **Security (`synapsegate-ml::OnnxEncoder::encode_sliding_windows` + `SynapseGuardOnnx`):** Long tool outputs, emails, and MCP schemas are scanned across overlapping `512`-token windows (`stride = 384`, up to `4` spans uniformly covering start-to-end) and aggregated via **max-chunk logit pooling**, so an injection buried at the end of a long document still triggers the guard.

## 2. Message-Safe Drain3 Log Compaction (`synapsegate-guard::compactor`)

When repetitive Kubernetes/syslog dumps appear inside large `user` or `tool` messages (`>= min_bytes`, default `4096` bytes):
- **Never mutates** `system`, `assistant`, or `tool_calls` payloads (preserving prompt-caching prefixes and structured tool-call state).
- Normalizes volatile tokens (timestamps, IPv4, UUIDs, long hex strings, numbers) into structural templates and collapses consecutive/repeated benign log templates with `[xN]` counts.
- **Preserves high-severity lines verbatim:** Any line containing `ERROR`, `FATAL`, `PANIC`, `CRIT`, `SEV-1`, `OOMKilled`, `CrashLoopBackOff`, `Exception`, or `Traceback` is never collapsed.

Verified in `synapsegate-guard::compactor::tests::preserves_system_assistant_and_tool_calls_while_folding_repetitive_logs` and `tests/test_hygiene.py`.
