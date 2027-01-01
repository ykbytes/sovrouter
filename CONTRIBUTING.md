# Contributing to SynapseGate

Thanks for helping improve **SynapseGate**. Every change passes four non-negotiable gates before landing on `main`:

1. **Zero-unsafe Rust & tests:**
   ```bash
   make lint    # cargo clippy --workspace --all-targets -- -D warnings
   make test    # cargo test --locked --workspace
   ```
2. **SPDX-permissive data only (`MIT`, `Apache-2.0`, `CC-BY-4.0`, `CC0-1.0`):**
   ```bash
   make hygiene   # pytest tests/test_hygiene.py -v
   make licenses  # python3 scripts/check_licenses.py .
   ```
   Never introduce `CC-BY-NC`, `CC-BY-SA`, `CDLA`, `AGPL`, `ODC-By`, or unverified sources.
3. **Zero evaluation leakage & honest ablations:**
   Never train, tune, or calibrate on `benchmarks/routing_300_prompts.jsonl` or `benchmarks/guard_100_prompts.jsonl`. If a new model loses on held-out eval, archive the result under `reports/` and keep the stronger artifact.
4. **Live Rust ↔ Python ONNX parity & secret hygiene:**
   - Any model/feature change must pass `make parity` (`64/64` top-1 agreement).
   - Run `make secret-scan` and never commit tokens, `.env` files, or local absolute paths.
