# SynapseGate Documentation Index

Start with the top-level [`README.md`](../README.md) for a plain-English overview, animated request lifecycle, CPU speeds, and quickstart.

## Operations & Deployment
- [`laptop-opencode-guide.md`](laptop-opencode-guide.md) — Run behind OpenCode on CPU (universal or air-gapped local open-weight profile).
- [`architecture.md`](architecture.md) — Gateway, routing, failover, and L1–L4 defense architecture.
- [`model-pool-eu.md`](model-pool-eu.md) — EU-sovereign open-weight model pool configuration.
- [`eu-compliance.md`](eu-compliance.md) — Sovereignty, GDPR log hashing, and air-gapped controls.
- [`updatability-and-openrouter.md`](updatability-and-openrouter.md) — Hot-onboarding new models & live tariff updates.

## Deep Technical Reference
- [`1m-context-compression.md`](1m-context-compression.md) — Message-safe Drain3 log compaction & multi-window ONNX encoding.
- [`threat-model.md`](threat-model.md) — Security layers, assumptions, and failure boundaries.
- [`datasets-and-licenses.md`](datasets-and-licenses.md) — SPDX provenance & anti-leakage policy.
- [`benchmarks.md`](benchmarks.md) — Pure-Rust 1M-token latency, red-team, and historical benchmarks.
- [`evaluation-300-routing-and-guard-report.md`](evaluation-300-routing-and-guard-report.md) — Blind 300-prompt routing & 100-prompt injection audit.

## Visual Assets (`docs/assets/`)
- `synapsegate_flow.gif` — Editorial 3-scenario animated request lifecycle.
- `synapsegate_architecture.png`, `synapsegate_v6_savings_and_gains.png`, `synapsegate_routerarena_transfer.png`, `eval_300_routing_analysis.png`, `eval_100_guard_analysis.png`.
