# Changelog

All notable releases of **SynapseGate** follow verified test, SPDX-license, and live Rust-vs-Python ONNX parity gates.

## v9.1 — Balanced `Domain6 v9.1` & Repo Reorganization (2027-01-01)
- **Domain routing (`models_v6/domain_6class_v9.json`):** Rebalanced `12,979` SPDX-clean, zero-leakage rows (`9,751 / 1,509 / 1,719`); blind `routing_300` coarse accuracy improved **`51.67% → 65.33%`** (`+13.66 pp`, `macro-F1 0.4505 → 0.5477`, `ECE 0.2268 → 0.1603`, `0` regressions across all `10/10` subjects, multilingual coding `0/6 → 6/6`). `v9.1_test` hit `89.99%` (`EN 89.90%` / `non-EN 90.34%`). Verified **`64/64` live Rust `ort` parity** (`max_prob_err = 1.32e-7`).
- **Laptop runner fix:** `scripts/laptop/run-laptop.sh` now prefers `domain_6class_v9.json` ahead of `v8`/`v7`/`v6`.
- **IRT retention:** `irt_coldstart_v7.json` retained after all 6 v9 IRT ablations regressed on `val_mse` or pool AUC.
- **Docs & layout:** Added animated editorial flow diagram (`docs/assets/synapsegate_flow.gif`), DevOps-friendly `README.md`, `Makefile`, `CONTRIBUTING.md`, `docs/README.md`, and `reports/README.md`; consolidated `reports_v5..v9/` → `reports/{v5..v9}/` and `models_v5/` → `archive/models_v5/`.

## v9.0 — Security, Failover & Cost-Estimation Hardening (2027-01-01)
- **Fixed `struct8[1]` prompt-token cost bug** (`carrot_router.rs`): eliminated ~3–4× prompt token/cost inflation (`max_pred_cost_err = 7.06e-10`).
- **Hardened failover & streaming** (`proxy/src/lib.rs`): enforced `require_tools`, `min_context_window`, and fallback `replica_urls`; gated streaming circuit-breaker success on `2xx/3xx` and budget/bandit updates on `2xx`.
- **Hardened L1–L4 defenses**: canonicalized MCP tool descriptions/schemas before shadowing checks (`mcp_pinner.rs`), blocked zero-width floods (`>= 3`) & homoglyphs on tools, expanded `SENSITIVE_PATHS` (`.kube/config`, `.docker/config.json`, `/proc/self/environ`, `id_ed25519`), added backslash-scheme & numeric IPv4 normalization (`egress.rs`), and added `sk-or-` / `xoxb-` / `AIza` secret patterns (`rules.rs`).
- **Tests:** Raised Rust workspace suite from **`24 → 37` passing** (`0` clippy warnings).

## v8.0 — De-biased `Domain6 v8`, `log_rate` Cost & `L1/L3a` Hardening (2026-12-31)
- Added `+5,373` SPDX-clean prose/code/EU-legal/math/log rows (`23.33% → 51.67%` blind `routing_300`), concave `cost_mode: "log_rate"`, symmetric mixed-pool IRT scoring, and `\xHH` / hyphen-word deobfuscation.

## v7.0 — Universal IRT Cold-Start & Dual Profiles (2026-12-31)
- Added `irt_coldstart_v7.json` (`+6.66%` to `+9.87%` Brier improvement, `0.9500` blind hard-vs-easy AUC), `local-openweight` & `universal` profiles, OpenCode integration, and automatic `402`/`429` failover.

## v6.0 — Tariff-Decoupled `CARROT-Ridge` & Zero-Shot Transfer (2026-12-30)
- Shipped 4 leak-free routing pools (`flagship_13`, `local_8b`, `r2_openweight_budget`, `wmo_routerbench_9`) with live-editable tariffs and `RouterArena` zero-shot transfer (`-32.3%` cheaper than stale tariffs).
