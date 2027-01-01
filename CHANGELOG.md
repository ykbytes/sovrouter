# Changelog

All notable releases of **SynapseGate** follow verified test, SPDX-license, and live Rust-vs-Python ONNX parity gates.

## v10.0 (`[0.10.0]`) — Smart Presets, Privacy Floor, Console UI & DevOps CLI (2027-01-01)
- **Bug fixes & hardening (11 fixes):**
  1. Preserved real streaming token/cost accounting via zero-buffer `StreamTapBody` (`http-body` `1.1.0`) with `stream_options.include_usage` instead of dropping trailing SSE usage chunks.
  2. Added `400` retry after stripping unsupported thinking parameters (`chat_template_kwargs`, `reasoning_effort`, `reasoning`, `thinking`).
  3. Tripped circuits and failed over automatically on `404` deprecated-model responses.
  4. Enforced shared `FailoverFilters` (tools, vision, JSON schema, context window, sovereignty, free-tier/tags/models/licenses, cost/TTFT caps) across primary routing and failover, failing closed with `503` and an explicit reason.
  5. Rebalanced `examples/profile_local_openweight.json` (`default_lambda` `0.075 → 0.095` and realistic relative specialist scores) so `balanced` mode distributes across models instead of over-picking 80B.
  6. Fixed foreign thinking-parameter leakage when `ThinkingStyle::None` or `ThinkingMode::Off` is selected (`adapt_chat_payload`).
  7. Fixed `synapsegate-guard` regex ordering for `.env.production` vs `.env` (leftmost-first truncation) and rejected code false positives (`std::env`, `process.env`, `.environment`).
  8. Preserved multilingual text (French/German/Arabic/CJK), common emoji presentation selectors, valid JSON, and UTF-8 byte boundaries during sanitization and redaction.
  9. Preserved existing `admin_token` across `POST /admin/reload` / `SIGHUP` when omitted from reloaded config while SSRF-validating upstream URLs.
  10. Fixed `synapsegate-cli` `ShieldRequest` wiring to pass `mode` instead of omitting it.
  11. Locked static Console UI serving (`proxy/src/ui.rs`) to an explicit file allowlist blocking `..`, `/`, `\`, null bytes, and symlink escapes.
- **Pack 1 — Control Plane, Presets, Policies & Catalog:**
  - Added `SovereigntyTier` (`local`/`eu`/`us`/`global`), `GuardMode` (`block`/`sanitize`/`escalate`/`shadow`), `PiiRoutingMode` (`block`/`local_only`/`redact_and_route`/`audit`), and enriched `ModelProfile` fields (`supports_vision`, `supports_json_schema`, `supports_prompt_caching`, `sovereignty`, `is_free`, `tags`, `cache_read_usd_per_1m`, `latency_tier`) — all `#[serde(default)]` backwards-compatible.
  - Added 6 built-in presets (`coding-agent`, `sovereign-strict`, `finops-max`, `sre-logs`, `low-latency`, `openweight-only`) selectable via `model: "preset:<name>"`, `X-SynapseGate-Preset`, or `default_preset`, plus declarative `rules[]` (`evaluate_rules`).
  - Added `examples/proxy_config_smart_presets.json`, enriched `examples/profile_universal_aggregator.json` (**31 live-verified models**), and enriched `examples/profile_local_openweight.json` (**7 local models**).
  - Upgraded `scripts/laptop/sync-models.py` with `--discover`, `--source {all,openrouter,opencode}`, `--max-discovered`, `--exclude-free`, `--check-deprecated`, and `--profile`.
- **Pack 2 — Smart Gateway, Privacy, Caching & FinOps:**
  - Added pure-Rust `sanitize_untrusted_text` (`[SYNAPSEGUARD_REDACTED]`), `redact_secrets_and_pii` (deterministic `<SECRET_N>`/`<JWT_N>`/`<PATH_N>`/`<IBAN_N>`/`<CARD_N>`/`<EMAIL_N>`/`<IP_N>` placeholders), and `has_sensitive_data` in `synapsegate-guard`.
  - Added `ResponseCache` (tenant-scoped canonical SHA-256 LRU+TTL, skips streaming & high temperature), `SessionStickiness` (with upward escalation unpinning), `verify_completion` / `verify_completion_with_schema` FrugalGPT cascade verifier, `LatencyTracker` (EWMA TTFT/TPS), and 4-level thinking including `ThinkingStyle::AnthropicExtended` (`2048`/`8192`/`16384` tokens).
  - Added auto prompt-caching (`inject_prompt_cache_control`), optional background shadow mirroring (`ShadowConfig`), `/v1/responses` parity, and atomic hot reload (`RwLock<ProxyConfig>`, `POST /admin/reload`, `SIGHUP`).
  - Added API routes `GET /v1/presets`, `GET /v1/stats`, `POST /v1/feedback`, `POST /admin/reload`, `POST /admin/circuits/reset`, `POST /admin/cache/clear`, FinOps `x-synapsegate-*` headers, enriched `/v1/models/profiles` (no `upstream_url`/`api_key_env` leaks), expanded `AuditEntry` fields, and Prometheus metrics (`synapsegate_cost_usd_total`, `synapsegate_cost_saved_usd_total`, `synapsegate_upstream_ttft_ms`, `synapsegate_cache_hits_total`, `synapsegate_cascade_escalations_total`, `synapsegate_feedback_total`, `synapsegate_session_pins_total`, `synapsegate_guard_sanitized_total`).
- **Console Web UI (`ui/console/`):** Built zero-build, zero-CDN editorial 6-tab dashboard (Overview, Playground & Simulator, Presets & Policy Rules, Models & Health, Security & MCP Guard, Connect & CLI) served at `/`, `/ui`, and `/ui/{*path}` with Offline Preview Mode and `sessionStorage`-only admin token handling; preserved static benchmark report at `/benchmark`.
- **DevOps CLI (`crates/synapsegate-cli`):** Added `init`, `validate`, `presets`, `models`, `stats`, `feedback`, `reload`, and `bench`; enhanced `serve`, `route`, and `shield` (all honoring `NO_COLOR` & TTY detection, optional ONNX args on `route`).
- **Verification:** **`72/72` Rust workspace tests passing** (`CLI 5`, `core 19`, `guard 20`, `ml 7`, `proxy unit 12`, `proxy E2E 9`), **`0` clippy warnings** (`--all-targets --locked -- -D warnings`), `10/10` Python hygiene tests, SPDX license gate passing, live OpenRouter/OpenCode catalog discovery verified (`480` / `92` valid models).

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
