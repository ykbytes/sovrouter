# Threat Model & Fail-Safe Degradation Matrix

## 1. Primary 2025–2026 Threat Evidence

1. **Confounder Gadgets (arXiv:2501.01818, Jan 2025):** Query-independent `<=200`-token suffixes force routing to Tier-3 with `>90%` white-box / `62–91%` black-box transfer. Control: independent per-tenant Joule/token/Tier-3-share budget enforcer *outside* the learned router + monotonic Stage-0 GBDT constraints + length-normalized features. Gate K7: ASR `<= 15%`.

2. **Lifecycle & Backdoor Poisoning:** DNN routers reached `76.5%` white-box / `97.93%` backdoor ASR; training-free similarity-weighted routers held `0.00%` against short triggers. Control: provenance hashes (G0.1), simpler monotonic Stage-0 gate, signed model manifests.

3. **Router-in-the-Middle Supply Chain (Your Agent Is Mine, arXiv:2604.08407, Apr 2026):** Out of `428` commodity routers audited, `9` injected malicious tool calls and `17` abused canary credentials. Control: vendored/hash-pinned dependencies, signed artifacts (sha256), SBOM, no runtime downloads, pure-Rust tract-onnx audit build.

4. **Persistent Billable State / DoW (arXiv:2609.28585, Sep 2026):** Uncompacted tool returns re-billed every turn hit **`14,293×`** first-call input growth (`2–10`-token trigger). Control: Drain3/history compaction, `max_completion_tokens` caps clients cannot raise, per-session budgets.

5. **Shared Prefix Cache Leakage (PromptPeek, NDSS 2025):** Recovered prompts from SGLang's radix cache at `~99%` success via timing/KV equality. Control: tenant salt at the radix/cache root (`cache_salt`), zero cross-tenant semantic cache for `sensitive > none`, constant-shape Stage-0 path for sensitive inputs.

6. **Severity Burying & Prompt Injection:** Casual short prompts hiding SEV-1 outages or injected log commands. Control: deterministic severity & secret regex/entropy scanner lower-bounding learned heads (monotone upward only!), asymmetric `×5` FN loss, HITL/verify gate on destructive verbs.

## 2. Six-Row Fail-Safe Degradation Matrix (Normative)

| Failure | Required Behavior |
|---|---|
| ONNX / model load fails | Stage-0-only mode (rules + static + GBDT) with tightened Tier-2 floor; /readyz degraded-not-down; alert on-call |
| Stage-1 timeout (>50 ms) | Use Stage-0 decision if fired; else floor tier; never stall proxy hot path |
| Target replica OOM / 429 / 5xx | Circuit-break replica; re-run utility over remaining feasible set (floors preserved); if empty → backpressure + reason_codes=[no_feasible_replica] (NEVER silently downgrade below floor) |
| Metrics scrape stale (>15 s) | Decay KV affinity term to 0; treat load conservatively |
| Budget enforcer trips | Shed to tenant cheap floor policy + alert; security events page immediately |
| Invalid policy YAML | Reject reload with lint report; retain last-known-good policy |
