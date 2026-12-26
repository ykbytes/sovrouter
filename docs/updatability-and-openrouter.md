# Updating Models Daily: Zero-Retrain Registry, OpenRouter & External Leaderboards

New open-weight models, price drops, and thinking-mode variants ship every week. SovRouter decouples **routing intelligence** (prompt difficulty & skill-vector inference) from **model metadata** (skills, context window, cost, quantization, license, and live health).

## 1. Zero-Retrain Onboarding Flow

1. **Pull live metadata (zero prompts sent):** Sync pricing, `context_length`, and `supported_parameters` (e.g., `reasoning`) from a public catalog.
2. **Verify EU/commercial license:** Set `eu_license_ok` explicitly based on legal review (do **not** rely solely on automated hints).
3. **Run a small `BULLPEN`-style probe (`~400` queries):** Evaluate the new checkpoint once on a compact stratified probe suite to populate its 6-dimensional `SkillVector` (`coding`, `science_math`, `reasoning`, `long_context`, `cli_itops`, `general_qa`).
   - Verified empirically ([`reports/v4_updatability_proof.json`](../reports/v4_updatability_proof.json)): `400` probes recover full-train rankings at **`r = 0.9971`** (`MAE = 0.0162`) on RouterBench and **`r = 0.9870`** (`MAE = 0.0346`) on Sprout.
4. **Hot-upsert into the running Rust proxy:** `POST /admin/models/profile` updates the `RwLock<Option<ModelProfileRegistry>>` atomically with zero restarts.
5. **Adapt automatically in production:** Stream `{model_id, passed, cost_blended_per_m, skill_weights}` (zero prompt text) to `POST /admin/feedback`. Shrinkage EMAs blend prior benchmark scores with live observations; in simulation, a `-0.60` regression on `openai-gpt-4o-mini` drained its traffic share from **`58.5% → 1.5%`** within `150–350` requests.

## 2. Public Metadata Feeds Evaluated

| Source | Official Public API? | Privacy / Air-Gap Fit | Best Role in SovRouter |
| :--- | :--- | :--- | :--- |
| **OpenRouter** (`GET /api/v1/models`) | **Yes** (free, no auth) | Metadata-only (0 prompts sent) | Daily `cost_blended_per_m`, `max_ctx_tokens`, `supports_thinking` sync |
| **LiveBench** (`LiveBench/LiveBench`) | Open-source harness | Self-hosted | Contamination-free periodic skill priors (coding, math, reasoning) |
| **Arena.ai** (formerly LMArena) | **No** official REST API | Unofficial mirrors only | Coarse category Elo priors *(do NOT use raw human-preference win labels as difficulty truth — audited at `0.47–0.49` AUC)* |
| **Artificial Analysis** | Paid / enterprise API | Metadata-only | Speed/TTFT and cost-per-task comparison |

## 3. Running `sync_openrouter_catalog.py`

```bash
# Full Dec 2026 open-weight catalog (80 canonical models across 19 families)
python3 -m training.sovrouter.sync_openrouter_catalog \
  --out models/model_profiles_openweight_2026.json \
  --eu-policy all --max-new 80

# Strict unmodified Apache-2.0 / MIT only (50 models) + live proxy bulk reload
python3 -m training.sovrouter.sync_openrouter_catalog \
  --out models/model_profiles_eu_openrouter_v4.json \
  --eu-policy permissive --max-new 50 \
  --push-to-proxy http://127.0.0.1:8088
```

- Automatically excludes negative-price router entries (e.g., `nvidia/switchyard`) and deduplicates `:free` / `:batch` / `:tee` / `:exacto` aliases (use `--keep-variants` to retain them).
- Existing measured models have **only** pricing, `max_ctx_tokens`, `supports_thinking`, `supports_tools`, and `last_updated_epoch_s` refreshed — their measured `skills` and online `skill_ema` are preserved.
- Flagship Dec 2026 open-weight checkpoints receive documented cold-start priors (`"profile_source": "openrouter_live_sync+public_prior_2026"`); newly discovered models start as `"openrouter_catalog_sync_unprobed"` until scored by a `~400`-query probe.
- Assigns conservative `license_tier` values (`permissive_eu`, `review_required`, `eu_blocked`). Models tagged `eu_blocked` (e.g. Llama 4 EU multimodal, Codestral MNPL) are fail-closed blocked in Rust even if `eu_license_ok` is toggled.
- Supports offline/air-gapped snapshots via `--source-file <path>`, custom local vLLM/SGLang registration via `--add-custom-model-json <path>`, and filtered reads via `GET /v1/models/profiles?family=mistralai&license_tier=permissive_eu&min_ctx=200000&thinking=true`.
