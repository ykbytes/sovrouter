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
python3 -m training.sovrouter.sync_openrouter_catalog \
  --in-registry models/model_profiles_sprout_v4.json \
  --out models/model_profiles_eu_openrouter_v4.json \
  --eu-only --max-new 30
```

- Existing measured models have **only** `cost_blended_per_m`, `max_ctx_tokens`, `supports_thinking`, and `last_updated_epoch_s` refreshed — their measured `skills` and online `skill_ema` are preserved.
- Newly discovered models are marked `"profile_source": "openrouter_catalog_sync_unprobed"` with neutral `0.5` skill priors until probed.
- Note: `models/model_profiles_sprout_v4.json` is an **empirical benchmark fixture** containing Sprout models; verify `eu_license_ok` manually before production EU deployment.
