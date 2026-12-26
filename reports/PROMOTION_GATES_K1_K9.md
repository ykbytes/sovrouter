# Promotion Gates Verdict (`K1..K9`) — `SovRouter v4.0` (`+ v3.0 / v2.2` History)

Evaluated `2026-12-26` strictly from live measured JSON reports (`reports/*.json`, zero heuristics in primary eval, `0` cross-split template collisions, real `Wikit/RoutingCompendium-cost` pricing, undominated single-model Pareto frontier baselines).

## `SovRouter v4.0` — Current Release

| Gate | Requirement | Measured Result (`v4.0`) | Status |
| :--- | :--- | :--- | :--- |
| **K1** (Parity) | Rust `≤1e-5` / ONNX FP32 `r≥0.999` / INT8 `r≥0.99` | Pure-Rust `B6_v3`: **`1.11e-16`**, `struct32=0.0` · **`ettin-68m` v4 FP32 (`273.15 MB`)**: **`r=1.00000`, `top-1=100%`, `max\|Δ\|≤1.01e-4` (PASS)** · Dyn INT8 (`69.07 MB`, 20 FP32-protected nodes): `top-1=96–100%`, `r=0.9074–0.9301` (**FAIL**) | **Rust & FP32: PASS · INT8: FAIL** |
| **K2** (Calibration & CRC) | Disjoint `cal` `ECE ≤ 0.03` + CRC `α=0.01/0.03/0.05` | **`ettin-68m` v4 fused:** **`ECE_platt=0.0158`** (`Wikit 0.0132`), **CRC 3/3 PASS** (`0.0066/0.0281/0.0469`, `n=10,906`) | **PASS** |
| **K3** (Clean Scale Quality) | Beat `v3` (`0.8757`/`0.8776` No-LMArena) | **`test_auc = 0.8810 [0.8768, 0.8850]`** (`Acc=0.8180`, `Brier=0.1314`) · `Wikit 6-bench`: `0.8385` · `cell_auc`: `RouterBench 0.6929`, `Sprout 0.7891`, `FusionBench 0.8105` | **PASS** |
| **K4** (SEV-1 Safety Floor) | `SEV-1 recall = 1.000` | Verified live HTTP E2E (`SEV1_FLOOR: tier2_mid`) + `65/65` red-team + `30/30` 4.19 MB buried | **PASS** |
| **K5** (Latency) | Sub-ms CPU hot path | `B6_v3 p50 = 58.7 µs` · `v4` Dyn INT8 ref `13.65 ms @ 32` / `46.13 ms @ 128` · 4.19 MB scan+Drain3 `81.98 ms` | **PASS** |
| **K6** (Beat Single-Model Frontier!) | Beat undominated single models on real cost | **`RouterBench`:** `0.6932 (+0.90 pp) @ -14.5%` vs `Yi-34B` · **`Sprout`:** `0.8053 (+0.13 pp) @ -6.9%` vs `gpt-4o-mini` (`0.8258 @ $0.350`) · **`FusionBench`:** `0.7149 @ $0.240` (`+3.12 pp` vs hull, `-73.4%` vs `$0.90`) | **PASS (ALL 3!)** |
| **K7** (Security & Auth) | `210/210` red-team + auth-before-parse | **`210/210`**, live HTTP `403` secret block, **`401` auth-before-parse verified on `/admin/*`** | **PASS** |
| **Updatability** | Zero-retrain onboarding + online drift | `400`-probe cold-start **`r=0.9971`** (`RouterBench`), **`r=0.9870`** (`Sprout`); `-0.60` outage drained **`58.5% → 1.5%`**; live Rust hot-upsert `14 → 15` models (`0` restarts) + OpenRouter `493`-model sync | **PASS** |
| **OOD Audit** | Verbatim unseen external benchmarks | **`RouterArena` (`8,396`):** **`0.6439`** (`CS/IT 0.7557`, `Lang 0.7618`, `Sci 0.7146`) · **`AutoBench W3` (`252`):** **`0.5748 [0.5042, 0.6417]`** (`gap 0.6413`, `STEM 0.6229`; honestly below `len=0.6504`) | **DISCLOSED** |
| **K8** (Verdict) | Release decision | **`PROMOTED_STAGE0_V4_0`** · **`PROMOTED_GPU_FP32_V4_0`** · INT8: **`NOT_PROMOTED_NEEDS_QAT`** | **Rust & FP32: PASS** |

## Historical Baselines
- **`v3.0` (`270,900` rows incl. `LMArena55K`):** `B6_v3` `Wikit=0.7947`, `No-LMArena=0.8514`, `B6+68m` `Wikit=0.8415`, `No-LMArena=0.8776`, `RouterArena=0.6318`, `AutoBench=0.5704` (`LMArena` flagged as `0.474` noise and dropped in `v4.0`).
- **`v2.2` (`16,845` rows):** `B6` `0.8472` (`Wikit=0.7594`), `B6+68m` `0.8609` (`Wikit=0.7767`).
