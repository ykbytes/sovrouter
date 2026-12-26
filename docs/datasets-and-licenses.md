# Datasets, Anti-Leakage Splits & License Disclosures

All primary `v3`/`v4` training and evaluation uses **real measured LLM outcomes** — zero heuristic difficulty labels. Complete machine-readable counts live in [`reports/data_splits_manifest_v3.json`](../reports/data_splits_manifest_v3.json).

## 1. Real-Outcome Corpus (`270,900` Unique Rows in `v3`, `247,022` Clean Rows in `v4`)

| Source | Rows (Dedup) | Pos Rate (`hard=1`) | Declared License / SPDX | Used in `v4`? |
| :--- | ---: | ---: | :--- | :---: |
| `Wikit/RoutingCompendium-perf:RouterBench` | `35,699` | `0.7262` | *SPDX undeclared on HF card* | Yes |
| `Wikit/RoutingCompendium-perf:EmbedLLM` | `29,670` | `0.7711` | *SPDX undeclared on HF card* | Yes |
| `Wikit/RoutingCompendium-perf:Sprout` | `30,076` | `0.3666` | *SPDX undeclared on HF card* | Yes |
| `Wikit/RoutingCompendium-perf:FusionBench` | `6,359` | `0.5348` | *SPDX undeclared on HF card* | Yes |
| `Wikit/RoutingCompendium-perf:R2Bench2D` | `19,287` | `0.9239` | *SPDX undeclared on HF card* | Yes |
| `Wikit/RoutingCompendium-perf:OpenSWETraces_3di` | `6,833` | `0.3679` | *SPDX undeclared on HF card* | Yes |
| `routellm/gpt4_dataset` (`train` + `validation`) | `119,098` | `0.1352` | `Apache-2.0` | Yes |
| `lmarena-ai/arena-human-preference-55k` (gap `≥0.08`) | `23,878` | `0.5168` | `Apache-2.0` | **Excluded** (`0.47–0.49` AUC noise) |

> **SPDX disclosure:** `Wikit/RoutingCompendium-perf` aggregates academic routing benchmarks without declaring a top-level SPDX license tag on its Hugging Face dataset card. Commercial teams repackaging trained weights should review constituent benchmark licenses independently.

## 2. Unseen Out-of-Distribution (OOD) Eval-Only Suites

Never trained on, never calibrated on:

| Source | Rows | License | Role |
| :--- | ---: | :--- | :--- |
| `RouteWorks/RouterArena` | `8,396` | `CC-BY-4.0` (ToS forbids training) | External multi-domain OOD evaluation |
| `AutoBench/router-benchmark-2026-10` (Wave 3) | `252` | `CC-BY-4.0` | Long open-ended prompt OOD audit |
| `microsoft/OpenRCA` | `335` | `CC-BY-NC-4.0` | Strictly excluded from training (`openrca_in_train: false`) |

## 3. Auxiliary Domain Corpus (Separate, Not Mixed Into Real-Outcome Eval)

Collected strictly for safety/domain tooling (`48,667` rows): `westenfelder/NL2SH-ALFA` (`20,000`, `MIT`), `gretelai/synthetic_text_to_sql` (`15,000`, `Apache-2.0`), `erayack/PromQL-Repair-10K` (`8,000`, `CC-BY-4.0`), `galcan/terraform_sec` (`5,000`, `Apache-2.0`), `deepset/prompt-injections` (`652`, `CC-BY-4.0`), `stindardlogic/devops-kubernetes-sft-100k` (`15`).

## 4. Template-Disjoint Anti-Leakage Splits (`seed = 1337`)

1. Exact SHA-256 prompt deduplication.
2. Drain3-masked prefix template grouping so near-duplicate prompt templates cannot straddle train and test (**`0` cross-split collisions verified**).
3. Strict 5-way split (`v3` totals incl. `LMArena55K`): `train = 192,531` | `val = 12,972` | `cal = 21,417` | `crc = 12,888` | `test = 31,092`.
   - `v4` excludes `LMArena55K`: `train = 175,832` | `test = 28,300` | `n_hard_crc = 10,906`.
   - Temperature/Platt/PAVA calibration runs strictly on `cal`; Conformal Risk Control thresholds run strictly on `crc`; test is touched once.

## 5. Hard-Blocked Licenses & Packages (`scripts/check_licenses.py`)

CI rejects `GPL-*`, `AGPL-*` (e.g., `trufflehog`), `SSPL`, `MNPL` (e.g., `Codestral`), `Llama Community` (EU multimodal restrictions), `CC-BY-NC-*` for training, and archived `tensorzero`.
