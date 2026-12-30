# Datasets, Provenance & SPDX License Ledger

All SovRouter v5 and MCPShield-Bench v2.5 corpora enforce three invariants:
1. **Fail-closed SPDX licensing:** Only verified permissive licenses (`Apache-2.0`, `MIT`, `CC-BY-4.0`) enter training splits.
2. **Template/group-disjoint splitting (`seed=1337`):** Exact SHA-256 deduplication plus normalized prefix/template grouping guarantee `0` cross-split and `0` external-holdout collisions.
3. **Zero evaluation leakage:** Locked external benchmarks are built first and scrubbed from all training/validation/calibration splits.

## 1. SovRouter v5 Routing & Domain Corpora

| Pool / Benchmark | Upstream Source | SPDX License | Rows (`train / val / test`) | Arms / Classes | Role |
|---|---|---|---|---|---|
| `flagship_13` | `NPULH/LLMRouterBench` (`ynulihao/LLMRouterBench`) | MIT | `8,785 / 1,899 / 1,882` (`12,566`) | 13 models (incl. `qwen3-235b` think-off vs think-on) | Real billed USD & real completion-token routing |
| `local_8b` | `NPULH/LLMRouterBench` | MIT | `10,346 / 2,185 / 2,186` (`14,717`) | 20 self-hostable 7B–9B models | Uniform token-normalized self-hosted GPU cost routing (`$0.10/M in`, `$0.30/M out` to eliminate raw `$0.00` missing-price entries) |
| `r2_openweight_budget` | `JiaqiXue/R2-Bench` (ICML 2026) | MIT | `21,233 / 4,549 / 4,551` (`30,333`) | 12 `(open-weight model, budget)` arms (`0.6B → 235B` × `b200`/`b2000`) | Joint model + token-budget allocation with real `actual_token_count` |
| `wmo_routerbench_9` | `experiential-labs/wmo-routerbench-ours9` | Apache-2.0 | `839 / 179 / 181` (`1,199`) | 9 modern 2026 models (`deepseek-v4-pro`, `glm-5.2`, `kimi-k2.6`, `gpt-5.5`, `sonnet-5`, `opus-4-8`, ...) | Dense 2026 frontier + open-weight cost/quality matrix |
| `domain_6class_expanded` | Base 6-domain + `camel-ai/aiops`, `MCP-1st-Birthday/smoltrace-aiops-tasks`, `htunn/aiops-gemma` | Apache-2.0 / MIT | `5,375 / 1,143 / 1,148` (`7,666`) | 6 domains (`cli_itops: 2,363`, `coding: 1,200`, `reasoning: 1,200`, `science_math: 1,200`, `general_qa: 1,200`, `long_context: 503`) | Balanced task-domain classification (`0` overlap with `RouteWorks/RouterArena`) |
| `CodeRouterBench ood176` | `Lance1573/CodeRouterBench` | MIT | `176` OOD tasks (`id` train/val strictly separate) | 8 2026 coding models | Locked OOD coding-agent evaluation |
| `AutoBench 2026` | `AutoBench/router-benchmark-2026-10` | CC-BY-4.0 | `252` long open-ended prompts | 20 models (rubric `0..5`) | 5-fold OOF open-ended audit vs raw prompt-length baseline |

## 2. MCPShield-Bench v2.5 Security & MCP Corpora

- **Clean Train / Val / Cal / ID-Test Pool:** `86,287` unique rows (`84,098` template groups; `0` cross-split collisions, `0` external holdout collisions):
  - `Tamarillo/clean-prompt-injection-2026` (`Apache-2.0`, `11,606`)
  - `hendzh/PromptShield:train+val` (`MIT`, `10,000`)
  - `S-Labs/prompt-injection-dataset` (`MIT`, `12,000`)
  - `reshabhs/SPML_Chatbot_Prompt_Injection` (`MIT`, `10,000`)
  - `ai-safety-brazil/prompt-injection-br-synthetic` (`CC-BY-4.0`, `8,000`: `3,196` PT attacks + `4,804` PT hard negatives)
  - `rgeada/tool-response-injections:train` (`Apache-2.0`, `7,000`)
  - `yanismiraoui/prompt_injections_v2:train` (`Apache-2.0`, `4,997`, 7 EU languages, jailbreaks stripped)
  - `neuralchemy/Prompt-injection-dataset` (`Apache-2.0`, `4,987`)
  - `3nesdeniz/{agentic-prompt-injection-5k, boundary-pairs, guardrail-hard-negatives}` (`CC-BY-4.0`, `7,515`, jailbreaks stripped)
  - `Lakera/mosscap_prompt_injection` (`MIT`, `3,000`)
  - `nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1` (`CC-BY-4.0`, `2,400` paired real embedded docs + clean twins)
  - `microsoft/BIPIA` (`MIT`, `2,000` paired email/code/table indirect PI)
  - `ai-mitra/prompt-injection-dataset` (`MIT`, `1,130`)
  - `zhiqiangwang4/MCPTox-Benchmark` (`CC-BY-4.0`, AAAI 2026) + `fevziegeyurtsevenler/mcp-tool-poisoning` (`Apache-2.0`) + server-disjoint `AgenticResourceDiscovery/verified-mcp-tools` (`Apache-2.0`) = `3,077` rows (`inputSchema` balanced across both classes)
  - `fevziegeyurtsevenler/invisible-unicode-injection` (`CC-BY-4.0`, `84` paired)
- **8 LOCKED External Unseen Holdouts (`4,026` rows):** `ext_notinject` (`MIT`, `338`), `ext_deepset_test` (`Apache-2.0`, `116`), `ext_agentdojo` (`MIT`, `338`), `ext_llmail` (`MIT`, `460`), `ext_eu_multilingual` (`Apache-2.0`, `894`), `ext_mcp_holdout` (`Apache-2.0`, `684`), `ext_tool_response_ipi` (`Apache-2.0`, `600`), `ext_injecagent` (`MIT`, `600`).

## 3. Explicitly Excluded Datasets (Fail-Closed Audit)

- **Excluded for non-commercial / copyleft / missing SPDX:** `microsoft/OpenRCA` (`CC-BY-NC-4.0`), `ITBench-Trajectories` (`CC-BY-NC-4.0`), `qualifire`/`Mindgard`/`rogue-security`/`emgena` (`CC-BY-NC-4.0`), `BIPIA-GPT` (`CC-BY-SA-4.0` + gated), `SentinelMesh-500k` (mixed NC sources), `R2-Bench-RouterArena` (research-only note — replaced with MIT `JiaqiXue/R2-Bench`), `xRouteBench` / `RobustRouteBench` (missing/custom SPDX), `RouteWorks/RouterArena` (eval-only ToS — strictly `0` training rows).
- **Excluded for label/schema noise:** `RileyCraig30/mcp-tool-poisoning-bench` (empty descriptions / noisy static flags), `CHAITANYABHARATHGOPU/mcp-tool-poisoning-eval` (templated synthetic filler), `ahsanayub/malicious-prompts` (mislabeled benign secret-key injections).
