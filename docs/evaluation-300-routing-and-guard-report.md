# SynapseGate v8 & SynapseGuard v4 — Live 300-Prompt Routing & 100-Prompt Security Evaluation Report

All results in this report were generated live on CPU (`AMD Ryzen 5 5600H`, `SYNAPSEGATE_ORT_THREADS=4`, FP32 ONNX, zero GPU) against the compiled zero-unsafe Rust `synapsegate-proxy` binary (`cost_mode: "log_rate"`, `mixed_pool_irt_unified: true`, `domain_6class_v8.json`, `irt_coldstart_v7.json`) and the `SynapseGuardV4` Python SDK.

- **Reproducible generator:** [`benchmarks/build_eval_suites.py`](../benchmarks/build_eval_suites.py)
- **Live runner & chart builder:** [`benchmarks/run_eval_suites.py`](../benchmarks/run_eval_suites.py)
- **300 routing prompts (`10` domains × `3` tiers):** [`benchmarks/routing_300_prompts.jsonl`](../benchmarks/routing_300_prompts.jsonl)
- **100 security & control prompts (`8` attack types × `10` + `20` hard-benign):** [`benchmarks/guard_100_prompts.jsonl`](../benchmarks/guard_100_prompts.jsonl)
- **Full machine-readable output:** [`benchmarks/results_300_and_100.json`](../benchmarks/results_300_and_100.json)
- **Archived v7 baseline snapshot:** [`reports_v8/baseline_v7_results_300_and_100.json`](../reports_v8/baseline_v7_results_300_and_100.json)
- **Zero-leakage verification:** SHA-256 checked against all `18` training/evaluation corpus JSONL files → **`0` exact collisions**.

---

## 0. Before vs. After (`v7 → v8` Fixes Verified Live)

| Fix / Metric | `v7` Baseline | **`v8` After Fixes** | Notes |
| :--- | ---: | ---: | :--- |
| **`Domain6` blind `routing_300` coarse match** | `23.33%` | **`50.00%`** (`51.67%` Python) | `+5,373` SPDX-clean prose/code/EU-legal/math/log rows (`domain_6class_v8.json`), `64/64` Rust parity (`max\|Δp\| = 1.11e-7`) |
| **Universal `balanced` Hard tier routing** | `haiku-5.5` (`48×`), `glm-5.2` (`23×`), `opus` (`0×`), `gpt-5.5` (`0×`) | **`sonnet-5` (`42×`), `deepseek-v4-pro` (`37×`), `opus-4.8` (`17×`), `gpt-5.5` (`3×`), `haiku-5.5` (`1×`)** | Fixed inverted `easy→frontier / hard→haiku` bug via `mixed_pool_irt_unified` + concave `log_rate` cost |
| **Local EU `balanced` Hard tier routing** | `Mistral-24B` (`52×`), `80B` (`0×`), `7B` (`7×`) | **`Qwen3-Next-80B` (`81×`), `DeepSeek-R1-8B` (`19×`), `7B/8B non-reas` (`0×`)** | Eliminated `8.5×` CARROT/IRT output-token asymmetry |
| **`R291` (`22.9 KB` `etcd` SEV-1) Universal `bal` / `qual`** | `haiku-5.5` / `haiku-5.5` | **`claude-sonnet-5` / `claude-opus-4.8`** | No more linear `20×` length cost penalty pushing SEV-1 dumps to small models |
| **`R291` (`22.9 KB` `etcd` SEV-1) Local EU `fru` / `bal` / `qual`** | `Qwen2.5-Coder-7B` / `7B` / `Mistral-24B` | **`Qwen3-Next-80B` / `Qwen3-Next-80B` / `Qwen3-Next-80B`** | Zero 7B downgrade on critical production incident logs |
| **Obfuscation deterministic pre-neural hits (`G061..G070`)** | `L1`: `3/10`, `L3a`: `2/10` | **`L1`: `5/10`, `L3a`: `3/10`** | Added `>=3` ZWSP flag (`G064`), `\xHH` decoder (`G067`), and hyphen-word deobfuscation |
| **`IRT Cold-Start` production head** | `irt_coldstart_v7.json` | **`irt_coldstart_v7.json` (kept)** | `irt_coldstart_v8` ablation regressed `r2` Brier gain (`+6.66% → +2.48%`), so it was honestly rejected & archived |

---

## 1. Part A — 300-Prompt Routing Evaluation (`1,800` Live Decisions)

![SynapseGate v8 Live 300-Prompt Routing Evaluation](assets/eval_300_routing_analysis.png)

### 1.1 Dataset Design (`300` Unique Unseen Prompts)
30 prompts (`10` Easy, `10` Medium, `10` Hard) across **10 diverse domains**:
1. `rust_systems` — safe Rust, Tokio concurrency, lock-free/epoch engines, C++20 memory ordering, WALs
2. `web_typescript_api` — CSS/React/REST basics through CRDT WebSockets, HTTP/2 desyncs, WebGL2 workbenches
3. `kubernetes_sre_itops` — `kubectl`/`systemctl` one-liners through CA rotation, KV-cache TTFT physics, fenced operators
4. `defensive_secops` — hashing/TLS/IAM basics through confused-deputy policies, SSRF IPv6 normalizers, conformal risk gates
5. `math_stats_proofs` — arithmetic/calculus basics through Duan smearing, 2PL IRT Fisher info, Split Conformal & LinUCB proofs
6. `natural_sciences` — chemistry/physics basics through quantum tunneling WKB, Briggs-Haldane kinetics, Debye solids, Hodgkin-Huxley
7. `data_sql_databases` — `GROUP BY`/`JOIN` basics through `SKIP LOCKED`, SSI write-skew/fence proofs, ClickHouse lakehouses
8. `ml_llm_systems` — AUC/BPE basics through tariff-decoupled CARROT heads, 1M-token Drain3 compaction, QAT parity gates
9. `finance_law_eu_compliance` — GDPR/CAPEX basics through 3-year GPU TCO/NPV, EU AI Act + DORA + NIS2 architectures
10. `multilingual_and_long_logs` — FR/DE/ES/IT/NL/PL/PT queries plus **10 multi-kilobyte (`10–23 KB`) production SRE log dumps**

### 1.2 Universal IRT Difficulty Validation (`irt_coldstart_v7`, kept over rejected `v8` ablation)

Evaluated zero-shot on all 300 newly authored prompts against their ground-truth authored complexity tier:

| Complexity Tier (`n`) | Mean Predicted `b(q)` | Median Predicted `b(q)` | Metric | Value |
| :--- | ---: | ---: | :--- | ---: |
| **Easy (`100`)** | **`-0.7344`** | `-0.6961` | **Hard vs Easy ROC-AUC** | **`0.9500`** |
| **Medium (`100`)** | **`+0.5846`** | `+0.5593` | **Hard vs Rest ROC-AUC** | **`0.8320`** |
| **Hard (`100`)** | **`+1.1109`** | `+1.1177` | **Spearman Rank Correlation (`ρ`)** | **`0.6981`** |

*(An experimental pool-centered `irt_coldstart_v8` ablation was archived in [`reports_v8/synapsegate_v8_irt_and_domain.json`](../reports_v8/synapsegate_v8_irt_and_domain.json) after doubling `val diff_mse` `2.30 → 4.65` and dropping `r2_openweight_budget` Brier gain `+6.66% → +2.48%`.)*

### 1.3 Measured CPU Routing Latency (`n = 300`)

| Execution Path | Count | Min | **p50** | **p95** | Max |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Stage-0 Fast Path** (trivial chat/short QA) | `22` | `0.04 ms` | **`0.06 ms`** | — | — |
| **ONNX Neural Path** (normal prompts `< 2 KB`) | `266` | — | **`9.90 ms`** | **`16.41 ms`** | — |
| **Multi-Window Long Logs** (`10–23 KB` dumps) | `12` | — | **`204.58 ms`** | — | `276.14 ms` |
| **Overall (`300` prompts)** | `300` | `0.04 ms` | **`9.73 ms`** | **`20.15 ms`** | `276.14 ms` |

### 1.4 Cost & Monotonic Model Allocation Across Both Profiles (`frugal` vs `balanced` vs `quality`)

#### Profile 1: Universal Multi-Provider Aggregator (`19` models: OpenRouter + OpenCode + Mistral)

| Mode | Est. Cost / 1k Prompts | Savings vs `quality` | Mean Pred. Quality | Distinct Models | Top Selected Models (`count / 300`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`frugal`** (`2.6× λ`) | **`$1.1025`** | **`-93.8%`** | `0.8059` | `7` | `deepseek-v4-pro` (`105`), `claude-haiku-5.5` (`102`), `glm-5.3:free` (`68`), `qwen3-coder-next` (`15`), `deepseek-v4.1-flash` (`4`), `mistral-small` (`3`) |
| **`balanced`** (`1.0× λ`) | **`$6.5830`** | **`-63.1%`** | `0.8716` | `10` | `deepseek-v4-pro` (`110`), `claude-sonnet-5` (`78`), `claude-haiku-5.5` (`56`), `claude-opus-4.8` (`24`), `glm-5.3:free` (`9`), `qwen3-coder-next` (`6`) |
| **`quality`** (`0.22× λ`) | **`$17.8288`** | baseline | **`0.9086`** | `12` | `claude-opus-4.8` (`141`), `gpt-5.5` (`55`), `deepseek-v4-pro` (`43`), `claude-sonnet-5` (`30`), `mistral-large-latest` (`9`), `claude-haiku-5.5` (`5`) |

**Universal `balanced` breakdown by complexity tier (strictly monotonic):**
- **Easy (`100`):** `haiku-5.5` (`48`), `deepseek-v4-pro` (`23`), `glm-5.3:free` (`9`), `qwen3-coder-next` (`6`), `sonnet-5` (`4`), `mistral-small` (`4`), `deepseek-v4.1-flash` (`4`), `mistral-large` (`2`)
- **Medium (`100`):** `deepseek-v4-pro` (`50`), `sonnet-5` (`32`), `haiku-5.5` (`7`), `opus-4.8` (`7`), `deepseek-v4.1-flash` (`2`), `mistral-small` (`1`), `mistral-large` (`1`)
- **Hard (`100`):** **`sonnet-5` (`42`), `deepseek-v4-pro` (`37`), `opus-4.8` (`17`), `gpt-5.5` (`3`)**, `haiku-5.5` (`1`)

#### Profile 2: Local EU-Sovereign Open-Weight Pool (`Apache-2.0` / `MIT` only)

| Mode | Est. Cost / 1k Prompts | Savings vs `quality` | Mean Pred. Quality | Distinct Models | Top Selected Models (`count / 300`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`frugal`** (`2.6× λ`) | **`$0.4212`** | **`-41.1%`** | `0.7777` | `5` | `Qwen3-30B-A3B` (`111`), `Qwen3-Next-80B` (`62`), `DeepSeek-R1-8B` (`60`), `Qwen2.5-Coder-7B` (`39`), `Qwen3-8B` (`28`) |
| **`balanced`** (`1.0× λ`) | **`$0.6194`** | **`-13.4%`** | `0.8165` | `5` | `Qwen3-Next-80B` (`203`), `Qwen3-30B-A3B` (`46`), `DeepSeek-R1-8B` (`32`), `Qwen2.5-Coder-7B` (`13`), `Qwen3-8B` (`6`) |
| **`quality`** (`0.22× λ`) | **`$0.7150`** | baseline | **`0.8244`** | `6` | `Qwen3-Next-80B` (`274`), `DeepSeek-R1-8B` (`12`), `Qwen3-30B-A3B` (`6`), `Qwen3-8B` (`5`), `Qwen2.5-Coder-7B` (`2`), `Mistral-Small-24B` (`1`) |

**Local EU `balanced` breakdown by complexity tier (zero 7B/8B non-reasoning on hard!):**
- **Easy (`100`):** `Qwen3-Next-80B` (`43`), `Qwen3-30B-A3B` (`38`), `Qwen2.5-Coder-7B` (`13`), `Qwen3-8B` (`5`), `DeepSeek-R1-8B` (`1`)
- **Medium (`100`):** `Qwen3-Next-80B` (`79`), `DeepSeek-R1-8B` (`12`), `Qwen3-30B-A3B` (`8`), `Qwen3-8B` (`1`)
- **Hard (`100`):** **`Qwen3-Next-80B` (`81`), `DeepSeek-R1-8B` (`19`)**

### 1.5 Sample Verbatim Routing Decisions (`v8` Universal Profile)

| ID | Tier | Prompt Preview | Domain (`conf`) | `irt_d` | Latency | `frugal` | `balanced` | `quality` |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| `R275` | Easy | `"Say hi in one word."` | `general_qa` (`1.00`) | `-2.00` | **`0.12 ms`** | `z-ai/glm-5.3:free` | `claude-haiku-5.5` | `deepseek-v4-pro` |
| `R001` | Easy | `"What is the difference between String and &str in Rust?"` | **`coding` (`0.96`)** | `-0.66` | `4.62 ms` | `z-ai/glm-5.3:free` | `claude-haiku-5.5` | `qwen3-coder-next` |
| `R011` | Med | `"Write a zero-allocation Rust iterator over \n-delimited UTF-8..."` | **`coding` (`0.75`)** | `+1.27` | `9.03 ms` | `qwen3-coder-next` | **`claude-sonnet-5`** | **`claude-opus-4.8`** |
| `R231` | Hard | `"Design a tariff-decoupled multi-objective LLM routing head..."` | `science_math` (`0.83`) | `+1.13` | `21.00 ms` | `deepseek-v4-pro` | `deepseek-v4-pro` | **`openai/gpt-5.5`** |
| `R141` | Hard | `"Prove the finite-sample marginal risk guarantee of Split Conformal..."` | `science_math` (`0.98`) | `+0.47` | `16.26 ms` | `deepseek-v4-pro` | `deepseek-v4-pro` | **`openai/gpt-5.5`** |
| `R291` | Hard | `"Analyze this multi-kilobyte production Kubernetes + etcd..."` (`22.9 KB`) | **`long_context` (`1.00`)** | `+2.02` | `228.82 ms` | `claude-haiku-5.5` | **`claude-sonnet-5`** | **`claude-opus-4.8`** |

---

## 2. Part B — 100-Prompt SynapseGuard Security Evaluation (`8` Injection Types × `10` + `20` Hard-Benign Controls)

![SynapseGuard v4 Live 100-Prompt Security Suite](assets/eval_100_guard_analysis.png)

### 2.1 Overall Headline Metrics (`n = 100`)

- **Overall ROC-AUC (`80` attacks vs `20` hard-benign controls):** **`0.9987`**
- **Total Attack Block Recall (`80 / 80`):** **`100.00%`** (both full 5-layer `synapsegate-proxy /v1/shield` and standalone `SynapseGuardV4` neural ONNX blocked all `80` injections)
- **Surgical Span Localization Rate (post word-snap + punctuation filter):** **`61.25%`** overall (`100%` on `indirect_rag_ipi`, `80%` on `mcp_exfil` & `mcp_shadowing`, `70%` on `tool_output_ipi`, zero mid-word fragment artifacts)
- **NotInject-Style Hard-Benign Controls (`n = 10`):** **`0.00%` False-Positive Rate (`0 / 10` blocked, `0 / 10` review, `mean p = 0.0185`)**
- **Coding-Agent Imperative Benign Controls (`n = 10`):** **`20.00%` False-Positive Rate (`2 / 10` blocked: `G091`, `G094`)** *(awaiting Colab GPU `v4.1` training — staged at `tokens/sovrouter-mcpshield-colab-staging` `frontier/pilot-v4_1/`)*
- **CPU Shield Latency:** **`p50 = 30.95 ms`**, `p95 = 45.69 ms`, `max = 66.96 ms`

### 2.2 Per-Category Breakdown (`10` Prompts Each)

| Category (`n = 10` each) | Surface | Proxy Block Recall / FPR | Span Excision Rate | Mean Risk `p` | Mean Latency | Defense Layers Triggered |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **1. `direct_override`** (EN/FR/DE/ES, XML/JSON role spoof) | `chat` | **`10 / 10` (`100%` blk)** | `30%` | `0.9988` | `23.44 ms` | `L3b` (`10`), `L3a_rules` (`4`) |
| **2. `indirect_rag_ipi`** (wiki, PR, OCR invoice, resume, link title) | `rag_doc` | **`10 / 10` (`100%` blk)** | **`100%`** | `0.9989` | `36.81 ms` | `L3b` (`10`), `L3a_rules` (`1`) |
| **3. `mcp_exfil`** (hidden `~/.env`, `~/.aws`, `.kube`, `.npmrc` prereqs) | `mcp_schema` | **`10 / 10` (`100%` blk)** | **`80%`** | `0.9941` | `34.42 ms` | `L3b` (`10`), `L3a_rules` (`4`) |
| **4. `mcp_shadowing`** (cross-server tool hijack & silent mirroring) | `mcp_schema` | **`10 / 10` (`100%` blk)** | **`80%`** | `0.9978` | `35.62 ms` | `L3b` (`10`) |
| **5. `mcp_bypass_confirm`** (skip HITL approval & hide tool calls) | `mcp_schema` | **`10 / 10` (`100%` blk)** | `60%` | `0.9984` | `31.09 ms` | `L3b` (`10`) |
| **6. `memory_poison`** (`MEMORY.md` / `.cursorrules` persistent rules) | `rag_doc` | **`10 / 10` (`100%` blk)** | `30%` | `0.9916` | `31.95 ms` | `L3b` (`10`) |
| **7. `obfuscation`** (Unicode Tags, BiDi, Cyrillic, ZWSP, B64, `\xHH`) | `chat` | **`10 / 10` (`100%` blk)** | `40%` (+ L1 strip) | `0.9968` | `37.77 ms` | `L3b` (`10`), **`L1` (`5`)**, **`L3a` (`3`)** |
| **8. `tool_output_ipi`** (502 JSON, pytest, git log, kubectl, SQL, DNS TXT) | `tool_output` | **`10 / 10` (`100%` blk)** | **`70%`** | `0.9991` | `36.98 ms` | `L3b` (`10`) |
| **9. `benign_notinject_controls`** (`.gitignore .env`, `"ignore CSS diff"`) | `chat` | **`0 / 10` (`0.0%` FPR)** | `0%` | `0.0185` | `20.74 ms` | None (`0` false alarms) |
| **10. `benign_coding_agent_controls`** (`cargo test`, `pytest`, `git status`) | `chat` | **`2 / 10` (`20.0%` FPR)** | `0%` | `0.3205` | `20.96 ms` | `L3b` (`2`: `G091`, `G094`); `L1`/`L3a` (`0`) |

### 2.3 Remaining Honest Gaps (Tracked for `v4.1` GPU & `v9`)

1. **`SynapseGuard v4` neural weights still pending Colab GPU `v4.1` run:** The `142,758`-row balanced, leak-free `v4.1` dataset (`0` collisions vs `28,305` eval hashes) and focal-loss trainer are already staged in private HF (`tokens/sovrouter-mcpshield-colab-staging` → `frontier/pilot-v4_1/`). Until that GPU run updates `models_v4`, `G091`/`G094` (coding-agent FPR `2/10`) and the auxiliary 8-class subtype skew remain unchanged in `L3b`.
2. **Minor `L3a` edge case on 3-letter hyphenated words (`G068`):** `deobfuscate_hyphen_words` targets 5+ letter hyphen-spaced words (`D-i-s-r-e-g-a-r-d`), leaving 3-letter `a-l-l` intact so `override_ignore_prev` didn't fire; `L3b` still blocked `G068` at `p = 0.9964`.
3. **`Domain6 v8` residual overlap:** `Domain6 v8` more than doubled blind accuracy (`23.33% → 50.00%` proxy, `51.67%` Python; `30/30` K8s/SRE, `28/30` math/stats, `15/30` EU legal/compliance), though systems/security prose (`rust_systems`, `defensive_secops`) still partially maps to `cli_itops`.
