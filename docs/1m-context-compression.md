# 1M-Token Context Compression & Small-GPU Fast Routing — Live-Verified SOTA (`v2`)

> **Verification note:** Every arXiv ID listed below was verified against `arxiv.org` search results on `2026-12-26`. Speedups and compression ratios are explicitly labeled as *author-reported* (external papers) vs. *measured in this repo* (`reports/*.json`).

## 1. Pre-Input Context & Token Compression (Before Downstream LLM Prefill)

| System | Primary Citation | Mechanism | Author-Reported / Target Effect | Sovereign Small-GPU / CPU Fit |
| :--- | :--- | :--- | :--- | :--- |
| **LLMLingua-2** | Pan et al., [arXiv:2403.12968](https://arxiv.org/abs/2403.12968) | Data-distilled bidirectional encoder token classification (`keep` / `drop` probability) | 2×–5× task-agnostic compression on LongBench / ZeroScrolls | Excellent: runs fast on 1× L4 (`bf16`) or CPU INT8 (`ettin-32m` / `XLM-RoBERTa`) |
| **Provence** | Chirkova et al. (NAVER LABS Europe, ICLR 2025), [arXiv:2501.16214](https://arxiv.org/abs/2501.16214) | Query-aware sentence/context pruning via sequence labeling | High-precision RAG pruning with minimal QA drop | Excellent: EU-origin research, fast small encoder for runbooks/docs |
| **LongCodeZip** | Shi et al., [arXiv:2510.00446](https://arxiv.org/abs/2510.00446) | Dual-stage coarse function-level ranking + fine block-level conditional-perplexity selection | Preserves code structure & dependencies while shrinking long code contexts | High priority for IaC / Helm / Terraform / Python / Rust SRE prompts |
| **Streaming Drain3 + Anomaly-Delta** | Heuristic template clustering (in-repo `sovrouter-sanitize` & `data_pipeline/drain3_normalize.py`) | Mask IPv4/UUID/timestamps/hex/digits; collapse duplicate templates with `[xN]` counts; retain `ERROR`/`FATAL`/`SEV-1`/anomalies verbatim | Measured locally on noisy Kubernetes logs (see `reports/bench_1m.json`) | Sub-10 ms on 4 MB in pure Rust, zero GPU required |

## 2. Linear-Time & Hierarchical Chunk Routing for 1M Tokens on Small GPUs

| System | Primary Citation | Mechanism | Key Advantage for 1M Tokens |
| :--- | :--- | :--- | :--- |
| **InfiniteHiP** | Lee et al., [arXiv:2502.08910](https://arxiv.org/abs/2502.08910) | Modular training-free hierarchical chunk pruning + dynamic RoPE + host-memory KV offload | Up to **3M tokens on a single GPU** (~7.2× decode speedup, author-reported) |
| **RAMba (HSA)** | Hu et al. (NeurIPS), [arXiv:2504.16795](https://arxiv.org/abs/2504.16795) | Hardware-aligned Hierarchical Sparse Attention over Mamba-2 chunks | Near-constant memory footprint with random-access long-context recall (author-reported up to 64M) |
| **LongMamba** | Ye et al. (Georgia Tech / NVIDIA), [arXiv:2504.16053](https://arxiv.org/abs/2504.16053) | Training-free token filtering on Mamba global hidden channels | Mitigates SSM memory decay without retraining |
| **Gated DeltaNet** | Yang et al. (ICLR 2025), [arXiv:2412.06464](https://arxiv.org/abs/2412.06464) | Combines Mamba-2 exponential gating (erase) with delta update rule (precise write) | Chunkwise parallel $O(L)$ training & constant recurrent state |
| **Gated DeltaNet-2** | Hatamizadeh, Choi, Kautz (NVIDIA, May 2026), [arXiv:2605.22791](https://arxiv.org/abs/2605.22791) | Decouples channel-wise erase ($b_t$) and write ($w_t$) gates in linear attention | Top-tier sub-2B linear-attention retrieval (RULER/NIAH, author-reported) |
| **Hymba** | Dong et al. (ICLR 2025), [arXiv:2411.13676](https://arxiv.org/abs/2411.13676) | Hybrid-head parallel attention + SSM inside each layer + meta-tokens + cross-layer KV sharing | Beats larger pure Transformers on accuracy & compact cache footprint |

## 3. Serving-Side 1M-Token Acceleration & KV-Cache Compression

| Layer | System | Primary Citation | Author-Reported Effect |
| :--- | :--- | :--- | :--- |
| **Head-level KV Split** | **DuoAttention** | Xiao et al., [arXiv:2410.10819](https://arxiv.org/abs/2410.10819) | Retrieval heads keep full KV; streaming heads keep constant sink/local KV (enables 3.3M ctx on single GPU w/ quant) |
| **Sparse Prefill Kernels** | **MInference 1.0** | Jiang et al., [arXiv:2407.02490](https://arxiv.org/abs/2407.02490) | Structural A-shape / Vertical-Slash / Block-Sparse kernels; up to 10× prefill speedup at 1M tokens |
| **Dynamic Sparse Prefill** | **FlexPrefill** | Lai et al., [arXiv:2502.20766](https://arxiv.org/abs/2502.20766) | Context-aware Jensen-Shannon divergence head sparsity switching in real time |
| **Antidiagonal Block Sparse** | **XAttention** | Xu et al., [arXiv:2503.16428](https://arxiv.org/abs/2503.16428) | Antidiagonal sum proxy for block importance; up to 13.5× attention speedup |
| **Two-Stage KV Eviction** | **RocketKV** | Behnam et al., [arXiv:2502.14051](https://arxiv.org/abs/2502.14051) (ICML) | Coarse SnapKV++ permanent eviction + fine hybrid sparse attention |
| **Query-Agnostic KV Zip** | **KVzip / Fast KVzip / KVzap** | Kim et al., [arXiv:2505.23416](https://arxiv.org/abs/2505.23416) (NeurIPS Oral), [arXiv:2601.17668](https://arxiv.org/abs/2601.17668); Jegou et al., [arXiv:2601.07891](https://arxiv.org/abs/2601.07891) | Context-reconstruction / gated KV eviction reusable across multi-turn queries (3×–4× compression, ~2× decode speedup) |
| **Decoupled Prefill/KV** | **FastKV** | Jo et al., [arXiv:2502.01068](https://arxiv.org/abs/2502.01068) | Token-Selective Propagation (TSP) decouples prefill reduction from decode KV budget |
| **Sink & Pyramidal Eviction** | **SnapKV** / **PyramidKV** | Li et al., [arXiv:2404.14469](https://arxiv.org/abs/2404.14469) / Cai et al., [arXiv:2406.02069](https://arxiv.org/abs/2406.02069) | Observation-window clustering & layer-wise pyramidal cache allocation |
| **Position-Independent Reuse** | **CacheBlend** / **EPIC** / **CacheGen** | Yao et al., [arXiv:2405.16444](https://arxiv.org/abs/2405.16444) (EuroSys) / Hu et al., [arXiv:2410.15332](https://arxiv.org/abs/2410.15332) / Liu et al., [arXiv:2310.07240](https://arxiv.org/abs/2310.07240) | Non-contiguous chunk KV fusion (LegoLink / selective boundary recompute) & bitstream KV streaming |

## 4. Concrete Two-Path Design Implemented in `sovereign-aiops-router-v2`

```mermaid
flowchart LR
    In["Request (32..1M tok / 4 MB)"] --> S0A["Stage 0A (Pure Rust O(n))<br/>LazyLock Aho-Corasick full-byte scan<br/>SEV-1 / typed secrets / injection / CLI"]
    S0A --> C["Drain3 [xN] Collapse +<br/>LongCodeZip Structural Compaction"]
    C --> Slice["slice_head_tail_utf8()<br/>(BEFORE tokenization!)"]
    Slice --> S0B["Stage 0B (Pure Rust)<br/>B2_tfidf_logreg + Hard Floors"]
    S0B -->|"Optional small GPU<br/>(1x L4 bf16)"| S1["Stage 1 (Batched Chunk Encoder)<br/>B<=32 x 512 tok salience + token-keep<br/>+ 10-head CORAL/CRC + B2 stack"]
    S0B --> D["Unified Decision<br/>Pool (short<=8K / long>8K)<br/>+ enable_thinking + budget cap"]
    S1 --> D
    D --> P["Axum 0.8 Zero-Copy SSE Proxy<br/>-> vLLM / SGLang + DuoAttention / MInference / RocketKV"]
```

### Why This Beats Naive Truncation or Naive Full-1M Encoders
1. **Zero blind spot:** Every single byte of a 4 MB prompt passes through pre-compiled `LazyLock` `Aho-Corasick` (`SEV-1`, destructive CLI, prompt injection, typed secrets).
2. **Real compression before LLM prefill:** Noisy Kubernetes logs collapse via Drain3 `[xN]` templates (while preserving every anomaly verbatim); code/IaC compacts structurally around function signatures, headers, diffs, and query terms.
3. **Sub-millisecond Stage-0 + real small-GPU Stage-1:** `B2_tfidf_logreg` (measured `0.7933` AUC in v1 at `0.0006 ms/q` CPU) handles routine short prompts instantly in pure Rust; `select_salient_chunks()` feeds up to `K <= 32` salient 512-tok chunks in **one** batched GPU pass on `1× L4 24 GB` instead of quadratic 1M-token attention.
4. **Honest serving separation:** Serving-side KV compression (`DuoAttention`, `MInference`, `RocketKV`, `LMCache/CacheBlend`) is emitted as documented engine directives for downstream `vLLM`/`SGLang` pools — **never** misrepresented as measured inside the proxy without live GPU serving telemetry.
