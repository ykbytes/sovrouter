# EU-Sovereign Open-Weight Model Pool (Tiers 0-3)

## 1. System-One 2026 audit (encoder path)
- Non-generative System-One encoders (single forward-pass) eliminate JSON decode errors and shift control to calibrated thresholds (Brier/ECE + CRC). Hosted Jev flipped 32.5% on option rewording; 27B open checkpoints (GLiDE-27B, Vega-27B) need 15.4-52 GB VRAM & 51.5-123 ms GPU latency -> offline teacher only, NOT CPU hot path.
- Candidate encoders <=150M verified above (Ettin 32/68/150M, Granite R2 small 47.7M, bge-small 33.4M, mmBERT-small, ModernBERT-base 149.7M).

## 2. The 1/W Law (arXiv:2603.17280, NeurIPS 2026)
- Concurrency halves as context doubles: 4K fits 256 seqs / ~17.6 tok/W on H100 vs 64K 16 seqs / ~1.5 tok/W. Two-pool context-length routing (<=4K-8K vs 32K-128K) yields ~2.5x tok/W — larger than H100->B200 hardware jump (~1.7x). Engineering hook: route by context band, not just model size.

## 3. Tier table (VRAM Q4/FP8/BF16, analytical)

| Tier | Role | Example models | Q4 (GB) | FP8 (GB) | BF16 (GB) | Notes |
|---|---|---|---|---|---|---|
| 0 | CPU/Nano | Qwen3-4B, SmolLM3-3B, Granite 4.0 Micro/H-Micro/H-Tiny, Gemma 4 E2B/E4B, Phi-4-mini (MIT), Ministral-3-3B | 2.5-4 | 4-8 | 8-16 | CPU hot path OK |
| 1 | Fast Workhorse | Qwen3.5-9B, Qwen3-8B/14B, Gemma 4 12B, gpt-oss-20b (20.9B/3.6B active MXFP4, Apache-2.0), Ministral-3-8B/14B, Granite-4.1-8B | 5-9 | 9-18 | 16-28 | default serving |
| 2 | Mid Engineering | Qwen3.8-27B (3:1 DeltaNet, 64KB/tok KV FP16), Qwen3-30B-A3B, Gemma 4 31B/26B-A4B, Devstral-Small-2-24B-2512, GLM-4.7-Flash | 14-18 | 24-32 | 48-64 | engineering tasks |
| 3 | Sovereign Frontier | DeepSeek-V4.1-Flash/V4-Flash/V4-Pro (MIT), Qwen3-235B-A22B, Qwen3.5-397B-A17B, Mistral-Small-4 119B-A6B, gpt-oss-120b, Nemotron 3.5 (OpenMDW-1.1 legal check) | 80-140 | 120-200 | 240-400 | frontier only |

## 4. EU exclusions (hard-blocked)
- Llama 4 & Llama 3.2 vision: EU multimodal restriction (Llama Community license) -> excluded.
- Codestral 22B: MNPL -> excluded.
- Jina v3: CC BY-NC -> excluded.
- MiniMax: custom non-commercial default -> excluded.
- Kimi K3: custom -> excluded.
- TensorZero: archived June 2026 -> do NOT adopt.
- trufflehog: AGPL -> excluded.
- OpenRCA telemetry: CC BY-NC 4.0 -> eval-only lockbox.
- OpsEval released 20% QA subset: CC BY-NC 4.0 -> eval-only.

## 5. Quantization floor
- INT4/Q4_K_M degrades code/tool/schema 2-5x more than MMLU (arXiv:2411.02355). Strict schema/tool/CLI requires FP8/Q8_0 or Q5_K_M minimum. Tier-0 small models may use Q4 only for non-strict workloads.

## 6. Mermaid serving diagram

```mermaid
flowchart LR
  U[User request] --> S0[Stage-0 rules+GBDT]
  S0 -->|feasible set| S1[Stage-1 ONNX encoder]
  S1 -->|calibrated p_solve| UTL[Utility U(r)]
  UTL -->|hard filters: floor/budget/latency| PICK[Pick replica]
  PICK --> T0[Tier-0 CPU]
  PICK --> T1[Tier-1 GPU fast]
  PICK --> T2[Tier-2 GPU mid]
  PICK --> T3[Tier-3 frontier]
  T0 & T1 & T2 & T3 --> OUT[Response]
  OUT --> LOG[HMAC-16 audit (no raw prompts)]
```

## 7. Warm KV beats blind tier downgrade
- Downgrading a multi-turn SRE follow-up holding a 32K warm prefix on Tier-2 to a cold Tier-1 adds ~77x TTFT (3250ms vs 42ms) and ~3.3x Joules (1727J vs 525J) [ANALYTICAL]. Route by warm-prefix affinity first.

## 8. Multi-LoRA caveat (arXiv:2612.25800)
- vLLM native LoRA runs 20-25% slower even at 1 adapter; excessive --max-loras displaces KV blocks. Use LoRA for domain/tenant adapters over one Tier-1/2 base, never as substitute for small Tier-0/1 models.
