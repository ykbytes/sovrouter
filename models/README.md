# Models & Registries

Small JSON artifacts and test fixtures ship directly in this Git repository so the pure-Rust router builds, verifies parity, and serves immediately after `git clone`. Large neural ONNX weights live on Hugging Face Hub at [`tokens/sovrouter`](https://huggingface.co/tokens/sovrouter) (Apache-2.0 code/weights; see dataset SPDX note in [`../MODEL_CARD.md`](../MODEL_CARD.md)).

## Included in Git (`models/`)

| File | Size | Purpose |
| :--- | ---: | :--- |
| `b2_v3_tfidf_logreg.json` | `1.17 MB` | Pure-Rust `20K`-vocab TF-IDF + LogisticRegression difficulty scorer |
| `b6_v3_lgbm_stack.json` | `1.20 MB` | Pure-Rust `395`-tree LightGBM + PAVA isotonic stack (`58.7 µs` p50, `1.11e-16` parity) |
| `b6_v3_parity_fixture.json` | `165 KB` | `200`-prompt Python↔Rust numerical parity verification fixture |
| `model_profiles_sprout_v4.json` | `12 KB` | `14`-model empirical benchmark fixture from Sprout train split (ready for `--registry`) |
| `model_profiles_openweight_2026.json` | `~65 KB` | `80`-model live Dec 2026 open-weight catalog across `19` families (Mistral 5/4/Small 4/Ministral 3, Qwen4, DeepSeek V4.1, Gemma 4, Nemotron 3.5, `gpt-oss`, GLM-5.3, Kimi K3.2, MiniMax, Granite 4.2, Phi-4, MiMo-V2.6, HY4.1, Step-5, INTELLECT-4, LFM3, Solar Pro 4, plus `eu_blocked` Llama 4 & Codestral) |
| `model_profiles_eu_openrouter_v4.json` | `~40 KB` | `50`-model strict unmodified Apache-2.0 / MIT open-weight catalog (deduped, zero closed APIs) |

> **Important:** `model_profiles_sprout_v4.json` is an **empirical benchmark fixture**. Before production EU deployment, verify each model's license and set `eu_license_ok` explicitly.

## Neural Weights on Hugging Face (`tokens/sovrouter`)

Download the promoted FP32 fused encoder (`ettin-68m` v4 fused, `256` tokens + `39` full-prompt scalars, `273.15 MB`, `test_auc = 0.8810`, `ECE = 0.0158`, CRC 3/3 PASS):

```bash
pip install huggingface_hub
hf download tokens/sovrouter \
  --include "onnx/ettin-68m-v4-fused/*" \
  --local-dir models/hf
```

> **Note on INT8 quantization:** Post-training dynamic INT8 (`69.07 MB`) dropped correlation below the strict promotion bar (`r = 0.9074–0.9301 < 0.99`, even with 20 FP32-protected nodes). It is **not** shipped in the default promoted directory; true Quantization-Aware Training (QAT) is on the `v5` roadmap.
