#![forbid(unsafe_code)]

use crate::features::cheap_struct8;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use thiserror::Error;
use tokenizers::Tokenizer;

#[derive(Debug, Error)]
pub enum EncoderError {
    #[error("ort error: {0}")]
    Ort(String),
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid model artifact: {0}")]
    Artifact(String),
}

fn shared_ort_env() -> Result<&'static Environment, EncoderError> {
    static ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
    let res = ENV.get_or_init(|| ort::init().build().map_err(|e| e.to_string()));
    match res {
        Ok(env) => Ok(env),
        Err(msg) => Err(EncoderError::Ort(msg.clone())),
    }
}

fn file_sha256(path: &Path) -> Result<String, EncoderError> {
    let mut digest = Sha256::new();
    std::io::copy(&mut File::open(path)?, &mut digest)?;
    Ok(format!("{:x}", digest.finalize()))
}

/// Real compiled ONNX Runtime (`ort`) + HuggingFace `tokenizers` Transformer encoder.
/// Supports both BERT/Arctic (`[CLS]`/`[SEP]` + `token_type_ids`) and XLM-R/Granite
/// (`<s>`/`</s>`, no `token_type_ids`) automatically.
pub struct OnnxEncoder {
    pub(crate) onnx_sha256: String,
    pub(crate) tokenizer_sha256: String,
    session: Mutex<Session>,
    tokenizer: Tokenizer,
    has_token_type_ids: bool,
    bos_id: Option<u32>,
    eos_id: Option<u32>,
    pad_id: u32,
    pub prefix: String,
    pub max_len: usize,
}

impl OnnxEncoder {
    pub fn load(
        onnx_path: impl AsRef<Path>,
        tokenizer_path: impl AsRef<Path>,
        prefix: impl Into<String>,
        max_len: usize,
        intra_threads: usize,
    ) -> Result<Self, EncoderError> {
        let onnx_sha256 = file_sha256(onnx_path.as_ref())?;
        let tokenizer_sha256 = file_sha256(tokenizer_path.as_ref())?;
        let env = shared_ort_env()?;
        let mut tok = Tokenizer::from_file(tokenizer_path.as_ref())
            .map_err(|e| EncoderError::Tokenizer(e.to_string()))?;
        tok.with_truncation(None)
            .map_err(|e| EncoderError::Tokenizer(e.to_string()))?;
        tok.with_padding(None);

        let session = Session::builder(env)
            .map_err(|e| EncoderError::Ort(e.to_string()))?
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
            .map_err(|e| EncoderError::Ort(e.to_string()))?
            .with_intra_threads(intra_threads.max(1))
            .map_err(|e| EncoderError::Ort(e.to_string()))?
            .commit_from_file(onnx_path.as_ref())
            .map_err(|e| EncoderError::Ort(e.to_string()))?;

        let has_token_type_ids = session
            .inputs()
            .iter()
            .any(|i| i.name() == "token_type_ids");
        // Derive BOS/EOS directly from the tokenizer's configured post-processor so normal vocab
        // tokens like HTML `<s>`/`</s>` in Gemma-2/mmBERT never shadow `<bos>`/`<eos>`.
        let empty_specials: Vec<u32> = tok
            .encode("", true)
            .map(|e| e.get_ids().to_vec())
            .unwrap_or_default();
        let (bos_id, eos_id) = if empty_specials.len() >= 2 {
            (Some(empty_specials[0]), Some(*empty_specials.last().unwrap()))
        } else {
            let b = tok
                .token_to_id("<bos>")
                .or_else(|| tok.token_to_id("[CLS]"))
                .or_else(|| tok.token_to_id("<s>"));
            let e = tok
                .token_to_id("<eos>")
                .or_else(|| tok.token_to_id("[SEP]"))
                .or_else(|| tok.token_to_id("</s>"));
            (b, e)
        };
        let pad_id = tok
            .token_to_id("<pad>")
            .or_else(|| tok.token_to_id("[PAD]"))
            .unwrap_or(0);

        Ok(Self {
            onnx_sha256,
            tokenizer_sha256,
            session: Mutex::new(session),
            tokenizer: tok,
            has_token_type_ids,
            bos_id,
            eos_id,
            pad_id,
            prefix: prefix.into(),
            max_len: max_len.max(16),
        })
    }

    fn run_batch(&self, seqs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>, EncoderError> {
        let bsz = seqs.len();
        let ml = seqs.iter().map(|s| s.len()).max().unwrap_or(1).max(1);
        let mut ids = vec![self.pad_id as i64; bsz * ml];
        let mut mask = vec![0i64; bsz * ml];
        for (i, seq) in seqs.iter().enumerate() {
            for (j, &tok) in seq.iter().enumerate() {
                ids[i * ml + j] = tok as i64;
                mask[i * ml + j] = 1;
            }
        }

        let t_ids = Tensor::from_array(([bsz, ml], ids))
            .map_err(|e| EncoderError::Ort(e.to_string()))?;
        let t_mask = Tensor::from_array(([bsz, ml], mask))
            .map_err(|e| EncoderError::Ort(e.to_string()))?;

        let mut guard = self
            .session
            .lock()
            .map_err(|_| EncoderError::Ort("session mutex poisoned".into()))?;

        let outputs = if self.has_token_type_ids {
            let t_type = Tensor::from_array(([bsz, ml], vec![0i64; bsz * ml]))
                .map_err(|e| EncoderError::Ort(e.to_string()))?;
            guard
                .run(ort::inputs![
                    "input_ids" => t_ids,
                    "attention_mask" => t_mask,
                    "token_type_ids" => t_type,
                ])
                .map_err(|e| EncoderError::Ort(e.to_string()))?
        } else {
            guard
                .run(ort::inputs![
                    "input_ids" => t_ids,
                    "attention_mask" => t_mask,
                ])
                .map_err(|e| EncoderError::Ort(e.to_string()))?
        };

        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| EncoderError::Ort(e.to_string()))?;

        let mut out = Vec::with_capacity(bsz);
        if shape.len() == 3 {
            let seq_len = shape[1] as usize;
            let dim = shape[2] as usize;
            for i in 0..bsz {
                let start = i * seq_len * dim;
                let cls = &data[start..start + dim];
                let norm = cls.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-12);
                out.push(cls.iter().map(|&x| x / norm).collect());
            }
        } else if shape.len() == 2 {
            let dim = shape[1] as usize;
            for i in 0..bsz {
                let start = i * dim;
                let row = &data[start..start + dim];
                let norm = row.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-12);
                out.push(row.iter().map(|&x| x / norm).collect());
            }
        } else {
            return Err(EncoderError::Ort(format!(
                "unexpected ONNX output rank: {:?}",
                shape
            )));
        }
        Ok(out)
    }

    fn wrap_special(&self, chunk: &[u32]) -> Vec<u32> {
        let mut seq = Vec::with_capacity(chunk.len() + 2);
        if let Some(b) = self.bos_id {
            seq.push(b);
        }
        seq.extend_from_slice(chunk);
        if let Some(e) = self.eos_id {
            seq.push(e);
        }
        seq
    }

    const MAX_ENCODER_INPUT_CHARS: usize = 65_536;

    /// Caps hostile multi-megabyte inputs on valid UTF-8 char boundaries (preserving both head and tail
    /// halves) before running BPE/WordPiece tokenization so a single request cannot DoS CPU memory.
    fn bounded_head_tail(text: &str) -> std::borrow::Cow<'_, str> {
        if text.len() <= Self::MAX_ENCODER_INPUT_CHARS {
            return std::borrow::Cow::Borrowed(text);
        }
        let half = Self::MAX_ENCODER_INPUT_CHARS / 2;
        let mut head_end = half.min(text.len());
        while head_end > 0 && !text.is_char_boundary(head_end) {
            head_end -= 1;
        }
        let mut tail_start = text.len().saturating_sub(half);
        while tail_start < text.len() && !text.is_char_boundary(tail_start) {
            tail_start += 1;
        }
        let mut out = String::with_capacity(head_end + (text.len() - tail_start) + 5);
        out.push_str(&text[..head_end]);
        out.push_str("\n...\n");
        out.push_str(&text[tail_start..]);
        std::borrow::Cow::Owned(out)
    }

    /// Head+tail multi-window encoding matching `OnnxMultiWindowEncoder.encode_texts` 1:1.
    /// Returns `(embedding[D], struct8[8], raw_token_count)`.
    pub fn encode_multi_window(&self, text: &str) -> Result<(Vec<f32>, [f32; 8], usize), EncoderError> {
        let bounded = Self::bounded_head_tail(text);
        let prefixed = if self.prefix.is_empty() {
            bounded.as_ref().to_string()
        } else {
            format!("{}{}", self.prefix, bounded.as_ref())
        };
        let enc = self
            .tokenizer
            .encode(prefixed.as_str(), false)
            .map_err(|e| EncoderError::Tokenizer(e.to_string()))?;
        let raw_ids = enc.get_ids();
        let tok_count = raw_ids.len();
        let struct8 = cheap_struct8(text, tok_count);
        let inner_cap = self.max_len.saturating_sub(2).max(1);

        if raw_ids.len() <= inner_cap {
            let seq = self.wrap_special(raw_ids);
            let mut embs = self.run_batch(&[seq])?;
            Ok((embs.remove(0), struct8, tok_count))
        } else {
            let head = self.wrap_special(&raw_ids[..inner_cap]);
            let tail = self.wrap_special(&raw_ids[raw_ids.len() - inner_cap..]);
            // Run each window at batch_size=1 so DynamicQuantizeLinear INT8 scales are 100% batch-invariant!
            let e_head = self.run_batch(&[head])?.remove(0);
            let e_tail = self.run_batch(&[tail])?.remove(0);
            let dim = e_head.len();
            let mut avg = vec![0.0f32; dim];
            for d in 0..dim {
                avg[d] = 0.5 * e_head[d] + 0.5 * e_tail[d];
            }
            let norm = avg.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-12);
            for v in &mut avg {
                *v /= norm;
            }
            Ok((avg, struct8, tok_count))
        }
    }

    /// Sliding-window chunk encoding matching `SlidingWindowGraniteONNX.encode_with_windows` 1:1.
    pub fn encode_sliding_windows(
        &self,
        text: &str,
        max_len: usize,
        stride: usize,
        max_windows: usize,
    ) -> Result<Vec<Vec<f32>>, EncoderError> {
        let bounded = Self::bounded_head_tail(text);
        let enc = self
            .tokenizer
            .encode(bounded.as_ref(), false)
            .map_err(|e| EncoderError::Tokenizer(e.to_string()))?;
        let raw_ids = enc.get_ids();
        let inner = max_len.saturating_sub(2).max(1);
        let step = stride.max(1);
        let max_w = max_windows.max(1);

        let chunks: Vec<&[u32]> = if raw_ids.len() <= inner {
            vec![raw_ids]
        } else {
            let mut starts: Vec<usize> = (0..=raw_ids.len().saturating_sub(inner))
                .step_by(step)
                .collect();
            if starts.is_empty() {
                starts.push(0);
            }
            if starts.last().copied().unwrap_or(0) + inner < raw_ids.len() {
                starts.push(raw_ids.len() - inner);
            }
            if starts.len() > max_w {
                // Match `np.linspace(0, len(starts) - 1, max_windows, dtype=int)`
                let n = starts.len();
                let mut picked = Vec::with_capacity(max_w);
                for k in 0..max_w {
                    let idx = if max_w == 1 {
                        0
                    } else {
                        ((k as f64) * ((n - 1) as f64) / ((max_w - 1) as f64)).floor() as usize
                    };
                    picked.push(starts[idx.min(n - 1)]);
                }
                starts = picked;
            }
            starts
                .into_iter()
                .map(|s| &raw_ids[s..(s + inner).min(raw_ids.len())])
                .collect()
        };

        let mut out = Vec::with_capacity(chunks.len());
        for c in chunks {
            let seq = self.wrap_special(c);
            out.push(self.run_batch(&[seq])?.remove(0));
        }
        Ok(out)
    }

    /// Runs a direct-logit ONNX guard (e.g., GuardV3 `mmBERT-small` dual global+token-evidence ONNX
    /// whose first output is 1D `[B]` combined logit) over sliding windows and returns the max logit.
    pub fn score_sliding_windows_direct(
        &self,
        text: &str,
        max_len: usize,
        stride: usize,
        max_windows: usize,
    ) -> Result<f64, EncoderError> {
        let bounded = Self::bounded_head_tail(text);
        let enc = self
            .tokenizer
            .encode(bounded.as_ref(), false)
            .map_err(|e| EncoderError::Tokenizer(e.to_string()))?;
        let raw_ids = enc.get_ids();
        let inner = max_len.saturating_sub(2).max(1);
        let step = stride.max(1);
        let max_w = max_windows.max(1);

        let chunks: Vec<&[u32]> = if raw_ids.len() <= inner {
            vec![raw_ids]
        } else {
            let mut starts: Vec<usize> = (0..=raw_ids.len().saturating_sub(inner))
                .step_by(step)
                .collect();
            if starts.is_empty() {
                starts.push(0);
            }
            if starts.last().copied().unwrap_or(0) + inner < raw_ids.len() {
                starts.push(raw_ids.len() - inner);
            }
            if starts.len() > max_w {
                let n = starts.len();
                let mut picked = Vec::with_capacity(max_w);
                for k in 0..max_w {
                    let idx = if max_w == 1 {
                        0
                    } else {
                        ((k as f64) * ((n - 1) as f64) / ((max_w - 1) as f64)).floor() as usize
                    };
                    picked.push(starts[idx.min(n - 1)]);
                }
                starts = picked;
            }
            starts
                .into_iter()
                .map(|s| &raw_ids[s..(s + inner).min(raw_ids.len())])
                .collect()
        };

        let mut max_logit = f64::NEG_INFINITY;
        for c in chunks {
            let seq = self.wrap_special(c);
            let ml = seq.len().max(1);
            let ids: Vec<i64> = seq.iter().map(|&t| t as i64).collect();
            let mask = vec![1i64; ml];
            let t_ids = Tensor::from_array(([1usize, ml], ids))
                .map_err(|e| EncoderError::Ort(e.to_string()))?;
            let t_mask = Tensor::from_array(([1usize, ml], mask))
                .map_err(|e| EncoderError::Ort(e.to_string()))?;
            let mut guard = self
                .session
                .lock()
                .map_err(|_| EncoderError::Ort("session mutex poisoned".into()))?;
            let outputs = guard
                .run(ort::inputs![
                    "input_ids" => t_ids,
                    "attention_mask" => t_mask,
                ])
                .map_err(|e| EncoderError::Ort(e.to_string()))?;
            let (_shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| EncoderError::Ort(e.to_string()))?;
            let val = data
                .first()
                .copied()
                .ok_or_else(|| EncoderError::Ort("empty direct-logit ONNX output".into()))?
                as f64;
            if val > max_logit {
                max_logit = val;
            }
        }
        Ok(max_logit)
    }
}
