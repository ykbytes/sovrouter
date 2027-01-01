#![forbid(unsafe_code)]
//! Zero-buffer SSE streaming usage & TTFT tap.
//!
//! Wraps an `axum::body::Body` implementing `HttpBody<Data = Bytes, Error = axum::Error>`,
//! forwarding every chunk untouched immediately while peeking the first-chunk TTFT and
//! trailing OpenAI/Responses `usage` JSON (`prompt_tokens`/`completion_tokens` or
//! `input_tokens`/`output_tokens`).

use axum::body::{Body, Bytes, HttpBody};
use axum::Error as AxumError;
use serde_json::Value;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;
use synapsegate_core::{AuditEntry, ModelProfile};

use crate::{AppState, persist_bandit_async, unix_ms};

const MAX_TAIL_BYTES: usize = 8192;

pub struct StreamTapMeta {
    pub state: Arc<AppState>,
    pub endpoint: &'static str,
    pub tenant: String,
    pub salt_gen: u64,
    pub prompt_hmac: String,
    pub profile: ModelProfile,
    pub baseline_profile: Option<ModelProfile>,
    pub domain: String,
    pub shield_action: String,
    pub propensity: f64,
    pub request_id: String,
    pub preset: Option<String>,
    pub rule_matched: Option<String>,
    pub thinking_mode: String,
    pub guard_mode: String,
    pub est_prompt_tokens: usize,
    pub est_completion_tokens: usize,
    pub status_code: u16,
    pub is_success: bool,
    pub t0: Instant,
}

pub struct StreamTapBody {
    inner: Body,
    meta: Option<StreamTapMeta>,
    first_chunk_at: Option<Instant>,
    tail: Vec<u8>,
    saw_bytes: usize,
}

impl StreamTapBody {
    pub fn new(inner: Body, meta: StreamTapMeta) -> Self {
        Self {
            inner,
            meta: Some(meta),
            first_chunk_at: None,
            tail: Vec::with_capacity(1024),
            saw_bytes: 0,
        }
    }

    fn record_chunk(&mut self, data: &Bytes) {
        if data.is_empty() {
            return;
        }
        if self.first_chunk_at.is_none() {
            let now = Instant::now();
            self.first_chunk_at = Some(now);
            if let Some(ref meta) = self.meta {
                let ttft_ms = now.duration_since(meta.t0).as_secs_f64() * 1000.0;
                meta.state.latency.record_ttft(&meta.profile.id, ttft_ms);
                meta.state.metrics.observe_ttft_ms(ttft_ms);
            }
        }
        self.saw_bytes = self.saw_bytes.saturating_add(data.len());
        // Keep only the trailing window where OpenAI `stream_options.include_usage` emits usage.
        if data.len() >= MAX_TAIL_BYTES {
            self.tail.clear();
            self.tail
                .extend_from_slice(&data[data.len() - MAX_TAIL_BYTES..]);
        } else {
            let overflow = (self.tail.len() + data.len()).saturating_sub(MAX_TAIL_BYTES);
            if overflow > 0 {
                self.tail.drain(..overflow);
            }
            self.tail.extend_from_slice(data);
        }
    }

    fn finalize(&mut self) {
        let Some(meta) = self.meta.take() else {
            return;
        };
        let elapsed_secs = meta.t0.elapsed().as_secs_f64();
        let total_ms = elapsed_secs * 1000.0;
        let ttft_ms = self
            .first_chunk_at
            .map(|ts| ts.duration_since(meta.t0).as_secs_f64() * 1000.0);

        let (pt, ct) = parse_sse_usage(
            &self.tail,
            meta.est_prompt_tokens,
            if self.saw_bytes > 0 {
                // Rough fallback when upstream ignores `include_usage`: ~4 bytes per JSON chunk token slice.
                meta.est_completion_tokens
            } else {
                0
            },
        );

        let (obs_cost, saved_usd) = if meta.is_success {
            let cost = meta.profile.estimate_cost_usd(pt, ct);
            let base_cost = meta
                .baseline_profile
                .as_ref()
                .map(|b| b.estimate_cost_usd(pt, ct))
                .unwrap_or(cost);
            let saved = (base_cost - cost).max(0.0);
            meta.state.budget.record_spend(&meta.tenant, cost);
            meta.state.metrics.add_cost_usd(cost);
            meta.state.metrics.add_cost_saved_usd(saved);
            meta.state.bandit.update(&meta.profile.id, 1.0, cost);
            if let Some(first) = self.first_chunk_at {
                let gen_secs = meta.t0.elapsed().saturating_sub(first.duration_since(meta.t0)).as_secs_f64();
                if gen_secs >= 0.02 && ct > 0 {
                    meta.state
                        .latency
                        .record_tps(&meta.profile.id, (ct as f64) / gen_secs);
                }
            }
            persist_bandit_async(&meta.state);
            (cost, saved)
        } else {
            meta.state.bandit.update(&meta.profile.id, 0.0, 0.0);
            persist_bandit_async(&meta.state);
            (0.0, 0.0)
        };

        meta.state
            .metrics
            .inc_request(meta.endpoint, meta.status_code);
        meta.state.audit.push(AuditEntry {
            timestamp_unix_ms: unix_ms(),
            tenant_id: meta.tenant,
            salt_generation: meta.salt_gen,
            prompt_hmac: meta.prompt_hmac,
            endpoint: meta.endpoint.into(),
            selected_model: meta.profile.id,
            domain: meta.domain,
            shield_action: meta.shield_action,
            propensity: meta.propensity,
            estimated_cost_usd: obs_cost,
            latency_ms: total_ms,
            request_id: meta.request_id,
            preset: meta.preset,
            rule_matched: meta.rule_matched,
            thinking_mode: Some(meta.thinking_mode),
            saved_usd,
            ttft_ms,
            cache_hit: false,
            escalated: false,
            guard_mode: Some(meta.guard_mode),
            feedback: None,
        });
    }
}

impl Drop for StreamTapBody {
    fn drop(&mut self) {
        self.finalize();
    }
}

impl HttpBody for StreamTapBody {
    type Data = Bytes;
    type Error = AxumError;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
        match Pin::new(&mut self.inner).poll_frame(cx) {
            Poll::Ready(Some(Ok(frame))) => {
                if let Some(data) = frame.data_ref() {
                    self.record_chunk(data);
                }
                Poll::Ready(Some(Ok(frame)))
            }
            Poll::Ready(Some(Err(e))) => {
                self.finalize();
                Poll::Ready(Some(Err(e)))
            }
            Poll::Ready(None) => {
                self.finalize();
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }
}

/// Extracts `(prompt_tokens, completion_tokens)` from trailing SSE `data: {...}` lines.
/// Supports both Chat Completions (`usage.prompt_tokens`/`completion_tokens`) and
/// Responses API (`response.usage.input_tokens`/`output_tokens`).
pub fn parse_sse_usage(tail: &[u8], fallback_pt: usize, fallback_ct: usize) -> (usize, usize) {
    let text = String::from_utf8_lossy(tail);
    let mut pt = fallback_pt;
    let mut ct = fallback_ct;
    let mut found = false;
    for line in text.lines().rev() {
        let trimmed = line.trim();
        let Some(payload) = trimmed.strip_prefix("data:").map(str::trim) else {
            continue;
        };
        if payload.is_empty() || payload == "[DONE]" {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(payload) else {
            continue;
        };
        let usage = val
            .get("usage")
            .filter(|u| u.is_object())
            .or_else(|| val.get("response").and_then(|r| r.get("usage")).filter(|u| u.is_object()));
        if let Some(u) = usage {
            if let Some(p) = u
                .get("prompt_tokens")
                .or_else(|| u.get("input_tokens"))
                .and_then(|v| v.as_u64())
            {
                pt = p as usize;
                found = true;
            }
            if let Some(c) = u
                .get("completion_tokens")
                .or_else(|| u.get("output_tokens"))
                .and_then(|v| v.as_u64())
            {
                ct = c as usize;
                found = true;
            }
            if found {
                break;
            }
        }
    }
    (pt, ct)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_sse_usage_handles_chat_and_responses_formats() {
        let chat_sse = b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":34}}\n\ndata: [DONE]\n\n";
        assert_eq!(parse_sse_usage(chat_sse, 16, 256), (120, 34));

        let resp_sse = b"data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":55,\"output_tokens\":19}}}\n\n";
        assert_eq!(parse_sse_usage(resp_sse, 16, 256), (55, 19));

        let no_usage = b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n";
        assert_eq!(parse_sse_usage(no_usage, 16, 256), (16, 256));
    }
}
