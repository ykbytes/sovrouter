#![forbid(unsafe_code)]

use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelLatencyStats {
    pub ewma_ttft_ms: Option<f64>,
    pub ewma_tps: Option<f64>,
    pub ttft_samples: u64,
    pub tps_samples: u64,
}

#[derive(Debug, Clone, Default)]
struct LatencyEntry {
    ewma_ttft_ms: Option<f64>,
    ewma_tps: Option<f64>,
    ttft_samples: u64,
    tps_samples: u64,
}

/// Lock-free per-model EWMA Time-To-First-Token (ms) and throughput (tokens/sec) tracker.
pub struct LatencyTracker {
    alpha: f64,
    max_models: usize,
    entries: DashMap<String, LatencyEntry>,
}

impl Default for LatencyTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl LatencyTracker {
    pub fn new() -> Self {
        Self::with_alpha(0.25)
    }

    pub fn with_alpha(alpha: f64) -> Self {
        Self {
            alpha: alpha.clamp(0.01, 1.0),
            max_models: 512,
            entries: DashMap::new(),
        }
    }

    pub fn record_ttft(&self, model_id: &str, ttft_ms: f64) {
        if !(ttft_ms.is_finite() && ttft_ms >= 0.0) || model_id.is_empty() {
            return;
        }
        if !self.entries.contains_key(model_id) && self.entries.len() >= self.max_models {
            return;
        }
        let mut entry = self.entries.entry(model_id.to_string()).or_default();
        entry.ewma_ttft_ms = Some(match entry.ewma_ttft_ms {
            Some(prev) => self.alpha * ttft_ms + (1.0 - self.alpha) * prev,
            None => ttft_ms,
        });
        entry.ttft_samples = entry.ttft_samples.saturating_add(1);
    }

    pub fn record_tps(&self, model_id: &str, tps: f64) {
        if !(tps.is_finite() && tps > 0.0) || model_id.is_empty() {
            return;
        }
        if !self.entries.contains_key(model_id) && self.entries.len() >= self.max_models {
            return;
        }
        let mut entry = self.entries.entry(model_id.to_string()).or_default();
        entry.ewma_tps = Some(match entry.ewma_tps {
            Some(prev) => self.alpha * tps + (1.0 - self.alpha) * prev,
            None => tps,
        });
        entry.tps_samples = entry.tps_samples.saturating_add(1);
    }

    pub fn ewma_ttft_ms(&self, model_id: &str) -> Option<f64> {
        self.entries.get(model_id).and_then(|e| e.ewma_ttft_ms)
    }

    pub fn ewma_tps(&self, model_id: &str) -> Option<f64> {
        self.entries.get(model_id).and_then(|e| e.ewma_tps)
    }

    pub fn snapshot(&self) -> HashMap<String, ModelLatencyStats> {
        self.entries
            .iter()
            .map(|r| {
                let v = r.value();
                (
                    r.key().clone(),
                    ModelLatencyStats {
                        ewma_ttft_ms: v.ewma_ttft_ms,
                        ewma_tps: v.ewma_tps,
                        ttft_samples: v.ttft_samples,
                        tps_samples: v.tps_samples,
                    },
                )
            })
            .collect()
    }

    pub fn reset(&self) {
        self.entries.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latency_tracker_computes_ewma_and_resets() {
        let tracker = LatencyTracker::with_alpha(0.5);
        assert!(tracker.ewma_ttft_ms("m1").is_none());
        tracker.record_ttft("m1", 100.0);
        assert_eq!(tracker.ewma_ttft_ms("m1"), Some(100.0));
        tracker.record_ttft("m1", 200.0);
        assert_eq!(tracker.ewma_ttft_ms("m1"), Some(150.0));
        tracker.record_ttft("m1", f64::NAN);
        assert_eq!(tracker.ewma_ttft_ms("m1"), Some(150.0));

        tracker.record_tps("m1", 80.0);
        tracker.record_tps("m1", 120.0);
        assert_eq!(tracker.ewma_tps("m1"), Some(100.0));

        let snap = tracker.snapshot();
        assert_eq!(snap["m1"].ttft_samples, 2);
        assert_eq!(snap["m1"].tps_samples, 2);

        tracker.reset();
        assert!(tracker.snapshot().is_empty());
    }
}
