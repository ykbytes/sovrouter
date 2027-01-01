#![forbid(unsafe_code)]

use dashmap::DashMap;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

const LAT_BUCKETS_MS: [f64; 8] = [1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 500.0];
const TTFT_BUCKETS_MS: [f64; 9] = [
    50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0, 30000.0,
];

/// Lock-free Prometheus metrics registry exporting strictly `synapsegate_*` names (zero legacy names).
pub struct MetricsRegistry {
    requests: DashMap<(String, u16), AtomicU64>,
    routes: DashMap<(String, String), AtomicU64>,
    shield_actions: DashMap<String, AtomicU64>,
    upstream_errors: DashMap<String, AtomicU64>,
    feedback: DashMap<String, AtomicU64>,
    kv_hits: AtomicU64,
    cache_hits: AtomicU64,
    cascade_escalations: AtomicU64,
    session_pins: AtomicU64,
    guard_sanitized: AtomicU64,
    cost_usd_micros: AtomicU64,
    cost_saved_usd_micros: AtomicU64,
    lat_buckets: [AtomicU64; 9], // 8 finite + +Inf
    lat_sum_us: AtomicU64,
    lat_count: AtomicU64,
    ttft_buckets: [AtomicU64; 10], // 9 finite + +Inf
    ttft_sum_us: AtomicU64,
    ttft_count: AtomicU64,
}

impl Default for MetricsRegistry {
    fn default() -> Self {
        Self::new()
    }
}

const MAX_LABEL_CARDINALITY: usize = 512;

fn esc_prom(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            other => out.push(other),
        }
    }
    out
}

impl MetricsRegistry {
    pub fn new() -> Self {
        Self {
            requests: DashMap::new(),
            routes: DashMap::new(),
            shield_actions: DashMap::new(),
            upstream_errors: DashMap::new(),
            feedback: DashMap::new(),
            kv_hits: AtomicU64::new(0),
            cache_hits: AtomicU64::new(0),
            cascade_escalations: AtomicU64::new(0),
            session_pins: AtomicU64::new(0),
            guard_sanitized: AtomicU64::new(0),
            cost_usd_micros: AtomicU64::new(0),
            cost_saved_usd_micros: AtomicU64::new(0),
            lat_buckets: Default::default(),
            lat_sum_us: AtomicU64::new(0),
            lat_count: AtomicU64::new(0),
            ttft_buckets: Default::default(),
            ttft_sum_us: AtomicU64::new(0),
            ttft_count: AtomicU64::new(0),
        }
    }

    pub fn inc_request(&self, endpoint: &str, status: u16) {
        self.requests
            .entry((endpoint.to_string(), status))
            .or_insert_with(|| AtomicU64::new(0))
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn inc_route(&self, model: &str, domain: &str) {
        let key = if self.routes.len() >= MAX_LABEL_CARDINALITY
            && !self
                .routes
                .contains_key(&(model.to_string(), domain.to_string()))
        {
            ("_other".to_string(), domain.to_string())
        } else {
            (model.to_string(), domain.to_string())
        };
        self.routes
            .entry(key)
            .or_insert_with(|| AtomicU64::new(0))
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn inc_shield(&self, action: &str) {
        self.shield_actions
            .entry(action.to_string())
            .or_insert_with(|| AtomicU64::new(0))
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn inc_upstream_error(&self, model: &str) {
        let key = if self.upstream_errors.len() >= MAX_LABEL_CARDINALITY
            && !self.upstream_errors.contains_key(model)
        {
            "_other".to_string()
        } else {
            model.to_string()
        };
        self.upstream_errors
            .entry(key)
            .or_insert_with(|| AtomicU64::new(0))
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn inc_kv_hit(&self) {
        self.kv_hits.fetch_add(1, Ordering::Relaxed);
    }

    pub fn inc_cache_hit(&self) {
        self.cache_hits.fetch_add(1, Ordering::Relaxed);
    }

    pub fn inc_cascade_escalation(&self) {
        self.cascade_escalations.fetch_add(1, Ordering::Relaxed);
    }

    pub fn inc_feedback(&self, rating: &str) {
        let key = if self.feedback.len() >= MAX_LABEL_CARDINALITY
            && !self.feedback.contains_key(rating)
        {
            "_other".to_string()
        } else {
            rating.to_string()
        };
        self.feedback
            .entry(key)
            .or_insert_with(|| AtomicU64::new(0))
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn inc_session_pin(&self) {
        self.session_pins.fetch_add(1, Ordering::Relaxed);
    }

    pub fn inc_guard_sanitized(&self) {
        self.guard_sanitized.fetch_add(1, Ordering::Relaxed);
    }

    pub fn add_cost_usd(&self, usd: f64) {
        if usd.is_finite() && usd > 0.0 {
            let micros = (usd * 1_000_000.0).round() as u64;
            self.cost_usd_micros.fetch_add(micros, Ordering::Relaxed);
        }
    }

    pub fn add_cost_saved_usd(&self, usd: f64) {
        if usd.is_finite() && usd > 0.0 {
            let micros = (usd * 1_000_000.0).round() as u64;
            self.cost_saved_usd_micros
                .fetch_add(micros, Ordering::Relaxed);
        }
    }

    pub fn observe_decision_ms(&self, ms: f64) {
        if !ms.is_finite() {
            return;
        }
        let clamped = ms.max(0.0);
        self.lat_count.fetch_add(1, Ordering::Relaxed);
        self.lat_sum_us
            .fetch_add((clamped * 1000.0) as u64, Ordering::Relaxed);
        for (i, &bound) in LAT_BUCKETS_MS.iter().enumerate() {
            if clamped <= bound {
                self.lat_buckets[i].fetch_add(1, Ordering::Relaxed);
            }
        }
        self.lat_buckets[LAT_BUCKETS_MS.len()].fetch_add(1, Ordering::Relaxed);
    }

    pub fn observe_ttft_ms(&self, ms: f64) {
        if !ms.is_finite() {
            return;
        }
        let clamped = ms.max(0.0);
        self.ttft_count.fetch_add(1, Ordering::Relaxed);
        self.ttft_sum_us
            .fetch_add((clamped * 1000.0) as u64, Ordering::Relaxed);
        for (i, &bound) in TTFT_BUCKETS_MS.iter().enumerate() {
            if clamped <= bound {
                self.ttft_buckets[i].fetch_add(1, Ordering::Relaxed);
            }
        }
        self.ttft_buckets[TTFT_BUCKETS_MS.len()].fetch_add(1, Ordering::Relaxed);
    }

    /// Clean structured JSON snapshot for the live Web UI and `synapsegate stats`.
    pub fn snapshot_json(&self) -> Value {
        let mut requests_total: u64 = 0;
        let mut requests_by_status: HashMap<String, u64> = HashMap::new();
        for entry in self.requests.iter() {
            let (_, status) = entry.key();
            let v = entry.value().load(Ordering::Relaxed);
            requests_total = requests_total.saturating_add(v);
            *requests_by_status.entry(status.to_string()).or_insert(0) += v;
        }

        let mut routes_by_model: HashMap<String, u64> = HashMap::new();
        let mut routes_by_domain: HashMap<String, u64> = HashMap::new();
        for entry in self.routes.iter() {
            let (m, d) = entry.key();
            let v = entry.value().load(Ordering::Relaxed);
            *routes_by_model.entry(m.clone()).or_insert(0) += v;
            *routes_by_domain.entry(d.clone()).or_insert(0) += v;
        }

        let shield_actions: HashMap<String, u64> = self
            .shield_actions
            .iter()
            .map(|r| (r.key().clone(), r.value().load(Ordering::Relaxed)))
            .collect();
        let upstream_errors: HashMap<String, u64> = self
            .upstream_errors
            .iter()
            .map(|r| (r.key().clone(), r.value().load(Ordering::Relaxed)))
            .collect();
        let feedback: HashMap<String, u64> = self
            .feedback
            .iter()
            .map(|r| (r.key().clone(), r.value().load(Ordering::Relaxed)))
            .collect();

        let dec_cnt = self.lat_count.load(Ordering::Relaxed);
        let dec_sum_ms = self.lat_sum_us.load(Ordering::Relaxed) as f64 / 1000.0;
        let avg_decision_ms = if dec_cnt > 0 {
            dec_sum_ms / (dec_cnt as f64)
        } else {
            0.0
        };

        let ttft_cnt = self.ttft_count.load(Ordering::Relaxed);
        let ttft_sum_ms = self.ttft_sum_us.load(Ordering::Relaxed) as f64 / 1000.0;
        let avg_ttft_ms = if ttft_cnt > 0 {
            ttft_sum_ms / (ttft_cnt as f64)
        } else {
            0.0
        };

        let cost_usd_total = self.cost_usd_micros.load(Ordering::Relaxed) as f64 / 1_000_000.0;
        let cost_saved_usd_total =
            self.cost_saved_usd_micros.load(Ordering::Relaxed) as f64 / 1_000_000.0;

        json!({
            "requests_total": requests_total,
            "requests_by_status": requests_by_status,
            "routes_by_model": routes_by_model,
            "routes_by_domain": routes_by_domain,
            "shield_actions": shield_actions,
            "upstream_errors": upstream_errors,
            "feedback": feedback,
            "kv_hits": self.kv_hits.load(Ordering::Relaxed),
            "cache_hits": self.cache_hits.load(Ordering::Relaxed),
            "cascade_escalations": self.cascade_escalations.load(Ordering::Relaxed),
            "session_pins": self.session_pins.load(Ordering::Relaxed),
            "guard_sanitized": self.guard_sanitized.load(Ordering::Relaxed),
            "cost_usd_total": cost_usd_total,
            "cost_saved_usd_total": cost_saved_usd_total,
            "decision_count": dec_cnt,
            "avg_decision_ms": avg_decision_ms,
            "ttft_count": ttft_cnt,
            "avg_ttft_ms": avg_ttft_ms,
        })
    }

    pub fn render_prometheus(&self) -> String {
        let mut out = String::with_capacity(4096);
        out.push_str("# HELP synapsegate_requests_total Total HTTP requests handled by SynapseGate.\n");
        out.push_str("# TYPE synapsegate_requests_total counter\n");
        for entry in self.requests.iter() {
            let (ep, st) = entry.key();
            let v = entry.value().load(Ordering::Relaxed);
            let _ = writeln!(
                out,
                "synapsegate_requests_total{{endpoint=\"{}\",status=\"{st}\"}} {v}",
                esc_prom(ep)
            );
        }

        out.push_str("# HELP synapsegate_route_decisions_total Total routing decisions by model and domain.\n");
        out.push_str("# TYPE synapsegate_route_decisions_total counter\n");
        for entry in self.routes.iter() {
            let (m, d) = entry.key();
            let v = entry.value().load(Ordering::Relaxed);
            let _ = writeln!(
                out,
                "synapsegate_route_decisions_total{{model=\"{}\",domain=\"{}\"}} {v}",
                esc_prom(m),
                esc_prom(d)
            );
        }

        out.push_str("# HELP synapsegate_guard_decisions_total Total SynapseGuard inspection verdicts.\n");
        out.push_str("# TYPE synapsegate_guard_decisions_total counter\n");
        for entry in self.shield_actions.iter() {
            let act = entry.key();
            let v = entry.value().load(Ordering::Relaxed);
            let _ = writeln!(
                out,
                "synapsegate_guard_decisions_total{{action=\"{}\"}} {v}",
                esc_prom(act)
            );
        }

        out.push_str("# HELP synapsegate_upstream_errors_total Upstream inference call failures.\n");
        out.push_str("# TYPE synapsegate_upstream_errors_total counter\n");
        for entry in self.upstream_errors.iter() {
            let m = entry.key();
            let v = entry.value().load(Ordering::Relaxed);
            let _ = writeln!(
                out,
                "synapsegate_upstream_errors_total{{model=\"{}\"}} {v}",
                esc_prom(m)
            );
        }

        let kv = self.kv_hits.load(Ordering::Relaxed);
        out.push_str("# HELP synapsegate_kv_affinity_hits_total Multi-replica KV prefix affinity hits.\n");
        out.push_str("# TYPE synapsegate_kv_affinity_hits_total counter\n");
        let _ = writeln!(out, "synapsegate_kv_affinity_hits_total {kv}");

        let cache = self.cache_hits.load(Ordering::Relaxed);
        out.push_str("# HELP synapsegate_cache_hits_total Deterministic response cache hits.\n");
        out.push_str("# TYPE synapsegate_cache_hits_total counter\n");
        let _ = writeln!(out, "synapsegate_cache_hits_total {cache}");

        let esc = self.cascade_escalations.load(Ordering::Relaxed);
        out.push_str("# HELP synapsegate_cascade_escalations_total FrugalGPT cascade verifier escalations.\n");
        out.push_str("# TYPE synapsegate_cascade_escalations_total counter\n");
        let _ = writeln!(out, "synapsegate_cascade_escalations_total {esc}");

        let pins = self.session_pins.load(Ordering::Relaxed);
        out.push_str("# HELP synapsegate_session_pins_total Sticky session model pin hits.\n");
        out.push_str("# TYPE synapsegate_session_pins_total counter\n");
        let _ = writeln!(out, "synapsegate_session_pins_total {pins}");

        let san = self.guard_sanitized.load(Ordering::Relaxed);
        out.push_str("# HELP synapsegate_guard_sanitized_total Requests or outputs sanitized by SynapseGuard.\n");
        out.push_str("# TYPE synapsegate_guard_sanitized_total counter\n");
        let _ = writeln!(out, "synapsegate_guard_sanitized_total {san}");

        let cost_usd = self.cost_usd_micros.load(Ordering::Relaxed) as f64 / 1_000_000.0;
        out.push_str("# HELP synapsegate_cost_usd_total Cumulative observed/estimated USD spend.\n");
        out.push_str("# TYPE synapsegate_cost_usd_total counter\n");
        let _ = writeln!(out, "synapsegate_cost_usd_total {cost_usd:.6}");

        let saved_usd = self.cost_saved_usd_micros.load(Ordering::Relaxed) as f64 / 1_000_000.0;
        out.push_str("# HELP synapsegate_cost_saved_usd_total Cumulative estimated USD saved vs baseline model.\n");
        out.push_str("# TYPE synapsegate_cost_saved_usd_total counter\n");
        let _ = writeln!(out, "synapsegate_cost_saved_usd_total {saved_usd:.6}");

        out.push_str("# HELP synapsegate_feedback_total Explicit client feedback ratings.\n");
        out.push_str("# TYPE synapsegate_feedback_total counter\n");
        for entry in self.feedback.iter() {
            let rating = entry.key();
            let v = entry.value().load(Ordering::Relaxed);
            let _ = writeln!(
                out,
                "synapsegate_feedback_total{{rating=\"{}\"}} {v}",
                esc_prom(rating)
            );
        }

        out.push_str("# HELP synapsegate_decision_latency_ms Routing + shield decision latency histogram.\n");
        out.push_str("# TYPE synapsegate_decision_latency_ms histogram\n");
        for (i, &b) in LAT_BUCKETS_MS.iter().enumerate() {
            let v = self.lat_buckets[i].load(Ordering::Relaxed);
            let _ = writeln!(out, "synapsegate_decision_latency_ms_bucket{{le=\"{b}\"}} {v}");
        }
        let inf = self.lat_buckets[LAT_BUCKETS_MS.len()].load(Ordering::Relaxed);
        let _ = writeln!(out, "synapsegate_decision_latency_ms_bucket{{le=\"+Inf\"}} {inf}");
        let sum_ms = self.lat_sum_us.load(Ordering::Relaxed) as f64 / 1000.0;
        let cnt = self.lat_count.load(Ordering::Relaxed);
        let _ = writeln!(out, "synapsegate_decision_latency_ms_sum {sum_ms:.3}");
        let _ = writeln!(out, "synapsegate_decision_latency_ms_count {cnt}");

        out.push_str("# HELP synapsegate_upstream_ttft_ms Upstream time-to-first-token latency histogram.\n");
        out.push_str("# TYPE synapsegate_upstream_ttft_ms histogram\n");
        for (i, &b) in TTFT_BUCKETS_MS.iter().enumerate() {
            let v = self.ttft_buckets[i].load(Ordering::Relaxed);
            let _ = writeln!(out, "synapsegate_upstream_ttft_ms_bucket{{le=\"{b}\"}} {v}");
        }
        let ttft_inf = self.ttft_buckets[TTFT_BUCKETS_MS.len()].load(Ordering::Relaxed);
        let _ = writeln!(
            out,
            "synapsegate_upstream_ttft_ms_bucket{{le=\"+Inf\"}} {ttft_inf}"
        );
        let ttft_sum_ms = self.ttft_sum_us.load(Ordering::Relaxed) as f64 / 1000.0;
        let ttft_cnt = self.ttft_count.load(Ordering::Relaxed);
        let _ = writeln!(out, "synapsegate_upstream_ttft_ms_sum {ttft_sum_ms:.3}");
        let _ = writeln!(out, "synapsegate_upstream_ttft_ms_count {ttft_cnt}");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_registry_exports_v10_finops_and_snapshot_json() {
        let m = MetricsRegistry::new();
        m.inc_request("/v1/chat/completions", 200);
        m.inc_route("qwen3-8b", "coding");
        m.inc_cache_hit();
        m.inc_cascade_escalation();
        m.inc_session_pin();
        m.inc_guard_sanitized();
        m.inc_feedback("1");
        m.add_cost_usd(0.0125);
        m.add_cost_saved_usd(0.0375);
        m.observe_decision_ms(3.5);
        m.observe_ttft_ms(420.0);

        let prom = m.render_prometheus();
        assert!(prom.contains("synapsegate_cost_usd_total 0.012500"));
        assert!(prom.contains("synapsegate_cost_saved_usd_total 0.037500"));
        assert!(prom.contains("synapsegate_cache_hits_total 1"));
        assert!(prom.contains("synapsegate_cascade_escalations_total 1"));
        assert!(prom.contains("synapsegate_session_pins_total 1"));
        assert!(prom.contains("synapsegate_guard_sanitized_total 1"));
        assert!(prom.contains("synapsegate_feedback_total{rating=\"1\"} 1"));
        assert!(prom.contains("synapsegate_upstream_ttft_ms_bucket{le=\"500\"} 1"));

        let snap = m.snapshot_json();
        assert_eq!(snap["requests_total"], 1);
        assert_eq!(snap["cache_hits"], 1);
        assert_eq!(snap["ttft_count"], 1);
        assert!((snap["cost_saved_usd_total"].as_f64().unwrap() - 0.0375).abs() < 1e-6);
    }
}
