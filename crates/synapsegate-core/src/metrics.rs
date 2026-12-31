#![forbid(unsafe_code)]

use dashmap::DashMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

const LAT_BUCKETS_MS: [f64; 8] = [1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 500.0];

/// Lock-free Prometheus metrics registry exporting strictly `synapsegate_*` names (zero legacy names).
pub struct MetricsRegistry {
    requests: DashMap<(String, u16), AtomicU64>,
    routes: DashMap<(String, String), AtomicU64>,
    shield_actions: DashMap<String, AtomicU64>,
    upstream_errors: DashMap<String, AtomicU64>,
    kv_hits: AtomicU64,
    lat_buckets: [AtomicU64; 9], // 8 finite + +Inf
    lat_sum_us: AtomicU64,
    lat_count: AtomicU64,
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
            kv_hits: AtomicU64::new(0),
            lat_buckets: Default::default(),
            lat_sum_us: AtomicU64::new(0),
            lat_count: AtomicU64::new(0),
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
            && !self.routes.contains_key(&(model.to_string(), domain.to_string()))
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

    pub fn observe_decision_ms(&self, ms: f64) {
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

    pub fn render_prometheus(&self) -> String {
        let mut out = String::with_capacity(2048);
        out.push_str("# HELP synapsegate_requests_total Total HTTP requests handled by SynapseGate.\n");
        out.push_str("# TYPE synapsegate_requests_total counter\n");
        for entry in self.requests.iter() {
            let (ep, st) = entry.key();
            let v = entry.value().load(Ordering::Relaxed);
            let _ = writeln!(out, "synapsegate_requests_total{{endpoint=\"{}\",status=\"{st}\"}} {v}", esc_prom(ep));
        }

        out.push_str("# HELP synapsegate_route_decisions_total Total routing decisions by model and domain.\n");
        out.push_str("# TYPE synapsegate_route_decisions_total counter\n");
        for entry in self.routes.iter() {
            let (m, d) = entry.key();
            let v = entry.value().load(Ordering::Relaxed);
            let _ = writeln!(out, "synapsegate_route_decisions_total{{model=\"{}\",domain=\"{}\"}} {v}", esc_prom(m), esc_prom(d));
        }

        out.push_str("# HELP synapsegate_guard_decisions_total Total SynapseGuard inspection verdicts.\n");
        out.push_str("# TYPE synapsegate_guard_decisions_total counter\n");
        for entry in self.shield_actions.iter() {
            let act = entry.key();
            let v = entry.value().load(Ordering::Relaxed);
            let _ = writeln!(out, "synapsegate_guard_decisions_total{{action=\"{}\"}} {v}", esc_prom(act));
        }

        out.push_str("# HELP synapsegate_upstream_errors_total Upstream inference call failures.\n");
        out.push_str("# TYPE synapsegate_upstream_errors_total counter\n");
        for entry in self.upstream_errors.iter() {
            let m = entry.key();
            let v = entry.value().load(Ordering::Relaxed);
            let _ = writeln!(out, "synapsegate_upstream_errors_total{{model=\"{}\"}} {v}", esc_prom(m));
        }

        let kv = self.kv_hits.load(Ordering::Relaxed);
        out.push_str("# HELP synapsegate_kv_affinity_hits_total Multi-replica KV prefix affinity hits.\n");
        out.push_str("# TYPE synapsegate_kv_affinity_hits_total counter\n");
        let _ = writeln!(out, "synapsegate_kv_affinity_hits_total {kv}");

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
        out
    }
}
