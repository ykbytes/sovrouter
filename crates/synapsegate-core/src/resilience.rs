#![forbid(unsafe_code)]

use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CircuitState {
    Closed,
    Open,
    HalfOpen,
}

#[derive(Debug, Clone)]
struct BreakerEntry {
    state: CircuitState,
    consecutive_failures: u32,
    opened_at: Option<Instant>,
    half_open_probe_started: Option<Instant>,
}

/// RAII permit for a Half-Open probe. If the upstream HTTP future is dropped/cancelled before
/// `record_success` or `record_failure` runs, `Drop` automatically releases the probe lock so
/// the circuit breaker can never wedge permanently.
pub struct ProbePermit<'a> {
    cb: &'a CircuitBreaker,
    key: String,
    is_half_open_probe: bool,
    settled: bool,
}

impl<'a> ProbePermit<'a> {
    pub fn record_success(mut self) {
        self.settled = true;
        self.cb.record_success(&self.key);
    }

    pub fn record_failure(mut self) -> CircuitState {
        self.settled = true;
        self.cb.record_failure(&self.key)
    }

    /// Immediately opens the circuit (e.g. on upstream `402` low credits or `401`/`403` missing key)
    /// so subsequent requests seamlessly skip the unavailable arm during cooldown.
    pub fn trip_open(mut self) -> CircuitState {
        self.settled = true;
        self.cb.trip_open(&self.key)
    }
}

impl Drop for ProbePermit<'_> {
    fn drop(&mut self) {
        if self.is_half_open_probe
            && !self.settled
            && let Some(mut entry) = self.cb.entries.get_mut(&self.key)
        {
            entry.half_open_probe_started = None;
        }
    }
}

/// Production 3-state (Closed -> Open -> HalfOpen) circuit breaker with cooldown recovery,
/// deadlock-free snapshots, and cancellation-safe Half-Open probe permits.
#[derive(Debug)]
pub struct CircuitBreaker {
    failure_threshold: u32,
    cooldown: Duration,
    probe_timeout: Duration,
    max_keys: usize,
    entries: DashMap<String, BreakerEntry>,
}

impl CircuitBreaker {
    pub fn new(failure_threshold: u32, cooldown_secs: u64) -> Self {
        Self {
            failure_threshold: failure_threshold.max(1),
            cooldown: Duration::from_secs(cooldown_secs.max(1)),
            probe_timeout: Duration::from_secs(30),
            max_keys: 512,
            entries: DashMap::new(),
        }
    }

    fn effective_state(&self, entry: &BreakerEntry) -> CircuitState {
        match entry.state {
            CircuitState::Closed => CircuitState::Closed,
            CircuitState::HalfOpen => CircuitState::HalfOpen,
            CircuitState::Open => {
                if let Some(opened_at) = entry.opened_at
                    && opened_at.elapsed() >= self.cooldown
                {
                    return CircuitState::HalfOpen;
                }
                CircuitState::Open
            }
        }
    }

    pub fn state(&self, key: &str) -> CircuitState {
        let Some(entry) = self.entries.get(key) else {
            return CircuitState::Closed;
        };
        self.effective_state(&entry)
    }

    /// Acquires a cancellation-safe permit for calling `key`.
    pub fn acquire_permit(&self, key: &str) -> Option<ProbePermit<'_>> {
        let Some(mut entry) = self.entries.get_mut(key) else {
            return Some(ProbePermit {
                cb: self,
                key: key.to_string(),
                is_half_open_probe: false,
                settled: false,
            });
        };
        match entry.state {
            CircuitState::Closed => Some(ProbePermit {
                cb: self,
                key: key.to_string(),
                is_half_open_probe: false,
                settled: false,
            }),
            CircuitState::Open => {
                if entry.opened_at.is_some_and(|t| t.elapsed() >= self.cooldown) {
                    entry.state = CircuitState::HalfOpen;
                    entry.half_open_probe_started = Some(Instant::now());
                    Some(ProbePermit {
                        cb: self,
                        key: key.to_string(),
                        is_half_open_probe: true,
                        settled: false,
                    })
                } else {
                    None
                }
            }
            CircuitState::HalfOpen => {
                let probe_active = entry
                    .half_open_probe_started
                    .is_some_and(|t| t.elapsed() < self.probe_timeout);
                if !probe_active {
                    entry.half_open_probe_started = Some(Instant::now());
                    Some(ProbePermit {
                        cb: self,
                        key: key.to_string(),
                        is_half_open_probe: true,
                        settled: false,
                    })
                } else {
                    None
                }
            }
        }
    }

    /// Returns `true` if the request is allowed through. Automatically transitions expired
    /// `Open` circuits to `HalfOpen` and permits one probe request at a time.
    pub fn allow_request(&self, key: &str) -> bool {
        let Some(mut entry) = self.entries.get_mut(key) else {
            return true;
        };
        match entry.state {
            CircuitState::Closed => true,
            CircuitState::Open => {
                if entry.opened_at.is_some_and(|t| t.elapsed() >= self.cooldown) {
                    entry.state = CircuitState::HalfOpen;
                    entry.half_open_probe_started = Some(Instant::now());
                    true
                } else {
                    false
                }
            }
            CircuitState::HalfOpen => {
                let probe_active = entry
                    .half_open_probe_started
                    .is_some_and(|t| t.elapsed() < self.probe_timeout);
                if !probe_active {
                    entry.half_open_probe_started = Some(Instant::now());
                    true
                } else {
                    false
                }
            }
        }
    }

    pub fn record_success(&self, key: &str) {
        if let Some(mut entry) = self.entries.get_mut(key) {
            entry.state = CircuitState::Closed;
            entry.consecutive_failures = 0;
            entry.opened_at = None;
            entry.half_open_probe_started = None;
        }
    }

    pub fn record_failure(&self, key: &str) -> CircuitState {
        if !self.entries.contains_key(key) && self.entries.len() >= self.max_keys {
            return CircuitState::Closed;
        }
        let mut entry = self.entries.entry(key.to_string()).or_insert(BreakerEntry {
            state: CircuitState::Closed,
            consecutive_failures: 0,
            opened_at: None,
            half_open_probe_started: None,
        });
        entry.consecutive_failures = entry.consecutive_failures.saturating_add(1);
        entry.half_open_probe_started = None;
        if entry.state == CircuitState::HalfOpen
            || entry.consecutive_failures >= self.failure_threshold
        {
            entry.state = CircuitState::Open;
            entry.opened_at = Some(Instant::now());
        }
        entry.state
    }

    /// Immediately opens the circuit for `key` (used on upstream quota/auth exhaustion `401`/`402`/`403`).
    pub fn trip_open(&self, key: &str) -> CircuitState {
        if !self.entries.contains_key(key) && self.entries.len() >= self.max_keys {
            return CircuitState::Open;
        }
        let mut entry = self.entries.entry(key.to_string()).or_insert(BreakerEntry {
            state: CircuitState::Open,
            consecutive_failures: self.failure_threshold,
            opened_at: Some(Instant::now()),
            half_open_probe_started: None,
        });
        entry.state = CircuitState::Open;
        entry.consecutive_failures = self.failure_threshold;
        entry.opened_at = Some(Instant::now());
        entry.half_open_probe_started = None;
        entry.state
    }

    /// Resets a single circuit back to closed/clean state. Returns `true` if the key was present.
    pub fn reset(&self, key: &str) -> bool {
        self.entries.remove(key).is_some()
    }

    /// Resets all tracked circuits back to closed/clean state.
    pub fn reset_all(&self) {
        self.entries.clear();
    }

    /// Deadlock-free snapshot: computes effective state directly from `r.value()` without re-locking.
    pub fn snapshot(&self) -> HashMap<String, CircuitState> {
        self.entries
            .iter()
            .map(|r| (r.key().clone(), self.effective_state(r.value())))
            .collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BudgetDecision {
    pub allowed: bool,
    pub spent_usd_window: f64,
    pub cap_usd_window: f64,
    /// Dynamic Lagrangian shadow-price multiplier (scales `lambda` upward as tenant approaches cap).
    pub shadow_lambda_multiplier: f64,
}

/// Rolling-window per-tenant USD budget enforcer (tracks real estimated/observed USD cost,
/// never flat dummy constants).
#[derive(Debug)]
pub struct BudgetEnforcer {
    default_window_cap_usd: f64,
    window: Duration,
    tenant_caps: DashMap<String, f64>,
    ledger: DashMap<String, Mutex<VecDeque<(Instant, f64)>>>,
}

impl BudgetEnforcer {
    pub fn new(default_window_cap_usd: f64, window_secs: u64) -> Self {
        Self {
            default_window_cap_usd: default_window_cap_usd.max(0.01),
            window: Duration::from_secs(window_secs.max(60)),
            tenant_caps: DashMap::new(),
            ledger: DashMap::new(),
        }
    }

    pub fn set_tenant_cap(&self, tenant: &str, cap_usd: f64) {
        self.tenant_caps.insert(tenant.to_string(), cap_usd.max(0.01));
    }

    fn cap_for(&self, tenant: &str) -> f64 {
        self.tenant_caps
            .get(tenant)
            .map(|v| *v)
            .unwrap_or(self.default_window_cap_usd)
    }

    pub fn check(&self, tenant: &str) -> BudgetDecision {
        let cap = self.cap_for(tenant);
        let spent = self.spent_in_window(tenant);
        let frac = (spent / cap).clamp(0.0, 2.0);
        // Smooth Lagrangian shadow price boost once tenant consumes > 60% of window budget.
        let mult = if frac <= 0.60 {
            1.0
        } else if frac < 0.90 {
            1.0 + (frac - 0.60) * 5.0
        } else {
            2.5 + (frac - 0.90) * 15.0
        };
        BudgetDecision {
            allowed: spent < cap,
            spent_usd_window: spent,
            cap_usd_window: cap,
            shadow_lambda_multiplier: mult,
        }
    }

    pub fn record_spend(&self, tenant: &str, cost_usd: f64) {
        if !(cost_usd.is_finite() && cost_usd > 0.0) {
            return;
        }
        let now = Instant::now();
        if !self.ledger.contains_key(tenant) && self.ledger.len() >= 4096 {
            // Evict idle tenants whose sliding window is completely empty to prevent OOM.
            self.ledger.retain(|_, v| {
                v.get_mut()
                    .map(|q| q.back().is_some_and(|(ts, _)| now.duration_since(*ts) <= self.window))
                    .unwrap_or(false)
            });
            if self.ledger.len() >= 4096 {
                return;
            }
        }
        let entry = self
            .ledger
            .entry(tenant.to_string())
            .or_insert_with(|| Mutex::new(VecDeque::new()));
        if let Ok(mut q) = entry.lock() {
            while let Some((ts, _)) = q.front() {
                if now.duration_since(*ts) > self.window {
                    q.pop_front();
                } else {
                    break;
                }
            }
            q.push_back((now, cost_usd));
        }
    }

    pub fn spent_in_window(&self, tenant: &str) -> f64 {
        let Some(entry) = self.ledger.get(tenant) else {
            return 0.0;
        };
        let now = Instant::now();
        let Ok(mut q) = entry.lock() else {
            return 0.0;
        };
        while let Some((ts, _)) = q.front() {
            if now.duration_since(*ts) > self.window {
                q.pop_front();
            } else {
                break;
            }
        }
        q.iter().map(|(_, c)| *c).sum()
    }

    /// Returns a safe, bounded JSON summary of current rolling-window spend (capped to top 100
    /// active tenants by spend descending).
    pub fn summary_json(&self) -> serde_json::Value {
        let now = Instant::now();
        let mut rows: Vec<(String, f64, f64)> = Vec::new();
        let mut total_spent = 0.0_f64;
        for entry in self.ledger.iter() {
            let tenant = entry.key().clone();
            let spent = match entry.value().lock() {
                Ok(mut q) => {
                    while let Some((ts, _)) = q.front() {
                        if now.duration_since(*ts) > self.window {
                            q.pop_front();
                        } else {
                            break;
                        }
                    }
                    q.iter().map(|(_, c)| *c).sum::<f64>()
                }
                Err(_) => 0.0,
            };
            if spent > 0.0 {
                total_spent += spent;
                let cap = self.cap_for(&tenant);
                rows.push((tenant, spent, cap));
            }
        }
        rows.sort_by(|a, b| b.1.total_cmp(&a.1));
        let active_tenants = rows.len();
        let tenants: Vec<serde_json::Value> = rows
            .into_iter()
            .take(100)
            .map(|(tenant_id, spent, cap)| {
                serde_json::json!({
                    "tenant_id": tenant_id,
                    "spent_usd_window": spent,
                    "cap_usd_window": cap,
                    "utilization": (spent / cap).clamp(0.0, 2.0),
                })
            })
            .collect();
        serde_json::json!({
            "default_window_cap_usd": self.default_window_cap_usd,
            "window_secs": self.window.as_secs(),
            "total_spent_window_usd": total_spent,
            "active_tenants": active_tenants,
            "tenants": tenants,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BanditArm {
    pub pulls: u64,
    pub mean_reward: f64,
    pub total_cost_usd: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BanditStats {
    pub total_pulls: u64,
    #[serde(default)]
    pub total_feedback: u64,
    pub epsilon: f64,
    pub ucb_scale: f64,
    pub arms: HashMap<String, BanditArm>,
}

#[derive(Debug, Clone)]
pub struct BanditChoice {
    pub index: usize,
    pub propensity: f64,
    pub exploration: bool,
}

/// Epsilon-greedy + UCB1 contextual exploration bandit with logged exact propensity `p_i`
/// for Doubly Robust off-policy evaluation and atomic JSON persistence.
#[derive(Debug)]
pub struct OnlineBandit {
    epsilon: f64,
    ucb_scale: f64,
    rng_state: AtomicU64,
    total_pulls: AtomicU64,
    total_feedback: AtomicU64,
    arms: DashMap<String, BanditArm>,
}

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

impl OnlineBandit {
    pub fn new(epsilon: f64, ucb_scale: f64) -> Self {
        let mut seed_bytes = [0u8; 8];
        if getrandom::getrandom(&mut seed_bytes).is_err() {
            seed_bytes = 0x9e37_79b9_7f4a_7c15u64.to_le_bytes();
        }
        let mut seed = u64::from_le_bytes(seed_bytes);
        if seed == 0 {
            seed = 0x9e37_79b9_7f4a_7c15;
        }
        Self {
            epsilon: epsilon.clamp(0.0, 0.25),
            ucb_scale: ucb_scale.clamp(0.0, 0.5),
            rng_state: AtomicU64::new(seed),
            total_pulls: AtomicU64::new(0),
            total_feedback: AtomicU64::new(0),
            arms: DashMap::new(),
        }
    }

    fn next_u64(&self) -> u64 {
        let mut prev = self.rng_state.load(Ordering::Relaxed);
        loop {
            // xorshift64*
            let mut x = prev;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            let next = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
            match self
                .rng_state
                .compare_exchange_weak(prev, next, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => return next,
                Err(actual) => prev = actual,
            }
        }
    }

    fn next_f64(&self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }

    /// Combines empirical reward residual `(mean_reward - 0.5)` with UCB1 exploration bonus so
    /// persistently failing arms are penalized while under-explored arms receive bounded exploration.
    pub fn ucb_bonus(&self, model_id: &str) -> f64 {
        if self.ucb_scale <= 0.0 {
            return 0.0;
        }
        let total = self.total_pulls.load(Ordering::Relaxed).max(1) as f64;
        let Some(arm) = self.arms.get(model_id) else {
            return self.ucb_scale * 0.25;
        };
        if arm.pulls == 0 {
            return self.ucb_scale * 0.25;
        }
        let reward_adj = (arm.mean_reward - 0.5) * self.ucb_scale;
        let explore = self.ucb_scale * 0.1 * (2.0 * (total + 1.0).ln() / arm.pulls as f64).sqrt();
        (reward_adj + explore).clamp(-self.ucb_scale, self.ucb_scale)
    }

    pub fn select(&self, eligible_indices: &[usize], utilities: &[f64], allow_explore: bool) -> BanditChoice {
        if eligible_indices.is_empty() {
            return BanditChoice {
                index: 0,
                propensity: 1.0,
                exploration: false,
            };
        }
        let mut best_idx = eligible_indices[0];
        let mut best_u = f64::NEG_INFINITY;
        for &idx in eligible_indices {
            let u = utilities.get(idx).copied().unwrap_or(f64::NEG_INFINITY);
            if u > best_u {
                best_u = u;
                best_idx = idx;
            }
        }
        let k = eligible_indices.len();
        if !allow_explore || self.epsilon <= 0.0 || k <= 1 {
            return BanditChoice {
                index: best_idx,
                propensity: 1.0,
                exploration: false,
            };
        }
        let u = self.next_f64();
        if u < self.epsilon {
            let pick = eligible_indices[(self.next_u64() as usize) % k];
            let p = if pick == best_idx {
                (1.0 - self.epsilon) + self.epsilon / (k as f64)
            } else {
                self.epsilon / (k as f64)
            };
            BanditChoice {
                index: pick,
                propensity: p,
                exploration: pick != best_idx,
            }
        } else {
            BanditChoice {
                index: best_idx,
                propensity: (1.0 - self.epsilon) + self.epsilon / (k as f64),
                exploration: false,
            }
        }
    }

    pub fn update(&self, model_id: &str, reward: f64, cost_usd: f64) {
        if !reward.is_finite() {
            return;
        }
        self.total_pulls.fetch_add(1, Ordering::Relaxed);
        let mut arm = self.arms.entry(model_id.to_string()).or_default();
        arm.pulls = arm.pulls.saturating_add(1);
        arm.mean_reward += (reward - arm.mean_reward) / (arm.pulls as f64);
        if cost_usd.is_finite() && cost_usd > 0.0 {
            arm.total_cost_usd += cost_usd;
        }
    }

    /// Incorporates explicit human/client feedback (`rating` clamped to `[0.0, 1.0]`) into the
    /// bandit arm's empirical reward estimate and increments `total_feedback`.
    pub fn apply_feedback(&self, model_id: &str, rating: f64) {
        if !rating.is_finite() || model_id.is_empty() {
            return;
        }
        let clamped = rating.clamp(0.0, 1.0);
        self.total_feedback.fetch_add(1, Ordering::Relaxed);
        self.update(model_id, clamped, 0.0);
    }

    pub fn total_feedback(&self) -> u64 {
        self.total_feedback.load(Ordering::Relaxed)
    }

    pub fn snapshot(&self) -> BanditStats {
        BanditStats {
            total_pulls: self.total_pulls.load(Ordering::Relaxed),
            total_feedback: self.total_feedback.load(Ordering::Relaxed),
            epsilon: self.epsilon,
            ucb_scale: self.ucb_scale,
            arms: self
                .arms
                .iter()
                .map(|r| (r.key().clone(), r.value().clone()))
                .collect(),
        }
    }

    pub fn save_atomic(&self, path: &Path) -> std::io::Result<()> {
        use std::io::Write as _;
        let stats = self.snapshot();
        let data = serde_json::to_vec_pretty(&stats)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("bandit_state");
        let tmp = path.with_file_name(format!(".{fname}.{}.{seq}.tmp", std::process::id()));
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(&data)?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, path)
    }

    pub fn load_into(&self, path: &Path) -> std::io::Result<()> {
        let raw = std::fs::read(path)?;
        let stats: BanditStats = serde_json::from_slice(&raw)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        self.total_pulls.store(stats.total_pulls, Ordering::Relaxed);
        self.total_feedback
            .store(stats.total_feedback, Ordering::Relaxed);
        self.arms.clear();
        for (k, v) in stats.arms {
            self.arms.insert(k, v);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn circuit_breaker_opens_and_recovers_via_half_open() {
        let cb = CircuitBreaker::new(2, 1);
        assert!(cb.allow_request("m1"));
        assert_eq!(cb.record_failure("m1"), CircuitState::Closed);
        assert_eq!(cb.record_failure("m1"), CircuitState::Open);
        assert!(!cb.allow_request("m1"));
        thread::sleep(Duration::from_millis(1050));
        assert_eq!(cb.state("m1"), CircuitState::HalfOpen);
        assert!(cb.allow_request("m1"));
        // Concurrent second probe blocked while first probe in flight.
        assert!(!cb.allow_request("m1"));
        cb.record_success("m1");
        assert_eq!(cb.state("m1"), CircuitState::Closed);
        assert!(cb.allow_request("m1"));
    }

    #[test]
    fn budget_enforcer_tracks_usd_and_raises_shadow_price() {
        let be = BudgetEnforcer::new(1.00, 3600);
        let d0 = be.check("t1");
        assert!(d0.allowed);
        assert!((d0.shadow_lambda_multiplier - 1.0).abs() < 1e-9);
        be.record_spend("t1", 0.75);
        let d1 = be.check("t1");
        assert!(d1.allowed);
        assert!(d1.shadow_lambda_multiplier > 1.5);
        be.record_spend("t1", 0.30);
        let d2 = be.check("t1");
        assert!(!d2.allowed);
    }

    #[test]
    fn bandit_persists_atomically_and_logs_exact_propensity() {
        let b = OnlineBandit::new(0.1, 0.05);
        let choice = b.select(&[0, 1, 2], &[0.9, 0.5, 0.2], true);
        assert!(choice.propensity > 0.0 && choice.propensity <= 1.0);
        b.update("m0", 1.0, 0.002);
        let path = std::env::temp_dir().join("synapsegate_bandit_test.json");
        b.save_atomic(&path).unwrap();
        let b2 = OnlineBandit::new(0.1, 0.05);
        b2.load_into(&path).unwrap();
        let snap = b2.snapshot();
        assert_eq!(snap.total_pulls, 1);
        assert_eq!(snap.arms["m0"].pulls, 1);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn circuit_reset_budget_summary_and_bandit_feedback_work() {
        let cb = CircuitBreaker::new(1, 60);
        assert_eq!(cb.record_failure("m1"), CircuitState::Open);
        assert_eq!(cb.record_failure("m2"), CircuitState::Open);
        assert!(cb.reset("m1"));
        assert!(!cb.reset("missing"));
        assert_eq!(cb.state("m1"), CircuitState::Closed);
        assert_eq!(cb.state("m2"), CircuitState::Open);
        cb.reset_all();
        assert_eq!(cb.state("m2"), CircuitState::Closed);

        let be = BudgetEnforcer::new(10.0, 3600);
        be.record_spend("t-alpha", 1.25);
        be.record_spend("t-beta", 2.50);
        let summary = be.summary_json();
        assert_eq!(summary["active_tenants"], 2);
        assert_eq!(summary["tenants"][0]["tenant_id"], "t-beta");

        let bandit = OnlineBandit::new(0.0, 0.2);
        bandit.apply_feedback("m1", 1.0);
        bandit.apply_feedback("m1", 0.0);
        assert_eq!(bandit.total_feedback(), 2);
        assert!((bandit.snapshot().arms["m1"].mean_reward - 0.5).abs() < 1e-9);
    }
}
