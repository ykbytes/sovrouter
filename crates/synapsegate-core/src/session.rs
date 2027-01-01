#![forbid(unsafe_code)]

use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionPin {
    pub model_id: String,
    pub difficulty: f64,
    pub pinned_at_unix_ms: u64,
}

struct SessionSlot {
    pin: SessionPin,
    expires_at: Instant,
    last_used: Instant,
}

fn unix_ms_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Decides whether an active session pin should be released so the router can escalate upward
/// when the current turn is substantially harder than the pinned turn.
pub fn should_unpin_for_escalation(
    current_difficulty: f64,
    pinned_difficulty: f64,
    threshold: f64,
) -> bool {
    if !(current_difficulty.is_finite() && pinned_difficulty.is_finite() && threshold.is_finite()) {
        return false;
    }
    if threshold <= 0.0 {
        current_difficulty > pinned_difficulty
    } else {
        (current_difficulty - pinned_difficulty) >= threshold
    }
}

/// Thread-safe bounded TTL session-to-model stickiness tracker (tenant-scoped to prevent
/// cross-tenant session inference).
pub struct SessionStickiness {
    max_entries: usize,
    slots: DashMap<String, SessionSlot>,
}

impl SessionStickiness {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(64),
            slots: DashMap::new(),
        }
    }

    fn slot_key(tenant: &str, session_id: &str) -> String {
        format!("{tenant}::{session_id}")
    }

    pub fn lookup(&self, tenant: &str, session_id: &str) -> Option<SessionPin> {
        if session_id.is_empty() {
            return None;
        }
        let key = Self::slot_key(tenant, session_id);
        let now = Instant::now();
        let expired = self.slots.get(&key).is_some_and(|s| now >= s.expires_at);
        if expired {
            self.slots.remove(&key);
            return None;
        }
        self.slots.get_mut(&key).map(|mut s| {
            s.last_used = now;
            s.pin.clone()
        })
    }

    pub fn pin(
        &self,
        tenant: &str,
        session_id: &str,
        model_id: &str,
        difficulty: f64,
        ttl_secs: u64,
    ) {
        if session_id.is_empty() || model_id.is_empty() || ttl_secs == 0 {
            return;
        }
        let key = Self::slot_key(tenant, session_id);
        let now = Instant::now();
        if !self.slots.contains_key(&key) && self.slots.len() >= self.max_entries {
            self.slots.retain(|_, v| now < v.expires_at);
            if self.slots.len() >= self.max_entries {
                let mut ages: Vec<(String, Instant)> = self
                    .slots
                    .iter()
                    .map(|r| (r.key().clone(), r.value().last_used))
                    .collect();
                ages.sort_by_key(|(_, ts)| *ts);
                let to_evict = (self.max_entries / 10).max(1);
                for (old_k, _) in ages.into_iter().take(to_evict) {
                    self.slots.remove(&old_k);
                }
            }
        }
        let diff = if difficulty.is_finite() {
            difficulty
        } else {
            0.0
        };
        self.slots.insert(
            key,
            SessionSlot {
                pin: SessionPin {
                    model_id: model_id.to_string(),
                    difficulty: diff,
                    pinned_at_unix_ms: unix_ms_now(),
                },
                expires_at: now + Duration::from_secs(ttl_secs),
                last_used: now,
            },
        );
    }

    pub fn unpin(&self, tenant: &str, session_id: &str) -> bool {
        if session_id.is_empty() {
            return false;
        }
        self.slots
            .remove(&Self::slot_key(tenant, session_id))
            .is_some()
    }

    pub fn clear(&self) {
        self.slots.clear();
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn session_stickiness_isolates_tenants_and_expires() {
        let s = SessionStickiness::new(64);
        s.pin("t1", "sess-1", "qwen3-8b", 0.3, 1);
        let hit = s.lookup("t1", "sess-1").expect("expected pin");
        assert_eq!(hit.model_id, "qwen3-8b");
        assert!(s.lookup("t2", "sess-1").is_none());

        assert!(should_unpin_for_escalation(0.85, hit.difficulty, 0.3));
        assert!(!should_unpin_for_escalation(0.45, hit.difficulty, 0.3));
        assert!(!should_unpin_for_escalation(0.3, 0.3, 0.0));
        assert!(should_unpin_for_escalation(0.31, 0.3, 0.0));

        thread::sleep(Duration::from_millis(1050));
        assert!(s.lookup("t1", "sess-1").is_none());
    }
}
