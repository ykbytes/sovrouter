#![forbid(unsafe_code)]

use dashmap::DashMap;
use sha2::{Digest, Sha256};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct KvMatch {
    pub replica_url: String,
    pub approx_prefix_tokens: usize,
}

#[derive(Debug, Clone)]
struct PrefixSlot {
    replica_url: String,
    approx_prefix_tokens: usize,
    last_seen: Instant,
}

/// Lightweight prefix-locality tracker for multi-replica vLLM/SGLang pools.
/// Only awards a locality bonus when a prompt has a substantial reusable prefix (>= 512 chars)
/// seen within TTL on an active replica of the candidate model.
pub struct KvPrefixTracker {
    ttl: Duration,
    max_entries: usize,
    slots: DashMap<String, PrefixSlot>,
}

impl KvPrefixTracker {
    pub fn new(ttl_secs: u64, max_entries: usize) -> Self {
        Self {
            ttl: Duration::from_secs(ttl_secs.max(30)),
            max_entries: max_entries.max(256),
            slots: DashMap::new(),
        }
    }

    /// Computes a tenant-scoped stable prefix hash over the first `4096` bytes (at char boundary)
    /// to prevent cross-tenant KV-prefix existence oracle leaks.
    pub fn prefix_key(tenant: &str, model_id: &str, prefix_text: &str) -> Option<(String, usize)> {
        if prefix_text.len() < 512 {
            return None;
        }
        let mut end = prefix_text.len().min(4096);
        while end > 0 && !prefix_text.is_char_boundary(end) {
            end -= 1;
        }
        let slice = &prefix_text[..end];
        let mut hasher = Sha256::new();
        hasher.update(tenant.as_bytes());
        hasher.update(b"::");
        hasher.update(model_id.as_bytes());
        hasher.update(b"::");
        hasher.update(slice.as_bytes());
        let key = hex::encode(&hasher.finalize()[..16]);
        let approx_tokens = slice.len() / 4;
        Some((key, approx_tokens))
    }

    pub fn lookup(&self, tenant: &str, model_id: &str, prefix_text: &str) -> Option<KvMatch> {
        let (key, _) = Self::prefix_key(tenant, model_id, prefix_text)?;
        let slot = self.slots.get(&key)?;
        if slot.last_seen.elapsed() > self.ttl {
            drop(slot);
            self.slots.remove(&key);
            return None;
        }
        Some(KvMatch {
            replica_url: slot.replica_url.clone(),
            approx_prefix_tokens: slot.approx_prefix_tokens,
        })
    }

    pub fn record(&self, tenant: &str, model_id: &str, prefix_text: &str, replica_url: &str) {
        let Some((key, approx_tokens)) = Self::prefix_key(tenant, model_id, prefix_text) else {
            return;
        };
        if !self.slots.contains_key(&key) && self.slots.len() >= self.max_entries {
            self.slots.retain(|_, v| v.last_seen.elapsed() <= self.ttl);
            if self.slots.len() >= self.max_entries {
                // Evict oldest 10% of live entries so memory stays strictly bounded.
                let mut ages: Vec<(String, Instant)> = self
                    .slots
                    .iter()
                    .map(|r| (r.key().clone(), r.value().last_seen))
                    .collect();
                ages.sort_by_key(|(_, ts)| *ts);
                let to_evict = (self.max_entries / 10).max(1);
                for (old_k, _) in ages.into_iter().take(to_evict) {
                    self.slots.remove(&old_k);
                }
            }
        }
        self.slots.insert(
            key,
            PrefixSlot {
                replica_url: replica_url.to_string(),
                approx_prefix_tokens: approx_tokens,
                last_seen: Instant::now(),
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_prefix_tracker_matches_long_prefix_and_ignores_short() {
        let kv = KvPrefixTracker::new(300, 1024);
        assert!(kv.lookup("t1", "qwen", "short prompt").is_none());
        let long_sys = "System prompt context for sovereign SRE runbooks. ".repeat(20);
        kv.record("t1", "qwen", &long_sys, "http://127.0.0.1:8001");
        let hit = kv.lookup("t1", "qwen", &long_sys).expect("expected KV hit");
        assert_eq!(hit.replica_url, "http://127.0.0.1:8001");
        assert!(hit.approx_prefix_tokens >= 128);
        // Cross-tenant isolation: tenant t2 must NOT see t1's prefix hit!
        assert!(kv.lookup("t2", "qwen", &long_sys).is_none());
    }
}
