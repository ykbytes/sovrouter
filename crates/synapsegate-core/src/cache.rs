#![forbid(unsafe_code)]

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

struct CacheEntry {
    value: Value,
    expires_at: Instant,
    seq: u64,
}

struct CacheInner {
    entries: HashMap<String, CacheEntry>,
    lru: BTreeMap<u64, String>,
    next_seq: u64,
}

impl CacheInner {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            lru: BTreeMap::new(),
            next_seq: 1,
        }
    }

    fn alloc_seq(&mut self) -> u64 {
        let s = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        s
    }

    fn remove_key(&mut self, key: &str) -> bool {
        if let Some(old) = self.entries.remove(key) {
            self.lru.remove(&old.seq);
            true
        } else {
            false
        }
    }

    fn prune_expired(&mut self, now: Instant) -> u64 {
        let expired: Vec<String> = self
            .entries
            .iter()
            .filter(|(_, v)| now >= v.expires_at)
            .map(|(k, _)| k.clone())
            .collect();
        let count = expired.len() as u64;
        for k in expired {
            self.remove_key(&k);
        }
        count
    }
}

/// Thread-safe bounded LRU+TTL response cache for deterministic non-streaming chat completions.
/// Never caches when `stream == true` or `temperature > max_temp`.
pub struct ResponseCache {
    max_entries: usize,
    max_temp: f64,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
    inner: Mutex<CacheInner>,
}

fn canonicalize_value(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut sorted: BTreeMap<String, Value> = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k.clone(), canonicalize_value(v));
            }
            let mut out = serde_json::Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k, v);
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(canonicalize_value).collect()),
        other => other.clone(),
    }
}

impl ResponseCache {
    pub fn new(max_entries: usize, max_temp: f64) -> Self {
        Self {
            max_entries: max_entries.max(16),
            max_temp: max_temp.clamp(0.0, 2.0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            inner: Mutex::new(CacheInner::new()),
        }
    }

    pub fn max_temp(&self) -> f64 {
        self.max_temp
    }

    /// Returns `false` if streaming is enabled or temperature exceeds `max_temp`.
    pub fn is_cacheable(&self, body: &Value) -> bool {
        if body
            .get("stream")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            return false;
        }
        if let Some(temp) = body.get("temperature").and_then(|v| v.as_f64())
            && (!temp.is_finite() || temp > self.max_temp)
        {
            return false;
        }
        true
    }

    /// Computes a tenant-scoped SHA-256 key over normalized `scope` (model/preset) plus
    /// canonicalized `messages`, `temperature`, `tools`, `tool_choice`, `response_format`,
    /// `max_tokens`, and `max_completion_tokens`.
    pub fn cache_key(tenant: &str, scope: &str, body: &Value) -> String {
        let mut payload = serde_json::Map::new();
        for field in [
            "messages",
            "temperature",
            "tools",
            "tool_choice",
            "response_format",
            "max_tokens",
            "max_completion_tokens",
        ] {
            if let Some(v) = body.get(field) {
                payload.insert(field.to_string(), canonicalize_value(v));
            }
        }
        let mut hasher = Sha256::new();
        hasher.update(tenant.as_bytes());
        hasher.update(b"::");
        hasher.update(scope.trim().to_ascii_lowercase().as_bytes());
        hasher.update(b"::");
        if let Ok(bytes) = serde_json::to_vec(&Value::Object(payload)) {
            hasher.update(&bytes);
        }
        hex::encode(hasher.finalize())
    }

    pub fn get(&self, key: &str) -> Option<Value> {
        let now = Instant::now();
        let mut inner = self.inner.lock().ok()?;
        let expired = inner
            .entries
            .get(key)
            .is_some_and(|e| now >= e.expires_at);
        if expired {
            inner.remove_key(key);
            self.evictions.fetch_add(1, Ordering::Relaxed);
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let Some(old_seq) = inner.entries.get(key).map(|e| e.seq) else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let new_seq = inner.alloc_seq();
        inner.lru.remove(&old_seq);
        inner.lru.insert(new_seq, key.to_string());
        let val = inner.entries.get_mut(key).map(|e| {
            e.seq = new_seq;
            e.value.clone()
        });
        if val.is_some() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
        val
    }

    pub fn put(&self, key: String, value: Value, ttl_secs: u64) {
        if ttl_secs == 0 {
            return;
        }
        let now = Instant::now();
        let expires_at = now + Duration::from_secs(ttl_secs);
        let Ok(mut inner) = self.inner.lock() else {
            return;
        };
        if inner.entries.contains_key(&key) {
            inner.remove_key(&key);
        } else if inner.entries.len() >= self.max_entries {
            let pruned = inner.prune_expired(now);
            if pruned > 0 {
                self.evictions.fetch_add(pruned, Ordering::Relaxed);
            }
            while inner.entries.len() >= self.max_entries {
                let Some((_, oldest_key)) = inner.lru.pop_first() else {
                    break;
                };
                inner.entries.remove(&oldest_key);
                self.evictions.fetch_add(1, Ordering::Relaxed);
            }
        }
        let seq = inner.alloc_seq();
        inner.lru.insert(seq, key.clone());
        inner.entries.insert(
            key,
            CacheEntry {
                value,
                expires_at,
                seq,
            },
        );
    }

    pub fn clear(&self) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.entries.clear();
            inner.lru.clear();
        }
    }

    pub fn len(&self) -> usize {
        self.inner.lock().map(|g| g.entries.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn hit_rate(&self) -> f64 {
        let h = self.hits.load(Ordering::Relaxed);
        let m = self.misses.load(Ordering::Relaxed);
        let total = h.saturating_add(m);
        if total == 0 {
            0.0
        } else {
            (h as f64) / (total as f64)
        }
    }

    pub fn stats_json(&self) -> Value {
        json!({
            "entries": self.len(),
            "max_entries": self.max_entries,
            "max_temp": self.max_temp,
            "hits": self.hits.load(Ordering::Relaxed),
            "misses": self.misses.load(Ordering::Relaxed),
            "evictions": self.evictions.load(Ordering::Relaxed),
            "hit_rate": self.hit_rate(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn cache_isolates_tenants_and_canonicalizes_keys() {
        let b1 = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.0,
            "response_format": {"type": "json_object"}
        });
        let b2 = json!({
            "response_format": {"type": "json_object"},
            "temperature": 0.0,
            "messages": [{"content": "hi", "role": "user"}]
        });
        let k1 = ResponseCache::cache_key("t1", "Coding-Agent", &b1);
        let k2 = ResponseCache::cache_key("t1", "coding-agent", &b2);
        let k3 = ResponseCache::cache_key("t2", "coding-agent", &b1);
        assert_eq!(k1, k2);
        assert_ne!(k1, k3);
    }

    #[test]
    fn cache_enforces_temp_stream_lru_and_ttl() {
        let cache = ResponseCache::new(16, 0.2);
        assert!(cache.is_cacheable(&json!({"messages": [], "temperature": 0.0})));
        assert!(!cache.is_cacheable(&json!({"messages": [], "temperature": 0.7})));
        assert!(!cache.is_cacheable(&json!({"messages": [], "stream": true})));

        for i in 0..20 {
            cache.put(format!("k{i}"), json!({"i": i}), 60);
        }
        assert_eq!(cache.len(), 16);
        assert!(cache.get("k0").is_none());
        assert_eq!(cache.get("k19"), Some(json!({"i": 19})));
        assert!(cache.hit_rate() > 0.0 && cache.hit_rate() < 1.0);

        cache.put("exp".into(), json!({"ok": true}), 1);
        thread::sleep(Duration::from_millis(1050));
        assert!(cache.get("exp").is_none());
        cache.clear();
        assert!(cache.is_empty());
    }
}
