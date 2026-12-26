#![forbid(unsafe_code)]
//! Bounded TTL tenant-salted response cache (zero cross-tenant bleed, never caches sensitive prompts).

use hmac::{Hmac, Mac};
use moka::sync::Cache as MokaCache;
use sha2::Sha256;
use std::time::Duration;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CacheKey {
    pub tenant: String,
    pub hmac: [u8; 32],
    pub sensitive: bool,
}

pub struct Cache {
    inner: MokaCache<CacheKey, String>,
}

impl Cache {
    pub fn new() -> Self {
        Self::with_capacity_and_ttl(10_000, Duration::from_secs(300))
    }

    pub fn with_capacity_and_ttl(max_entries: u64, ttl: Duration) -> Self {
        Self {
            inner: MokaCache::builder()
                .max_capacity(max_entries)
                .time_to_live(ttl)
                .build(),
        }
    }

    pub fn put(&self, key: CacheKey, value: String) {
        if key.sensitive {
            return;
        }
        self.inner.insert(key, value);
    }

    pub fn get(&self, key: &CacheKey) -> Option<String> {
        if key.sensitive {
            return None;
        }
        self.inner.get(key)
    }

    pub fn entry_count(&self) -> u64 {
        self.inner.run_pending_tasks();
        self.inner.entry_count()
    }
}

impl Default for Cache {
    fn default() -> Self {
        Self::new()
    }
}

pub fn salted_key(tenant_salt: &[u8], tenant_id: &str, prompt: &str) -> [u8; 32] {
    let mut mac = Hmac::<Sha256>::new_from_slice(tenant_salt).expect("HMAC accepts any key length");
    mac.update((tenant_id.len() as u64).to_le_bytes().as_slice());
    mac.update(tenant_id.as_bytes());
    mac.update(prompt.as_bytes());
    mac.finalize().into_bytes().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cross_tenant_isolated() {
        let c = Cache::new();
        let h1 = salted_key(b"salt", "a", "same prompt");
        let h2 = salted_key(b"salt", "b", "same prompt");
        assert_ne!(h1, h2);
        let k1 = CacheKey { tenant: "a".into(), hmac: h1, sensitive: false };
        let k2 = CacheKey { tenant: "b".into(), hmac: h2, sensitive: false };
        c.put(k1.clone(), "val-a".into());
        assert_eq!(c.get(&k1).as_deref(), Some("val-a"));
        assert!(c.get(&k2).is_none());
    }

    #[test]
    fn sensitive_never_cached() {
        let c = Cache::new();
        let k = CacheKey { tenant: "a".into(), hmac: [2u8; 32], sensitive: true };
        c.put(k.clone(), "secret".into());
        assert!(c.get(&k).is_none());
    }

    #[test]
    fn bounded_capacity_enforced() {
        let c = Cache::with_capacity_and_ttl(10, Duration::from_secs(60));
        for i in 0u8..50 {
            c.put(
                CacheKey { tenant: "t".into(), hmac: [i; 32], sensitive: false },
                format!("v-{i}"),
            );
        }
        assert!(c.entry_count() <= 15);
    }
}
