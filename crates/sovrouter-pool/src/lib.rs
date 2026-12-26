#![forbid(unsafe_code)]
//! Replica pool + tenant-salted prefix affinity (PromptPeek defense) + SGLang vs vLLM hashing.

use sha2::{Digest, Sha256};
use sovrouter_types::ContextPool;
use std::collections::HashMap;

pub const STALE_SECS: u64 = 15;
pub const NONE_HASH: [u8; 32] = [0u8; 32];

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Replica {
    pub id: String,
    pub in_flight: u32,
    pub saturation_inflight: u32,
    pub pool: ContextPool,
}

pub fn pool_for_ctx(tokens: usize) -> ContextPool {
    if tokens <= 8_192 {
        ContextPool::Short
    } else {
        ContextPool::Long
    }
}

/// SGLang raw chained SHA-256: no NONE_HASH seed, first 8 digest bytes big-endian signed i64.
pub fn sglang_hash(parent: Option<[u8; 32]>, tokens: &[u32], page_size: usize) -> i64 {
    let mut h = Sha256::new();
    if let Some(p) = parent {
        h.update(p);
    }
    for chunk in tokens.chunks(page_size.max(1)) {
        for t in chunk {
            h.update(t.to_le_bytes());
        }
    }
    let d = h.finalize();
    i64::from_be_bytes(d[..8].try_into().unwrap())
}

/// vLLM: block-0 seeded with NONE_HASH, last 8 digest bytes little-endian signed i64.
pub fn vllm_hash(parent: Option<[u8; 32]>, tokens: &[u32]) -> i64 {
    let mut h = Sha256::new();
    match parent {
        Some(p) => h.update(p),
        None => h.update(NONE_HASH),
    }
    for t in tokens {
        h.update(t.to_le_bytes());
    }
    let d = h.finalize();
    i64::from_le_bytes(d[24..32].try_into().unwrap())
}

/// Tenant-salted radix affinity map — ALWAYS mixes `tenant_salt` into every lookup key
/// to prevent cross-tenant prefix probing (PromptPeek, NDSS 2025).
pub struct PrefixAffinityMap {
    pub tenant_salt: [u8; 16],
    pub map: HashMap<[u8; 32], String>,
}

impl PrefixAffinityMap {
    pub fn new(salt: [u8; 16]) -> Self {
        Self {
            tenant_salt: salt,
            map: HashMap::new(),
        }
    }

    /// Derive an isolated per-tenant key mixing `tenant_salt`, optional per-request `tenant_id`,
    /// engine-specific block hash, and normalized token prefix.
    pub fn salted_prefix_key(&self, tenant_id: &str, engine_hash: i64, tokens: &[u32]) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(self.tenant_salt);
        h.update((tenant_id.len() as u64).to_le_bytes());
        h.update(tenant_id.as_bytes());
        h.update(engine_hash.to_le_bytes());
        let norm = self.normalize(tokens);
        for t in norm {
            h.update(t.to_le_bytes());
        }
        h.finalize().into()
    }

    /// Strip volatile leading tokens (defeats shared system-prompt hot-spot clustering).
    pub fn normalize<'a>(&self, tokens: &'a [u32]) -> &'a [u32] {
        if tokens.len() > 4 {
            &tokens[4..]
        } else {
            tokens
        }
    }

    pub fn record(&mut self, tenant_id: &str, engine_hash: i64, tokens: &[u32], replica_id: String) {
        let key = self.salted_prefix_key(tenant_id, engine_hash, tokens);
        self.map.insert(key, replica_id);
    }

    pub fn affinity(&self, tenant_id: &str, engine_hash: i64, tokens: &[u32], stale: bool) -> Option<&String> {
        if stale {
            return None;
        }
        let key = self.salted_prefix_key(tenant_id, engine_hash, tokens);
        self.map.get(&key)
    }
}

pub fn spill_if_saturated(r: &Replica) -> bool {
    r.in_flight >= r.saturation_inflight
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sglang_and_vllm_hashes_differ() {
        let toks = vec![1u32, 2, 3, 4, 5, 6];
        assert_ne!(sglang_hash(None, &toks, 4), vllm_hash(None, &toks));
    }

    #[test]
    fn tenant_salt_and_id_strictly_isolate_identical_prefixes() {
        let toks = vec![1u32, 2, 3, 4, 5, 6, 7, 8];
        let eh = sglang_hash(None, &toks, 4);
        let m1 = PrefixAffinityMap::new([1u8; 16]);
        let m2 = PrefixAffinityMap::new([2u8; 16]);
        assert_ne!(
            m1.salted_prefix_key("tenant-a", eh, &toks),
            m2.salted_prefix_key("tenant-a", eh, &toks)
        );
        let mut m = PrefixAffinityMap::new([7u8; 16]);
        m.record("tenant-a", eh, &toks, "replica-a".into());
        assert_eq!(m.affinity("tenant-a", eh, &toks, false).map(String::as_str), Some("replica-a"));
        assert!(m.affinity("tenant-b", eh, &toks, false).is_none());
        assert!(m.affinity("tenant-a", eh, &toks, true).is_none()); // stale decays affinity to 0
    }

    #[test]
    fn spill_valve_and_pool_partition() {
        let r = Replica {
            id: "r".into(),
            in_flight: 8,
            saturation_inflight: 8,
            pool: ContextPool::Short,
        };
        assert!(spill_if_saturated(&r));
        assert_eq!(pool_for_ctx(4_096), ContextPool::Short);
        assert_eq!(pool_for_ctx(65_536), ContextPool::Long);
    }
}
