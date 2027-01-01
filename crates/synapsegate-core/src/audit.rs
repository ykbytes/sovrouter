#![forbid(unsafe_code)]

use dashmap::DashMap;
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use std::collections::VecDeque;
use std::sync::Mutex;
use zeroize::Zeroizing;

type HmacSha256 = Hmac<Sha256>;

struct TenantSalt {
    generation: u64,
    key: Zeroizing<Vec<u8>>,
}

/// Per-tenant rotatable CSPRNG HMAC salt store enabling genuine GDPR crypto-shredding:
/// every 32-byte key is drawn from OS entropy (`getrandom`), and rotating a tenant's salt
/// atomically overwrites and zeroizes the previous key via `Zeroizing`.
pub struct TenantSaltStore {
    max_tenants: usize,
    salts: DashMap<String, TenantSalt>,
}

impl Default for TenantSaltStore {
    fn default() -> Self {
        Self::new()
    }
}

impl TenantSaltStore {
    pub fn new() -> Self {
        Self {
            max_tenants: 4096,
            salts: DashMap::new(),
        }
    }

    fn random_key() -> Zeroizing<Vec<u8>> {
        let mut buf = vec![0u8; 32];
        getrandom::getrandom(&mut buf).expect("OS CSPRNG unavailable for GDPR salt generation");
        Zeroizing::new(buf)
    }

    pub fn hash_for_tenant(&self, tenant: &str, content: &str) -> (u64, String) {
        if !self.salts.contains_key(tenant) && self.salts.len() >= self.max_tenants {
            // Bound memory against unauthenticated tenant-header flooding.
            let ephemeral_key = Self::random_key();
            let mut mac =
                HmacSha256::new_from_slice(&ephemeral_key).expect("HMAC-SHA256 accepts 32-byte key");
            mac.update(content.as_bytes());
            return (0, hex::encode(mac.finalize().into_bytes()));
        }
        let entry = self.salts.entry(tenant.to_string()).or_insert_with(|| TenantSalt {
            generation: 1,
            key: Self::random_key(),
        });
        let mut mac =
            HmacSha256::new_from_slice(&entry.key).expect("HMAC-SHA256 accepts any key length");
        mac.update(content.as_bytes());
        let hex_digest = hex::encode(mac.finalize().into_bytes());
        (entry.generation, hex_digest)
    }

    /// Atomically crypto-shreds the previous tenant salt (dropped & zeroized via `Zeroizing`)
    /// and advances the generation counter.
    pub fn rotate_salt(&self, tenant: &str) -> u64 {
        let new_key = Self::random_key();
        let mut entry = self.salts.entry(tenant.to_string()).or_insert_with(|| TenantSalt {
            generation: 0,
            key: Zeroizing::new(Vec::new()),
        });
        entry.generation = entry.generation.saturating_add(1);
        entry.key = new_key;
        entry.generation
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditEntry {
    pub timestamp_unix_ms: u64,
    pub tenant_id: String,
    pub salt_generation: u64,
    pub prompt_hmac: String,
    pub endpoint: String,
    pub selected_model: String,
    pub domain: String,
    pub shield_action: String,
    pub propensity: f64,
    pub estimated_cost_usd: f64,
    pub latency_ms: f64,
    #[serde(default)]
    pub request_id: String,
    #[serde(default)]
    pub preset: Option<String>,
    #[serde(default)]
    pub rule_matched: Option<String>,
    #[serde(default)]
    pub thinking_mode: Option<String>,
    #[serde(default)]
    pub saved_usd: f64,
    #[serde(default)]
    pub ttft_ms: Option<f64>,
    #[serde(default)]
    pub cache_hit: bool,
    #[serde(default)]
    pub escalated: bool,
    #[serde(default)]
    pub guard_mode: Option<String>,
    #[serde(default)]
    pub feedback: Option<f64>,
}

/// Bounded O(1) ring-buffer audit log (`VecDeque`) storing HMAC-pseudonymized metadata only.
pub struct AuditLog {
    capacity: usize,
    buf: Mutex<VecDeque<AuditEntry>>,
}

impl AuditLog {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(64),
            buf: Mutex::new(VecDeque::with_capacity(capacity.max(64))),
        }
    }

    pub fn push(&self, entry: AuditEntry) {
        if let Ok(mut guard) = self.buf.lock() {
            if guard.len() >= self.capacity {
                guard.pop_front();
            }
            guard.push_back(entry);
        }
    }

    pub fn recent(&self, limit: usize) -> Vec<AuditEntry> {
        let Ok(guard) = self.buf.lock() else {
            return Vec::new();
        };
        guard.iter().rev().take(limit).cloned().collect()
    }

    pub fn len(&self) -> usize {
        self.buf.lock().map(|g| g.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Attaches a user/client feedback rating (`[0.0, 1.0]`) to the most recent matching
    /// `request_id` entry and returns its `selected_model` so the caller can update the bandit.
    pub fn set_feedback(&self, request_id: &str, rating: f64) -> Option<String> {
        if request_id.is_empty() || !rating.is_finite() {
            return None;
        }
        let clamped = rating.clamp(0.0, 1.0);
        let mut guard = self.buf.lock().ok()?;
        for entry in guard.iter_mut().rev() {
            if entry.request_id == request_id {
                entry.feedback = Some(clamped);
                return Some(entry.selected_model.clone());
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crypto_shredding_changes_digest_after_rotation() {
        let store = TenantSaltStore::new();
        let (g1, h1) = store.hash_for_tenant("eu-bank", "sensitive prompt");
        let (g1_b, h1_b) = store.hash_for_tenant("eu-bank", "sensitive prompt");
        assert_eq!(g1, g1_b);
        assert_eq!(h1, h1_b);
        let g2 = store.rotate_salt("eu-bank");
        assert_eq!(g2, g1 + 1);
        let (g2_check, h2) = store.hash_for_tenant("eu-bank", "sensitive prompt");
        assert_eq!(g2_check, g2);
        assert_ne!(h1, h2);
    }

    #[test]
    fn audit_log_caps_at_capacity() {
        let log = AuditLog::new(64);
        for i in 0..100 {
            log.push(AuditEntry {
                timestamp_unix_ms: i,
                tenant_id: "t".into(),
                salt_generation: 1,
                prompt_hmac: "abc".into(),
                endpoint: "/v1/chat/completions".into(),
                selected_model: "m".into(),
                domain: "coding".into(),
                shield_action: "allow".into(),
                propensity: 1.0,
                estimated_cost_usd: 0.001,
                latency_ms: 4.0,
                request_id: format!("req-{i}"),
                preset: Some("coding-agent".into()),
                rule_matched: None,
                thinking_mode: Some("low".into()),
                saved_usd: 0.002,
                ttft_ms: Some(150.0),
                cache_hit: false,
                escalated: false,
                guard_mode: Some("sanitize".into()),
                feedback: None,
            });
        }
        assert_eq!(log.len(), 64);
        assert_eq!(log.recent(1)[0].timestamp_unix_ms, 99);
        let model = log.set_feedback("req-99", 1.0);
        assert_eq!(model.as_deref(), Some("m"));
        assert_eq!(log.recent(1)[0].feedback, Some(1.0));
        assert!(log.set_feedback("req-0", 0.0).is_none());
    }
}
