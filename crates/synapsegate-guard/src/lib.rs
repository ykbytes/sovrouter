#![forbid(unsafe_code)]
//! `synapsegate-guard` — Zero-unsafe Rust implementation of SynapseGuard Layers 1, 2, 3a, 4
//! (Unicode/Homoglyph/Encoding canonicalizer, SHA-256 MCP Tool Pinner, precision-tuned
//! prompt-injection & Luhn/IBAN/RFC-email secret scanner, outbound argument egress firewall)
//! plus message-safe Drain3 log compaction that never mutates system/assistant/tool_calls.

pub mod canonicalizer;
pub mod compactor;
pub mod egress;
pub mod mcp_pinner;
pub mod rules;
pub mod sanitize;

pub use canonicalizer::{CanonicalResult, canonicalize};
pub use compactor::{CompactionStats, collapse_repetitive_logs, compact_chat_messages_safely};
pub use egress::{EgressPolicyFirewall, EgressVerdict};
pub use mcp_pinner::{McpToolPinner, PinVerdict, canonical_tool_digest};
pub use rules::{RuleVerdict, SecretPiiReport, scan_rules, scan_secrets_and_pii};
pub use sanitize::{
    PiiFinding, REDACTED_MARKER, RedactResult, SanitizeResult, has_sensitive_data,
    redact_secrets_and_pii, sanitize_untrusted_text,
};
