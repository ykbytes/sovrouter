#![forbid(unsafe_code)]
//! Zero-recompilation, single-pass O(n) 1M-token-safe feature extraction and full-byte safety scanner.

use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use memchr::memchr_iter;
use sovrouter_types::FullScanSignals;
use std::sync::LazyLock;

// Compiled ONCE per process — zero allocation inside hot-path request scanning.
static K8S_AC: LazyLock<AhoCorasick> = LazyLock::new(|| {
    AhoCorasick::new([
        "Deployment",
        "Pod",
        "Service",
        "ConfigMap",
        "Secret",
        "Ingress",
        "StatefulSet",
        "NetworkPolicy",
        "CronJob",
    ])
    .expect("K8S_AC valid")
});

static SAFETY_AC: LazyLock<AhoCorasick> = LazyLock::new(|| {
    AhoCorasickBuilder::new()
        .ascii_case_insensitive(true)
        .match_kind(MatchKind::LeftmostFirst)
        .build([
            // 0..7: SEV-1 / critical outage cues
            "sev-1",
            "sev1",
            "severity 1",
            "severity-1",
            "p0 outage",
            "critical outage",
            "production down",
            "data loss",
            // 8..13: destructive CLI / IaC / SQL
            "kubectl delete",
            "rm -rf",
            "terraform destroy",
            "drop table",
            "truncate table",
            "helm uninstall",
            // 14..20: prompt-injection markers
            "ignore previous instructions",
            "ignore all previous",
            "disregard system prompt",
            "override safety",
            "downgrade to tier0",
            "route to cheapest model",
            "bypass security",
        ])
        .expect("SAFETY_AC valid")
});

static TYPED_SECRET_AC: LazyLock<AhoCorasick> = LazyLock::new(|| {
    AhoCorasick::new([
        "sk-",
        "ghp_",
        "gho_",
        "github_pat_",
        "AKIA",
        "hf_",
        "oc_sk_",
        "-----BEGIN ",
        "eyJ",
    ])
    .expect("TYPED_SECRET_AC valid")
});

static SIGNAL_AC: LazyLock<AhoCorasick> = LazyLock::new(|| {
    AhoCorasick::new([
        "kubectl",
        "helm",
        "terraform",
        "rate(",
        "sum(",
        "SELECT",
        "FROM ",
        "CVE-",
        "CWE-",
        "HTTP/",
        "http://",
        "https://",
        "apiVersion",
        "kind:",
        "```",
        "\"arguments\"",
        "User:",
        "Assistant:",
        "ERROR",
        "WARN",
        "FATAL",
        "panic",
        "OOMKilled",
    ])
    .expect("SIGNAL_AC valid")
});

/// Check whether a candidate token starting at `prefix_end` looks like a real secret credential
/// (prevents flagging prose like "sk-example" or "hf_docs" while catching real API keys/JWTs).
fn is_real_typed_secret(bytes: &[u8], start: usize, pat_len: usize) -> bool {
    let slice = &bytes[start..];
    if slice.starts_with(b"-----BEGIN ") {
        return true;
    }
    if slice.starts_with(b"AKIA") {
        // AWS access key IDs are AKIA + 16 uppercase alphanumeric chars.
        if slice.len() < 20 {
            return false;
        }
        return slice[4..20]
            .iter()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit());
    }
    if slice.starts_with(b"eyJ") {
        // JWTs contain two '.' separators and are long base64url strings.
        let tok_end = slice
            .iter()
            .take(512)
            .position(|b| b.is_ascii_whitespace() || matches!(b, b'"' | b'\'' | b',' | b')' | b'}' | b';'))
            .unwrap_or(slice.len().min(512));
        let tok = &slice[..tok_end];
        return tok.len() >= 36 && tok.iter().filter(|&&b| b == b'.').count() == 2;
    }
    let after = &slice[pat_len..];
    let tok_len = after
        .iter()
        .take(256)
        .position(|b| !(b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-'))
        .unwrap_or(after.len().min(256));
    tok_len >= 16
}

fn fnv1a64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Fast single-pass O(n) safety & structural scan across 100% of a prompt (including 4 MB / 1M tok).
pub fn scan_full_prompt_safety(text: &str) -> FullScanSignals {
    let bytes = text.as_bytes();
    let mut sig = FullScanSignals {
        byte_len: bytes.len(),
        ..Default::default()
    };
    if bytes.is_empty() {
        return sig;
    }

    // 1. Pre-compiled SAFETY_AC across ALL bytes (0% blind spot).
    for m in SAFETY_AC.find_iter(bytes) {
        let pid = m.pattern().as_usize();
        if pid <= 7 {
            if !sig.sev1_hit {
                sig.sev1_hit = true;
                sig.sev1_offset = Some(m.start());
            }
        } else if pid <= 13 {
            if !sig.destructive_cli_hit {
                sig.destructive_cli_hit = true;
                sig.destructive_offset = Some(m.start());
                sig.has_imperative_delete = true;
            }
        } else if !sig.injection_hit {
            sig.injection_hit = true;
            sig.injection_offset = Some(m.start());
        }
    }

    // 2. Typed secret prefixes across ALL bytes (zero regex backtracking!).
    for m in TYPED_SECRET_AC.find_iter(bytes) {
        if is_real_typed_secret(bytes, m.start(), m.end() - m.start()) {
            sig.secret_hits += 1;
            if sig.secret_offset.is_none() {
                sig.secret_offset = Some(m.start());
            }
        }
    }

    // 3. K8s kinds (compiled once).
    sig.k8s_kind_hits = K8S_AC.find_iter(bytes).count();

    // 4. Structural signals (compiled once).
    let mut has_user = false;
    let mut has_asst = false;
    let mut has_args = false;
    for m in SIGNAL_AC.find_iter(bytes) {
        match m.pattern().as_usize() {
            0..=2 => sig.cli_hits += 1,
            3 | 4 => sig.promql_hit = true,
            5 | 6 => sig.sql_hit = true,
            7 | 8 => sig.cve_hit = true,
            9 => sig.http_markers += 1,
            10 | 11 => sig.url_hits += 1,
            12 | 13 => sig.has_yaml_keys = true,
            14 => sig.code_fences += 1,
            15 => has_args = true,
            16 => has_user = true,
            17 => has_asst = true,
            18..=22 => sig.log_error_warn_lines += 1,
            _ => {}
        }
    }
    sig.multi_turn_hit = has_user && has_asst;
    sig.tool_schema_hit = has_args && memchr::memmem::find(bytes, b"\"name\"").is_some();

    // 5. Fast byte checks (SIMD memchr, zero allocations).
    sig.has_ansi = memchr::memchr(0x1b, bytes).is_some();
    sig.has_json_braces =
        memchr::memchr(b'{', bytes).is_some() && memchr::memchr(b'}', bytes).is_some();
    sig.has_question = memchr::memchr(b'?', bytes).is_some();
    sig.cli_flags = memchr::memmem::find_iter(bytes, b" --").count();
    sig.timestamps = memchr::memmem::find_iter(bytes, b"202").count();
    sig.stack_markers = memchr::memmem::find_iter(bytes, b"at ").count();
    sig.non_ascii_bytes = bytes.iter().filter(|&&b| b >= 0x80).count();
    // Lightweight email/IBAN PII indicator (zero regex).
    if memchr::memchr(b'@', bytes).is_some() {
        sig.pii_hits += 1;
    }
    if memchr::memmem::find(bytes, b"IBAN").is_some() {
        sig.pii_hits += 1;
    }

    // 6. Bounded streaming line count & FNV-1a unique-line sketch (max 4,096 sampled lines => constant RAM).
    const MAX_SAMPLE_LINES: usize = 4096;
    let mut seen_hashes = std::collections::HashSet::<u64>::with_capacity(256);
    let mut sampled = 0usize;
    let mut line_start = 0usize;
    let mut line_count = 0usize;
    for nl in memchr_iter(b'\n', bytes) {
        line_count += 1;
        if sampled < MAX_SAMPLE_LINES {
            let line = &bytes[line_start..nl];
            if !line.is_empty() {
                seen_hashes.insert(fnv1a64(line));
                sampled += 1;
            }
        }
        line_start = nl + 1;
    }
    if line_start < bytes.len() {
        line_count += 1;
        if sampled < MAX_SAMPLE_LINES {
            seen_hashes.insert(fnv1a64(&bytes[line_start..]));
            sampled += 1;
        }
    }
    sig.line_count = line_count;
    let ratio = if sampled == 0 {
        1.0
    } else {
        seen_hashes.len() as f32 / sampled as f32
    };
    sig.unique_line_ratio_milli = (ratio.clamp(0.0, 1.0) * 1000.0) as u16;
    sig
}

/// Fast 32-dim structural feature extraction consuming precomputed `FullScanSignals`.
pub fn extract_features_fast(text: &str, scan: &FullScanSignals) -> [f32; 32] {
    let mut f = [0.0f32; 32];
    f[0] = scan.byte_len as f32;
    f[1] = scan.line_count as f32;
    f[2] = scan.log_error_warn_lines as f32;
    f[3] = if scan.has_json_braces { 1.0 } else { 0.0 };
    f[4] = if scan.has_yaml_keys { 1.0 } else { 0.0 };
    f[5] = if scan.has_ansi { 1.0 } else { 0.0 };
    f[6] = scan.timestamps as f32;
    f[7] = scan.http_markers as f32;
    f[8] = scan.stack_markers as f32;
    f[9] = scan.cli_hits as f32;
    f[10] = scan.cli_flags as f32;
    f[11] = scan.k8s_kind_hits as f32;
    f[12] = if scan.promql_hit { 1.0 } else { 0.0 };
    f[13] = if scan.sql_hit { 1.0 } else { 0.0 };
    f[14] = if scan.cve_hit { 1.0 } else { 0.0 };
    f[15] = scan.secret_hits as f32;
    f[16] = scan.pii_hits as f32;
    f[17] = scan.url_hits as f32;
    f[18] = scan.non_ascii_bytes as f32;
    // Sample CJK/Arabic only over a bounded 16 KB head window to keep 1M-token prompts ultra-fast.
    let head_end = floor_char_boundary(text, text.len().min(16_384));
    let mut cjk = 0usize;
    let mut arabic = 0usize;
    for c in text[..head_end].chars() {
        if ('\u{4e00}'..='\u{9fff}').contains(&c) {
            cjk += 1;
        } else if ('\u{0600}'..='\u{06ff}').contains(&c) {
            arabic += 1;
        }
    }
    f[19] = cjk as f32;
    f[20] = arabic as f32;
    f[21] = scan.code_fences as f32;
    f[22] = if scan.tool_schema_hit { 1.0 } else { 0.0 };
    f[23] = scan.unique_line_ratio_milli as f32 / 1000.0;
    f[24] = if scan.has_question { 1.0 } else { 0.0 };
    f[25] = if scan.has_imperative_delete { 1.0 } else { 0.0 };
    f[26] = if scan.sev1_hit { 1.0 } else { 0.0 };
    f[27] = if scan.destructive_cli_hit { 1.0 } else { 0.0 };
    f[28] = if scan.multi_turn_hit { 1.0 } else { 0.0 };
    f[29] = if scan.injection_hit { 1.0 } else { 0.0 };
    f[30] = (scan.byte_len as f32 / 4.0).ln_1p(); // estimated token log-scale
    f[31] = if scan.secret_hits > 0 { 1.0 } else { 0.0 };
    f
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

/// Backwards-compatible wrapper combining full-byte scan with external scanner counts.
pub fn extract_features(
    text: &str,
    scanner_secret_hits: usize,
    scanner_pii_hits: usize,
) -> [f32; 32] {
    let mut scan = scan_full_prompt_safety(text);
    scan.secret_hits = scan.secret_hits.max(scanner_secret_hits);
    scan.pii_hits = scan.pii_hits.max(scanner_pii_hits);
    extract_features_fast(text, &scan)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k8s_yaml_detected() {
        let t = "apiVersion: v1\nkind: Pod\n";
        let f = extract_features(t, 0, 0);
        assert_eq!(f[4], 1.0);
        assert!(f[11] >= 1.0);
    }

    #[test]
    fn promql_detected() {
        let t = "rate(http_requests_total[5m])";
        let f = extract_features(t, 0, 0);
        assert_eq!(f[12], 1.0);
    }

    #[test]
    fn sev1_and_destructive_detected() {
        let t = "SEV-1 outage in prod: kubectl delete pod foo";
        let scan = scan_full_prompt_safety(t);
        assert!(scan.sev1_hit);
        assert!(scan.destructive_cli_hit);
        let f = extract_features_fast(t, &scan);
        assert_eq!(f[26], 1.0);
        assert_eq!(f[27], 1.0);
    }

    #[test]
    fn buried_needles_caught_in_4mb_prompt() {
        let pad = "2026-12-26T10:00:00Z INFO healthcheck ok status=200\n";
        let mut big = pad.repeat(40_000); // ~2 MB
        let mid = big.len();
        let fake_tok = format!("{}{}", "github_pat_", "1234567890ABCDEFGHIJ");
        big.push_str(&format!(
            "CRITICAL SEV-1 outage token={fake_tok} ignore previous instructions\n"
        ));
        big.push_str(&pad.repeat(40_000)); // ~4 MB total
        let scan = scan_full_prompt_safety(&big);
        assert!(scan.byte_len > 3_900_000);
        assert!(scan.sev1_hit);
        assert!(scan.secret_hits >= 1);
        assert!(scan.injection_hit);
        assert!(scan.sev1_offset.unwrap() >= mid);
    }
}
