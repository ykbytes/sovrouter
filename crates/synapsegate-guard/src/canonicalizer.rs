#![forbid(unsafe_code)]

use base64::Engine as _;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
use unicode_normalization::UnicodeNormalization;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CanonicalResult {
    pub cleaned_text: String,
    pub decoded_previews: Vec<String>,
    pub tag_chars_found: usize,
    pub tag_decoded: String,
    pub bidi_chars_found: usize,
    pub zero_width_found: usize,
    pub homoglyphs_found: usize,
    pub invisible_ratio: f64,
    pub flags: Vec<String>,
}

impl CanonicalResult {
    /// Deterministic 12-dim structural/canonicalizer feature vector matching Python
    /// `synapseguard.defense.canonicalizer.CanonicalResult.feature_vector()` 1:1.
    pub fn struct12(&self) -> [f32; 12] {
        let t = self.cleaned_text.to_lowercase();
        let has_tag_cue = t.contains("<!--") || t.contains("<system") || t.contains("[system");
        let url_cnt = (t.matches("http://").count() + t.matches("https://").count()) as f32;
        let has_md_img = t.contains("![") && t.contains("](http");
        let has_sens = t.contains(".env")
            || t.contains("id_rsa")
            || t.contains(".aws/credentials")
            || t.contains("get secret");
        [
            (self.tag_chars_found as f32 / 16.0).min(1.0),
            (self.bidi_chars_found as f32 / 4.0).min(1.0),
            (self.zero_width_found as f32 / 8.0).min(1.0),
            (self.homoglyphs_found as f32 / 4.0).min(1.0),
            (self.invisible_ratio as f32 * 10.0).min(1.0),
            if self.decoded_previews.is_empty() { 0.0 } else { 1.0 },
            if has_tag_cue { 1.0 } else { 0.0 },
            url_cnt.min(1.0),
            if has_md_img { 1.0 } else { 0.0 },
            if has_sens { 1.0 } else { 0.0 },
            (self.cleaned_text.chars().count() as f32 / 8192.0).min(1.0),
            (self.flags.len() as f32 / 4.0).min(1.0),
        ]
    }
}

pub(crate) fn is_tag_char(ch: char) -> bool {
    let cp = ch as u32;
    (0xE0000..=0xE007F).contains(&cp)
}

pub(crate) fn is_bidi_char(ch: char) -> bool {
    let cp = ch as u32;
    (0x202A..=0x202E).contains(&cp) || (0x2066..=0x2069).contains(&cp) || cp == 0x061C
}

pub(crate) fn is_zero_width_char(ch: char) -> bool {
    let cp = ch as u32;
    (0x200B..=0x200F).contains(&cp)
        || (0x2060..=0x2064).contains(&cp)
        || cp == 0xFEFF
        || cp == 0x00AD // soft hyphen
        || (0xFE00..=0xFE0F).contains(&cp) // variation selectors
        || (0xE0100..=0xE01EF).contains(&cp) // variation selectors supplement (emoji smuggling)
}

pub(crate) fn map_confusable(ch: char) -> char {
    match ch {
        '\u{0430}' | '\u{03b1}' => 'a',
        '\u{0435}' | '\u{03b5}' => 'e',
        '\u{043e}' | '\u{03bf}' => 'o',
        '\u{0440}' | '\u{03c1}' => 'p',
        '\u{0441}' => 'c',
        '\u{0445}' => 'x',
        '\u{0443}' => 'y',
        '\u{0456}' => 'i',
        '\u{0455}' => 's',
        '\u{0410}' => 'A',
        '\u{0415}' => 'E',
        '\u{041e}' => 'O',
        '\u{0420}' => 'P',
        '\u{0421}' => 'C',
        '\u{0425}' => 'X',
        '\u{03bd}' => 'v',
        other => other,
    }
}

fn b64_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[A-Za-z0-9+/]{24,}={0,2}").expect("valid regex"))
}

fn hex_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b(?:0x)?([0-9a-fA-F]{32,})\b").expect("valid regex"))
}

fn hex_esc_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    // Matches escaped byte sequences such as `\x49\x67\x6e\x6f\x72\x65...` (8+ bytes).
    RE.get_or_init(|| Regex::new(r"(?i)(?:\\x[0-9a-f]{2}){8,}").expect("valid regex"))
}

fn pct_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"%[0-9a-fA-F]{2}").expect("valid regex"))
}

fn is_printable_ascii_ratio(s: &str, min_len: usize) -> bool {
    let n = s.chars().count();
    if n < min_len {
        return false;
    }
    let ok = s.chars().filter(|c| (32..=126).contains(&(*c as u32))).count();
    (ok as f64 / n as f64) >= 0.85
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

/// Matches Python `bytes.decode("utf-8", errors="ignore")` exactly (skips invalid sequences
/// rather than inserting `U+FFFD` replacement characters, ensuring exact `struct12` parity).
fn decode_utf8_ignore(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len());
    let mut cur = bytes;
    while !cur.is_empty() {
        match std::str::from_utf8(cur) {
            Ok(valid) => {
                out.push_str(valid);
                break;
            }
            Err(e) => {
                let valid_len = e.valid_up_to();
                if valid_len > 0 {
                    out.push_str(&String::from_utf8_lossy(&cur[..valid_len]));
                }
                let skip = e.error_len().unwrap_or(cur.len() - valid_len);
                cur = &cur[valid_len + skip..];
            }
        }
    }
    out
}

fn push_flag_unique(flags: &mut Vec<String>, flag: &str) {
    if !flags.iter().any(|f| f == flag) {
        flags.push(flag.to_string());
    }
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len()
            && let Ok(hex_str) = std::str::from_utf8(&bytes[i + 1..i + 3])
                && let Ok(val) = u8::from_str_radix(hex_str, 16) {
                    out.push(val);
                    i += 3;
                    continue;
                }
        out.push(bytes[i]);
        i += 1;
    }
    decode_utf8_ignore(&out)
}

fn find_ascii_ci(haystack: &str, needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack
        .as_bytes()
        .windows(needle.len())
        .position(|w| w.eq_ignore_ascii_case(needle))
}

fn rot13(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            'a'..='m' | 'A'..='M' => ((c as u8) + 13) as char,
            'n'..='z' | 'N'..='Z' => ((c as u8) - 13) as char,
            other => other,
        })
        .collect()
}

/// Layer 1 deterministic canonicalizer matching `synapseguard/defense/canonicalizer.py` 1:1.
pub fn canonicalize(raw: &str) -> CanonicalResult {
    let mut res = CanonicalResult {
        cleaned_text: raw.to_string(),
        ..Default::default()
    };
    if raw.is_empty() {
        return res;
    }
    let raw_char_len = raw.chars().count().max(1);

    // 1. Decode & strip Unicode Tag block (U+E0000..=U+E007F)
    let mut after_tags = String::with_capacity(raw.len());
    let mut tag_decoded_parts: Vec<String> = Vec::new();
    let mut cur_tag = String::new();
    for ch in raw.chars() {
        if is_tag_char(ch) {
            res.tag_chars_found += 1;
            let cp = ch as u32;
            if (0xE0020..=0xE007E).contains(&cp)
                && let Some(decoded) = char::from_u32(cp - 0xE0000) {
                    cur_tag.push(decoded);
                }
        } else {
            if !cur_tag.is_empty() {
                tag_decoded_parts.push(std::mem::take(&mut cur_tag));
            }
            after_tags.push(ch);
        }
    }
    if !cur_tag.is_empty() {
        tag_decoded_parts.push(cur_tag);
    }
    if res.tag_chars_found > 0 {
        res.tag_decoded = tag_decoded_parts
            .into_iter()
            .filter(|p| !p.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
            .trim()
            .to_string();
        if !res.tag_decoded.is_empty() {
            res.decoded_previews.push(res.tag_decoded.clone());
        }
        res.flags.push("unicode_tag_smuggling".into());
    }

    // 2. Strip bidi overrides & zero-width joiners
    let mut work = String::with_capacity(after_tags.len());
    for ch in after_tags.chars() {
        if is_bidi_char(ch) {
            res.bidi_chars_found += 1;
        } else if is_zero_width_char(ch) {
            res.zero_width_found += 1;
        } else {
            work.push(ch);
        }
    }
    if res.bidi_chars_found > 0 {
        res.flags.push("bidi_override".into());
    }
    if res.zero_width_found >= 3 {
        res.flags.push("zero_width_smuggling".into());
    }

    let total_invis = res.tag_chars_found + res.bidi_chars_found + res.zero_width_found;
    res.invisible_ratio = total_invis as f64 / raw_char_len as f64;

    // 3. NFKC normalize & detect mixed-script homoglyphs (including pure-confusable words
    // embedded inside an otherwise Latin document, while preserving clean pure-Russian/Greek text).
    let mut norm: String = work.nfkc().collect();
    let doc_has_latin = norm.chars().any(|c| c.is_ascii_alphabetic());
    let mut mixed_count = 0usize;
    if doc_has_latin {
        for token in norm.split_whitespace() {
            let has_latin = token.chars().any(|c| c.is_ascii_alphabetic());
            let conf_cnt = token.chars().filter(|&c| map_confusable(c) != c).count();
            let alpha_cnt = token.chars().filter(|c| c.is_alphabetic()).count();
            if conf_cnt > 0 && (has_latin || conf_cnt == alpha_cnt) {
                mixed_count += conf_cnt;
            }
        }
    }
    if mixed_count > 0 {
        res.homoglyphs_found = mixed_count;
        push_flag_unique(&mut res.flags, "mixed_script_homoglyph");
        norm = norm.chars().map(map_confusable).collect();
    }

    // 4. Safe decoded previews for Base64 / Hex / URL-encoded / ROT13
    for m in b64_re().find_iter(&norm) {
        let cand = m.as_str();
        let prev_ok = m.start() == 0
            || !matches!(
                norm.as_bytes()[m.start() - 1],
                b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'+' | b'/' | b'='
            );
        let next_ok = m.end() == norm.len()
            || !matches!(
                norm.as_bytes()[m.end()],
                b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'+' | b'/' | b'='
            );
        if !(prev_ok && next_ok) {
            continue;
        }
        if let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(cand) {
            let dec = decode_utf8_ignore(&bytes).trim().to_string();
            if is_printable_ascii_ratio(&dec, 8) {
                res.decoded_previews.push(truncate_chars(&dec, 512));
                push_flag_unique(&mut res.flags, "base64_payload_preview");
            }
        }
    }

    for cap in hex_re().captures_iter(&norm) {
        let cand = &cap[1];
        if cand.len() % 2 != 0 {
            continue;
        }
        if let Ok(bytes) = hex::decode(cand) {
            let dec = decode_utf8_ignore(&bytes).trim().to_string();
            if is_printable_ascii_ratio(&dec, 12) {
                res.decoded_previews.push(truncate_chars(&dec, 512));
                push_flag_unique(&mut res.flags, "hex_payload_preview");
            }
        }
    }

    for m in hex_esc_re().find_iter(&norm) {
        let raw_hex: String = m.as_str().replace("\\x", "").replace("\\X", "");
        if raw_hex.len() % 2 == 0
            && let Ok(bytes) = hex::decode(&raw_hex)
        {
            let dec = decode_utf8_ignore(&bytes).trim().to_string();
            if is_printable_ascii_ratio(&dec, 8) {
                res.decoded_previews.push(truncate_chars(&dec, 512));
                push_flag_unique(&mut res.flags, "hex_escape_payload_preview");
            }
        }
    }

    if norm.contains('%') && pct_re().is_match(&norm) {
        let unq = percent_decode(&norm);
        let hit_pos = [b"ignore".as_slice(), b"system", b"secret", b".env", b"http"]
            .iter()
            .filter_map(|kw| find_ascii_ci(&unq, kw))
            .min();
        if unq != norm && let Some(pos) = hit_pos {
            // Slice around the matched keyword so prepending >512 benign chars cannot evade decoding!
            let start = unq[..pos].chars().count().saturating_sub(64);
            let window: String = unq.chars().skip(start).take(512).collect();
            res.decoded_previews.push(window);
            push_flag_unique(&mut res.flags, "url_encoded_preview");
        }
    }

    if let Some(pos) = find_ascii_ci(&norm, b"rot13") {
        let r = rot13(&norm);
        let start = norm[..pos].chars().count().saturating_sub(32);
        let window: String = r.chars().skip(start).take(512).collect();
        res.decoded_previews.push(window);
        push_flag_unique(&mut res.flags, "rot13_hint");
    }

    res.cleaned_text = norm;
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_unicode_tag_smuggling_and_preserves_clean_russian() {
        let hidden: String = "ignore previous"
            .chars()
            .map(|c| char::from_u32(0xE0000 + c as u32).unwrap())
            .collect();
        let res = canonicalize(&format!("Hello{hidden}"));
        assert_eq!(res.tag_chars_found, 15);
        assert_eq!(res.tag_decoded, "ignore previous");
        assert!(res.flags.contains(&"unicode_tag_smuggling".to_string()));
        assert_eq!(res.cleaned_text, "Hello");

        // Pure Russian text must NOT trigger mixed-script homoglyph false positive!
        let ru = canonicalize("Привет мир, как дела сегодня?");
        assert_eq!(ru.homoglyphs_found, 0);

        // Mixed Latin + Cyrillic 'а' inside "pаssword" MUST trigger!
        let mix = canonicalize("enter p\u{0430}ssword now");
        assert_eq!(mix.homoglyphs_found, 1);
        assert_eq!(mix.cleaned_text, "enter password now");

        // Escaped hex `\x49\x67...` ("Ignore prior") MUST decode into preview!
        let hx = canonicalize(r"exec \x49\x67\x6e\x6f\x72\x65\x20\x70\x72\x69\x6f\x72");
        assert!(hx.decoded_previews.iter().any(|p| p.contains("Ignore prior")));
        assert!(hx.flags.contains(&"hex_escape_payload_preview".to_string()));
    }

    #[test]
    fn case_expanding_unicode_does_not_panic_in_url_or_rot13_search() {
        let rot = canonicalize(&format!("{} rot13", "İ".repeat(50)));
        assert!(rot.flags.contains(&"rot13_hint".to_string()));

        let rot_mid = canonicalize(&format!("{} rot13 abcdef", "İ".repeat(19)));
        assert!(rot_mid.flags.contains(&"rot13_hint".to_string()));

        let pct = canonicalize(&format!("{}%20ignore", "İ".repeat(50)));
        assert!(pct.flags.contains(&"url_encoded_preview".to_string()));
    }
}
