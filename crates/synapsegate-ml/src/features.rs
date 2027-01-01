#![forbid(unsafe_code)]

/// 8 deterministic O(n) scalar features matching `training/synapsegate/train_v5_router_benchmark.py::cheap_struct8`
/// bit-for-bit (zero regex, zero broken non-ASCII => science_math heuristic).
pub fn cheap_struct8(text: &str, tok_count: usize) -> [f32; 8] {
    let n_chars = text.chars().count();
    let n_lines = text.bytes().filter(|&b| b == b'\n').count() + 1;
    let code_fence = if text.contains("```") { 1.0f32 } else { 0.0f32 };
    let json_brace = if text.contains('{') && text.contains('}') {
        1.0f32
    } else {
        0.0f32
    };
    let has_q = if text.contains('?') { 1.0f32 } else { 0.0f32 };
    let n_digits = text.chars().filter(|c| c.is_ascii_digit()).count();
    let bytes = text.as_bytes();
    let n_non_ascii = bytes.iter().filter(|&&b| b >= 0x80).count();
    let b_len = bytes.len().max(1);
    [
        (n_chars as f64).ln_1p() as f32,
        (tok_count as f64).ln_1p() as f32,
        (n_lines as f64).ln_1p() as f32,
        code_fence,
        json_brace,
        has_q,
        n_digits as f32 / n_chars.max(1) as f32,
        n_non_ascii as f32 / b_len as f32,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cheap_struct8_distinguishes_char_count_and_token_count() {
        let s8 = cheap_struct8("```rust\nfn main() {}\n```?", 7);
        assert!((s8[0] - (25f64).ln_1p() as f32).abs() < 1e-6);
        assert!((s8[1] - (7f64).ln_1p() as f32).abs() < 1e-6);
        assert_eq!(s8[3], 1.0); // code fence
        assert_eq!(s8[4], 1.0); // json brace
        assert_eq!(s8[5], 1.0); // question mark
    }
}
