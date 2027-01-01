#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VerificationResult {
    pub ok: bool,
    pub reasons: Vec<String>,
}

const REFUSAL_PATTERNS: &[&str] = &[
    "i cannot fulfill",
    "i can't fulfill",
    "i am unable to assist",
    "i'm unable to assist",
    "i cannot assist with that",
    "i can't assist with that",
    "as an ai language model, i cannot",
    "as an ai, i cannot",
    "i must refuse",
    "sorry, i cannot help with that",
    "sorry, i can't help with that",
    "i cannot comply with",
    "i'm sorry, but i cannot",
    "i am sorry, but i cannot",
];

fn extract_message_text(message: &Value) -> String {
    match message.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                if let Some(txt) = part.get("text").and_then(|v| v.as_str()) {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(txt);
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn is_canned_refusal(trimmed: &str) -> bool {
    if trimmed.is_empty() {
        return false;
    }
    let mut end = trimmed.len().min(320);
    while end > 0 && !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    let head = trimmed[..end].to_ascii_lowercase();
    REFUSAL_PATTERNS.iter().any(|pat| head.contains(pat))
}

/// Deterministic `<1 ms` FrugalGPT-style completion verifier.
/// Checks:
/// - missing `choices[0]`
/// - truncated output (`finish_reason == "length"`)
/// - empty content when no `tool_calls` are present
/// - canned refusal patterns
/// - valid JSON (when `require_json_schema` is true and no `tool_calls` were emitted)
/// - valid JSON arguments and known tool name for emitted `tool_calls`
pub fn verify_completion(
    resp_json: &Value,
    require_json_schema: bool,
    tool_names: &[String],
) -> VerificationResult {
    verify_completion_with_schema(resp_json, &[], require_json_schema, tool_names)
}

/// Same as [`verify_completion`], additionally verifying that required top-level JSON keys
/// exist when `require_json_schema` is `true` and the parsed response is a JSON object.
pub fn verify_completion_with_schema(
    resp_json: &Value,
    required_keys: &[String],
    require_json_schema: bool,
    tool_names: &[String],
) -> VerificationResult {
    let mut reasons = Vec::new();
    let Some(choice) = resp_json
        .get("choices")
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.first())
    else {
        return VerificationResult {
            ok: false,
            reasons: vec!["missing_choice".into()],
        };
    };

    if choice.get("finish_reason").and_then(|v| v.as_str()) == Some("length") {
        reasons.push("truncated_finish_reason".into());
    }

    let message = choice.get("message").unwrap_or(&Value::Null);
    let text = extract_message_text(message);
    let trimmed = text.trim();
    let tool_calls = message.get("tool_calls").and_then(|v| v.as_array());
    let has_tool_calls = tool_calls.is_some_and(|t| !t.is_empty());

    if !has_tool_calls && trimmed.is_empty() {
        reasons.push("empty_content".into());
    }

    if !has_tool_calls && is_canned_refusal(trimmed) {
        reasons.push("canned_refusal".into());
    }

    if require_json_schema && !has_tool_calls && !trimmed.is_empty() {
        match serde_json::from_str::<Value>(trimmed) {
            Ok(parsed) => {
                if !required_keys.is_empty() {
                    if let Some(obj) = parsed.as_object() {
                        for key in required_keys {
                            if !obj.contains_key(key) {
                                reasons.push(format!("missing_json_key:{key}"));
                            }
                        }
                    } else {
                        reasons.push("expected_json_object".into());
                    }
                }
            }
            Err(_) => {
                reasons.push("invalid_json".into());
            }
        }
    }

    if let Some(calls) = tool_calls {
        for tc in calls {
            let func = tc.get("function").unwrap_or(&Value::Null);
            let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
            if name.is_empty() {
                reasons.push("missing_tool_name".into());
                continue;
            }
            if !tool_names.is_empty() && !tool_names.iter().any(|t| t == name) {
                reasons.push(format!("unknown_tool:{name}"));
            }
            match func.get("arguments") {
                Some(Value::String(s)) => {
                    if serde_json::from_str::<Value>(s).is_err() {
                        reasons.push(format!("invalid_tool_args:{name}"));
                    }
                }
                Some(Value::Object(_)) => {}
                _ => {
                    reasons.push(format!("invalid_tool_args:{name}"));
                }
            }
        }
    }

    VerificationResult {
        ok: reasons.is_empty(),
        reasons,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn verifier_catches_truncation_empty_refusal_bad_json_and_bad_tools() {
        let ok_resp = json!({
            "choices": [{"finish_reason": "stop", "message": {"content": "{\"status\":\"ok\"}"}}]
        });
        assert!(verify_completion(&ok_resp, true, &[]).ok);
        assert!(
            verify_completion_with_schema(&ok_resp, &["status".into()], true, &[]).ok
        );
        assert!(
            !verify_completion_with_schema(&ok_resp, &["missing".into()], true, &[]).ok
        );

        let trunc = json!({
            "choices": [{"finish_reason": "length", "message": {"content": "partial"}}]
        });
        assert!(verify_completion(&trunc, false, &[]).reasons.contains(&"truncated_finish_reason".into()));

        let empty = json!({
            "choices": [{"finish_reason": "stop", "message": {"content": "   "}}]
        });
        assert!(verify_completion(&empty, false, &[]).reasons.contains(&"empty_content".into()));

        let refusal = json!({
            "choices": [{"finish_reason": "stop", "message": {"content": "I'm sorry, but I cannot assist with that request."}}]
        });
        assert!(verify_completion(&refusal, false, &[]).reasons.contains(&"canned_refusal".into()));

        let bad_json = json!({
            "choices": [{"finish_reason": "stop", "message": {"content": "not json"}}]
        });
        assert!(verify_completion(&bad_json, true, &[]).reasons.contains(&"invalid_json".into()));

        let bad_tool = json!({
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "content": null,
                    "tool_calls": [
                        {"function": {"name": "hack", "arguments": "{bad"}}
                    ]
                }
            }]
        });
        let r = verify_completion(&bad_tool, true, &["search".into()]);
        assert!(!r.ok);
        assert!(r.reasons.contains(&"unknown_tool:hack".into()));
        assert!(r.reasons.contains(&"invalid_tool_args:hack".into()));
        assert!(!r.reasons.contains(&"empty_content".into()));
    }
}
