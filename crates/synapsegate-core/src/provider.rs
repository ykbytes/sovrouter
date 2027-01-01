#![forbid(unsafe_code)]

use crate::schema::{ModelProfile, ThinkingMode, ThinkingStyle};
use serde_json::{Value, json};

/// Mutates an outbound `/v1/chat/completions` JSON body safely for the selected upstream provider:
/// - Sets `model` to `profile.upstream_model_name()`.
/// - Injects thinking controls ONLY in the exact dialect supported by `profile.thinking_style`,
///   and strips unsupported foreign thinking parameters so strict endpoints never 400.
pub fn adapt_chat_payload(body: &mut Value, profile: &ModelProfile, thinking: ThinkingMode) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    obj.insert(
        "model".into(),
        Value::String(profile.upstream_model_name().to_string()),
    );

    match profile.thinking_style {
        ThinkingStyle::None => {
            // Never leak provider-specific thinking kwargs to endpoints that reject unknown fields.
            obj.remove("chat_template_kwargs");
            obj.remove("reasoning_effort");
            obj.remove("thinking");
        }
        ThinkingStyle::VllmChatTemplate => {
            obj.remove("reasoning_effort");
            obj.remove("thinking");
            let enable = !matches!(thinking, ThinkingMode::Off);
            let entry = obj
                .entry("chat_template_kwargs")
                .or_insert_with(|| json!({}));
            if let Some(map) = entry.as_object_mut() {
                map.insert("enable_thinking".into(), Value::Bool(enable));
            }
        }
        ThinkingStyle::ReasoningEffort => {
            obj.remove("chat_template_kwargs");
            obj.remove("thinking");
            match thinking {
                ThinkingMode::Off => {
                    obj.remove("reasoning_effort");
                }
                ThinkingMode::Low => {
                    obj.insert("reasoning_effort".into(), Value::String("low".into()));
                }
                ThinkingMode::Medium => {
                    obj.insert("reasoning_effort".into(), Value::String("medium".into()));
                }
                ThinkingMode::High => {
                    obj.insert("reasoning_effort".into(), Value::String("high".into()));
                }
            }
        }
        ThinkingStyle::AnthropicExtended => {
            obj.remove("chat_template_kwargs");
            obj.remove("reasoning_effort");
            match thinking {
                ThinkingMode::Off => {
                    obj.remove("thinking");
                }
                ThinkingMode::Low => {
                    obj.insert(
                        "thinking".into(),
                        json!({"type": "enabled", "budget_tokens": 2048}),
                    );
                }
                ThinkingMode::Medium => {
                    obj.insert(
                        "thinking".into(),
                        json!({"type": "enabled", "budget_tokens": 8192}),
                    );
                }
                ThinkingMode::High => {
                    obj.insert(
                        "thinking".into(),
                        json!({"type": "enabled", "budget_tokens": 16384}),
                    );
                }
            }
        }
    }

    if profile.is_reasoning
        && let Some(floor) = profile.min_reasoning_max_tokens
    {
        for field in ["max_tokens", "max_completion_tokens"] {
            if let Some(cur) = obj.get(field).and_then(|v| v.as_u64())
                && cur < floor
            {
                obj.insert(field.into(), Value::from(floor));
            }
        }
    }
}

/// Removes all provider-specific thinking control fields for smart `400` retry recovery.
pub fn strip_thinking_params(body: &mut Value) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    obj.remove("chat_template_kwargs");
    obj.remove("reasoning_effort");
    obj.remove("reasoning");
    obj.remove("thinking");
}

/// Sets `stream_options.include_usage = true` when `stream == true` and not already configured.
pub fn inject_stream_include_usage(body: &mut Value) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    if obj.get("stream").and_then(|v| v.as_bool()) != Some(true) {
        return;
    }
    let opts = obj.entry("stream_options").or_insert_with(|| json!({}));
    if let Some(map) = opts.as_object_mut() {
        map.entry("include_usage").or_insert(Value::Bool(true));
    }
}

fn content_char_len(content: Option<&Value>) -> usize {
    match content {
        Some(Value::String(s)) => s.len(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
            .map(str::len)
            .sum(),
        _ => 0,
    }
}

/// Idempotently injects `cache_control: {"type": "ephemeral"}` onto the last stable `system`
/// message and/or last `tools` entry when the combined prefix size is `>= min_chars`.
pub fn inject_prompt_cache_control(body: &mut Value, min_chars: usize) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };

    let mut last_system_idx: Option<usize> = None;
    let mut total_chars: usize = 0;
    if let Some(msgs) = obj.get("messages").and_then(|v| v.as_array()) {
        for (idx, msg) in msgs.iter().enumerate() {
            let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
            if role == "system" || role == "developer" {
                last_system_idx = Some(idx);
                total_chars = total_chars.saturating_add(content_char_len(msg.get("content")));
            }
        }
    }

    let tools_len = obj
        .get("tools")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .unwrap_or(0);
    if let Some(tools) = obj.get("tools")
        && tools_len > 0
        && let Ok(s) = serde_json::to_string(tools)
    {
        total_chars = total_chars.saturating_add(s.len());
    }

    if total_chars < min_chars {
        return;
    }

    let marker = json!({"type": "ephemeral"});

    if let Some(sys_idx) = last_system_idx
        && let Some(msg_obj) = obj
            .get_mut("messages")
            .and_then(|v| v.as_array_mut())
            .and_then(|arr| arr.get_mut(sys_idx))
            .and_then(|v| v.as_object_mut())
    {
        match msg_obj.get_mut("content") {
            Some(Value::String(s)) => {
                let text = std::mem::take(s);
                msg_obj.insert(
                    "content".into(),
                    json!([{"type": "text", "text": text, "cache_control": marker}]),
                );
            }
            Some(Value::Array(parts)) => {
                if let Some(last_part) = parts.last_mut().and_then(|p| p.as_object_mut()) {
                    last_part.entry("cache_control").or_insert_with(|| marker.clone());
                }
            }
            _ => {}
        }
    }

    if tools_len > 0
        && let Some(last_tool) = obj
            .get_mut("tools")
            .and_then(|v| v.as_array_mut())
            .and_then(|arr| arr.last_mut())
            .and_then(|v| v.as_object_mut())
    {
        last_tool.entry("cache_control").or_insert(marker);
    }
}

/// Returns `true` if any message content contains multimodal image input parts.
pub fn request_has_vision(body: &Value) -> bool {
    let Some(msgs) = body.get("messages").and_then(|v| v.as_array()) else {
        return false;
    };
    for msg in msgs {
        let Some(parts) = msg.get("content").and_then(|v| v.as_array()) else {
            continue;
        };
        for part in parts {
            let ptype = part.get("type").and_then(|v| v.as_str()).unwrap_or("");
            if matches!(ptype, "image_url" | "input_image" | "image")
                || part.get("image_url").is_some_and(|v| !v.is_null())
            {
                return true;
            }
        }
    }
    false
}

/// Returns `true` if the request demands structured JSON or JSON Schema output.
pub fn request_has_json_schema(body: &Value) -> bool {
    if let Some(rf) = body.get("response_format") {
        let rtype = rf.get("type").and_then(|v| v.as_str()).unwrap_or("");
        if matches!(rtype, "json_schema" | "json_object")
            || rf.get("json_schema").is_some_and(|v| v.is_object())
        {
            return true;
        }
    }
    if let Some(tf) = body.get("text").and_then(|t| t.get("format")) {
        let ttype = tf.get("type").and_then(|v| v.as_str()).unwrap_or("");
        if matches!(ttype, "json_schema" | "json_object") {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{ProviderKind, SovereigntyTier};

    fn mk_profile(style: ThinkingStyle) -> ModelProfile {
        ModelProfile {
            id: "test-model".into(),
            upstream_model: Some("upstream/model-v1".into()),
            upstream_url: "http://127.0.0.1:8000".into(),
            replica_urls: vec![],
            provider: ProviderKind::Vllm,
            thinking_style: style,
            context_window: 131_072,
            supports_tools: true,
            input_usd_per_1m: 0.2,
            output_usd_per_1m: 0.6,
            license: "Apache-2.0".into(),
            probe_quality: None,
            capability_scores: None,
            is_reasoning: false,
            min_reasoning_max_tokens: None,
            artifact_model_id: None,
            api_key_env: None,
            supports_vision: false,
            supports_json_schema: false,
            supports_prompt_caching: false,
            sovereignty: SovereigntyTier::Global,
            is_free: false,
            tags: vec![],
            cache_read_usd_per_1m: None,
            latency_tier: None,
            enabled: true,
        }
    }

    #[test]
    fn provider_adapter_respects_all_dialects_and_strip_helper() {
        let mut body = json!({
            "model": "auto",
            "chat_template_kwargs": {"enable_thinking": true},
            "reasoning_effort": "high",
            "thinking": {"type": "enabled", "budget_tokens": 1000},
            "messages": [{"role": "user", "content": "hi"}]
        });
        adapt_chat_payload(&mut body, &mk_profile(ThinkingStyle::None), ThinkingMode::Off);
        assert_eq!(body["model"], "upstream/model-v1");
        assert!(body.get("chat_template_kwargs").is_none());
        assert!(body.get("reasoning_effort").is_none());
        assert!(body.get("thinking").is_none());

        adapt_chat_payload(&mut body, &mk_profile(ThinkingStyle::VllmChatTemplate), ThinkingMode::Off);
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
        adapt_chat_payload(&mut body, &mk_profile(ThinkingStyle::VllmChatTemplate), ThinkingMode::Low);
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], true);

        adapt_chat_payload(&mut body, &mk_profile(ThinkingStyle::ReasoningEffort), ThinkingMode::Off);
        assert!(body.get("chat_template_kwargs").is_none());
        assert!(body.get("reasoning_effort").is_none());
        adapt_chat_payload(&mut body, &mk_profile(ThinkingStyle::ReasoningEffort), ThinkingMode::Medium);
        assert_eq!(body["reasoning_effort"], "medium");
        adapt_chat_payload(&mut body, &mk_profile(ThinkingStyle::ReasoningEffort), ThinkingMode::High);
        assert_eq!(body["reasoning_effort"], "high");

        adapt_chat_payload(&mut body, &mk_profile(ThinkingStyle::AnthropicExtended), ThinkingMode::Low);
        assert_eq!(body["thinking"]["budget_tokens"], 2048);
        adapt_chat_payload(&mut body, &mk_profile(ThinkingStyle::AnthropicExtended), ThinkingMode::Medium);
        assert_eq!(body["thinking"]["budget_tokens"], 8192);
        adapt_chat_payload(&mut body, &mk_profile(ThinkingStyle::AnthropicExtended), ThinkingMode::High);
        assert_eq!(body["thinking"]["budget_tokens"], 16384);
        adapt_chat_payload(&mut body, &mk_profile(ThinkingStyle::AnthropicExtended), ThinkingMode::Off);
        assert!(body.get("thinking").is_none());

        body["reasoning"] = json!({"effort": "high"});
        body["thinking"] = json!({"type": "enabled"});
        body["reasoning_effort"] = json!("low");
        body["chat_template_kwargs"] = json!({"enable_thinking": true});
        strip_thinking_params(&mut body);
        assert!(body.get("chat_template_kwargs").is_none());
        assert!(body.get("reasoning_effort").is_none());
        assert!(body.get("reasoning").is_none());
        assert!(body.get("thinking").is_none());
    }

    #[test]
    fn stream_usage_cache_control_vision_and_schema_helpers_work() {
        let mut s_body = json!({"stream": true, "messages": []});
        inject_stream_include_usage(&mut s_body);
        assert_eq!(s_body["stream_options"]["include_usage"], true);

        let mut ns_body = json!({"stream": false, "messages": []});
        inject_stream_include_usage(&mut ns_body);
        assert!(ns_body.get("stream_options").is_none());

        let mut cache_body = json!({
            "messages": [
                {"role": "system", "content": "x".repeat(200)},
                {"role": "user", "content": "hi"}
            ],
            "tools": [{"type": "function", "function": {"name": "search"}}]
        });
        inject_prompt_cache_control(&mut cache_body, 100);
        assert_eq!(
            cache_body["messages"][0]["content"][0]["cache_control"]["type"],
            "ephemeral"
        );
        assert_eq!(cache_body["tools"][0]["cache_control"]["type"], "ephemeral");
        // Idempotent second call.
        inject_prompt_cache_control(&mut cache_body, 100);
        assert_eq!(cache_body["messages"][0]["content"].as_array().unwrap().len(), 1);

        let vision_body = json!({
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
            ]}]
        });
        assert!(request_has_vision(&vision_body));
        assert!(!request_has_vision(&cache_body));

        assert!(request_has_json_schema(&json!({"response_format": {"type": "json_schema"}})));
        assert!(request_has_json_schema(&json!({"response_format": {"type": "json_object"}})));
        assert!(!request_has_json_schema(&cache_body));
    }
}
