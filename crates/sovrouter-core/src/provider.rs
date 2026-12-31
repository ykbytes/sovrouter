#![forbid(unsafe_code)]

use crate::schema::{ModelProfile, ThinkingMode, ThinkingStyle};
use serde_json::{Value, json};

/// Mutates an outbound `/v1/chat/completions` JSON body safely for the selected upstream provider:
/// - Sets `model` to `profile.upstream_model_name()`.
/// - Injects thinking controls ONLY in the exact dialect supported by `profile.thinking_style`,
///   and strips unsupported `chat_template_kwargs` so strict OpenAI/Mistral endpoints never 400.
pub fn adapt_chat_payload(body: &mut Value, profile: &ModelProfile, thinking: ThinkingMode) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    obj.insert("model".into(), Value::String(profile.upstream_model_name().to_string()));

    match profile.thinking_style {
        ThinkingStyle::None => {
            // Never leak vLLM-only kwargs to providers that reject unknown top-level fields.
            obj.remove("chat_template_kwargs");
        }
        ThinkingStyle::VllmChatTemplate => {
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
            let effort = match thinking {
                ThinkingMode::Off | ThinkingMode::Low => "low",
                ThinkingMode::Medium => "medium",
                ThinkingMode::High => "high",
            };
            obj.insert("reasoning_effort".into(), Value::String(effort.into()));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::ProviderKind;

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
            enabled: true,
        }
    }

    #[test]
    fn provider_adapter_respects_dialect_and_strips_unsupported_kwargs() {
        let mut body = json!({
            "model": "auto",
            "chat_template_kwargs": {"enable_thinking": true},
            "messages": [{"role": "user", "content": "hi"}]
        });
        adapt_chat_payload(&mut body, &mk_profile(ThinkingStyle::None), ThinkingMode::Off);
        assert_eq!(body["model"], "upstream/model-v1");
        assert!(body.get("chat_template_kwargs").is_none());

        adapt_chat_payload(&mut body, &mk_profile(ThinkingStyle::VllmChatTemplate), ThinkingMode::Off);
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);

        adapt_chat_payload(&mut body, &mk_profile(ThinkingStyle::ReasoningEffort), ThinkingMode::High);
        assert!(body.get("chat_template_kwargs").is_none());
        assert_eq!(body["reasoning_effort"], "high");
    }
}
