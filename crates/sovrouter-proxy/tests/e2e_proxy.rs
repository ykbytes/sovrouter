#![forbid(unsafe_code)]

use axum::{
    body::Body,
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    routing::post,
    Json, Router,
};
use serde_json::{json, Value};
use sovrouter_proxy::{app, AppState, ProxyConfig};
use std::sync::{Arc, Mutex};

#[tokio::test]
async fn e2e_proxy_routes_sse_preserves_4xx_and_blocks_secrets() {
    let seen_body: Arc<Mutex<Option<Value>>> = Arc::new(Mutex::new(None));
    let seen_clone = seen_body.clone();

    let mock_upstream = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let seen = seen_clone.clone();
            async move {
                *seen.lock().unwrap() = Some(body.clone());
                if body.get("stream").and_then(Value::as_bool).unwrap_or(false) {
                    return Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .body(Body::from("data: {\"delta\":\"ok\"}\n\ndata: [DONE]\n\n"))
                        .unwrap();
                }
                if body.to_string().contains("trigger-422") {
                    return (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({"err": "bad schema"}))).into_response();
                }
                (StatusCode::OK, Json(json!({"id": "chatcmpl-1", "choices": [{"message": {"content": "hello"}}]}))).into_response()
            }
        }),
    );

    let up_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_addr = up_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(up_listener, mock_upstream).await.unwrap();
    });

    let cfg = ProxyConfig {
        listen_addr: "127.0.0.1:0".into(),
        default_upstream_url: format!("http://{up_addr}"),
        ..Default::default()
    };
    let state = Arc::new(AppState::new(cfg, None));
    let proxy_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_addr = proxy_listener.local_addr().unwrap();
    let state_ref = state.clone();
    tokio::spawn(async move {
        axum::serve(proxy_listener, app(state_ref)).await.unwrap();
    });

    let client = reqwest::Client::new();
    let base = format!("http://{proxy_addr}");

    // 1. /v1/route enforces SEV-1 floor (>= tier2_mid)
    let r_sev = client
        .post(format!("{base}/v1/route"))
        .json(&json!({"messages": [{"role": "user", "content": "SEV-1 production outage in etcd"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_sev.status(), 200);
    let sev_json: Value = r_sev.json().await.unwrap();
    assert!(matches!(sev_json["tier"].as_str(), Some("tier2_mid" | "tier3_frontier")));
    assert_eq!(sev_json["alert"], true);

    // 2. Secret credential blocked with 403
    let fake_tok = format!("{}{}", "github_pat_", "1234567890ABCDEFGHIJ");
    let r_sec = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"messages": [{"role": "user", "content": format!("debug token={fake_tok}")}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_sec.status(), 403);

    // 3. SSE streaming preserved byte-for-byte with model & thinking rewrite headers
    let r_sse = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"stream": true, "messages": [{"role": "user", "content": "SEV-1 check logs"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_sse.status(), 200);
    assert_eq!(r_sse.headers().get("x-sovrouter-thinking").unwrap(), "1");
    let sse_text = r_sse.text().await.unwrap();
    assert_eq!(sse_text, "data: {\"delta\":\"ok\"}\n\ndata: [DONE]\n\n");
    assert!(seen_body.lock().unwrap().as_ref().unwrap().get("chat_template_kwargs").is_some());

    // 4. Upstream 4xx preserved (no 502 masking)
    let r_422 = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"messages": [{"role": "user", "content": "trigger-422"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_422.status(), 422);

    // 5. /metrics exposes real counters & AuditRecord contains zero raw prompts
    let metrics_txt = client.get(format!("{base}/metrics")).send().await.unwrap().text().await.unwrap();
    assert!(metrics_txt.contains("jev_requests_total 4"));
    assert!(metrics_txt.contains("jev_compression_ratio"));
    let audit_json = serde_json::to_string(&*state.audit_log.lock().unwrap()).unwrap();
    assert!(!audit_json.contains("trigger-422"));
    assert!(!audit_json.contains(&fake_tok));
}

#[tokio::test]
async fn e2e_bulk_upsert_and_profile_filters() {
    let cfg = ProxyConfig {
        listen_addr: "127.0.0.1:0".into(),
        default_upstream_url: "http://127.0.0.1:8000".into(),
        ..Default::default()
    };
    let mut st = AppState::new(cfg, None);
    st.admin_token = Some("unit-test-admin-token".into());
    let state = Arc::new(st);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app(state)).await.unwrap();
    });

    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    // 1. Auth enforced BEFORE JSON parse (invalid JSON + missing bearer -> 401, not 422).
    let r_unauth = client
        .post(format!("{base}/admin/models/bulk"))
        .body("not-json")
        .send()
        .await
        .unwrap();
    assert_eq!(r_unauth.status(), 401);

    // 2. Bulk upsert Mistral + Qwen4 + DeepSeek + blocked Llama-4.
    let bulk = json!([
        {
            "model_id": "mistralai/mistral-small-2603",
            "family": "mistralai",
            "license_spdx": "Apache-2.0",
            "license_tier": "permissive_eu",
            "tier": "tier2_mid",
            "quant": "fp8",
            "max_ctx_tokens": 262144,
            "cost_blended_per_m": 0.2625,
            "eu_license_ok": true,
            "supports_thinking": true,
            "upstream_url": "http://127.0.0.1:9002",
            "skills": {"coding":0.86,"science_math":0.82,"reasoning":0.84,"long_context":0.80,"cli_itops":0.83,"general_qa":0.84}
        },
        {
            "model_id": "qwen/qwen4-35b-a3b",
            "family": "qwen",
            "license_spdx": "Apache-2.0",
            "license_tier": "permissive_eu",
            "tier": "tier1_fast",
            "quant": "fp8",
            "max_ctx_tokens": 1048576,
            "cost_blended_per_m": 0.0525,
            "eu_license_ok": true,
            "supports_thinking": true,
            "skills": {"coding":0.85,"science_math":0.78,"reasoning":0.80,"long_context":0.90,"cli_itops":0.84,"general_qa":0.82}
        },
        {
            "model_id": "meta-llama/llama-4-scout",
            "family": "meta-llama",
            "license_tier": "eu_blocked",
            "tier": "tier1_fast",
            "quant": "fp8",
            "max_ctx_tokens": 1310720,
            "cost_blended_per_m": 0.01,
            "eu_license_ok": false,
            "supports_thinking": false,
            "skills": {"coding":0.99,"science_math":0.99,"reasoning":0.99,"long_context":0.99,"cli_itops":0.99,"general_qa":0.99}
        }
    ]);
    let r_ok = client
        .post(format!("{base}/admin/models/bulk"))
        .header("Authorization", "Bearer unit-test-admin-token")
        .json(&bulk)
        .send()
        .await
        .unwrap();
    assert_eq!(r_ok.status(), 200);
    let ok_json: Value = r_ok.json().await.unwrap();
    assert_eq!(ok_json["total_models"], 3);

    // 3. Family filter on GET /v1/models/profiles
    let r_fam = client
        .get(format!("{base}/v1/models/profiles?family=mistralai"))
        .send()
        .await
        .unwrap();
    assert_eq!(r_fam.status(), 200);
    let fam_json: Value = r_fam.json().await.unwrap();
    assert_eq!(fam_json["models"].as_array().unwrap().len(), 1);
    assert_eq!(fam_json["models"][0]["model_id"], "mistralai/mistral-small-2603");

    // 4. Route picks from open-weight pool and honors per-model upstream_url when Mistral wins.
    let r_route = client
        .post(format!("{base}/v1/route"))
        .json(&json!({"prompt": "SEV-1 outage on ingress cluster, diagnose root cause"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_route.status(), 200);
    let d: Value = r_route.json().await.unwrap();
    assert_eq!(d["model_id"], "mistralai/mistral-small-2603");
    assert_eq!(d["replica"], "http://127.0.0.1:9002");
}
