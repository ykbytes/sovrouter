#![forbid(unsafe_code)]

use sovrouter_proxy::{app, AppState, ProxyConfig};
use sovrouter_stage0::TfidfLogregArtifact;
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt::init();
    let cfg = if let Ok(p) = std::env::var("SOVROUTER_CONFIG") {
        let raw = std::fs::read_to_string(&p)?;
        serde_json::from_str::<ProxyConfig>(&raw)?
    } else {
        ProxyConfig {
            listen_addr: std::env::var("SOVROUTER_LISTEN_ADDR").unwrap_or_else(|_| "0.0.0.0:8088".into()),
            default_upstream_url: std::env::var("SOVROUTER_UPSTREAM_URL").unwrap_or_else(|_| "http://127.0.0.1:8000".into()),
            ..Default::default()
        }
    };
    let b2 = if let Ok(b2_path) = std::env::var("SOVROUTER_B2_PATH") {
        Some(Arc::new(TfidfLogregArtifact::load_verified(&b2_path)?))
    } else {
        None
    };
    let listen = cfg.listen_addr.clone();
    let state = Arc::new(AppState::new(cfg, b2));
    tracing::info!(addr = %listen, b2_loaded = state.b2_model.is_some(), "sovrouter-proxy listening");
    let listener = tokio::net::TcpListener::bind(&listen).await?;
    axum::serve(listener, app(state)).await?;
    Ok(())
}
