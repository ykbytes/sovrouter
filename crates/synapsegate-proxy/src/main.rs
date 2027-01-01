#![forbid(unsafe_code)]

use synapsegate_ml::{
    CarrotRidgeRouter, Domain6Classifier, IrtColdStartRouter, SynapseGuardOnnx, OnnxEncoder,
};
use synapsegate_proxy::{AppState, MlBundle, ProxyConfig, serve};
use std::sync::Arc;

fn load_ml_from_env() -> Result<MlBundle, Box<dyn std::error::Error>> {
    let threads: usize = std::env::var("SYNAPSEGATE_ORT_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);

    let carrot_router = match std::env::var("SYNAPSEGATE_ROUTER_ARTIFACT") {
        Ok(p) if !p.trim().is_empty() => Some(Arc::new(CarrotRidgeRouter::load(&p)?)),
        _ => None,
    };
    let irt_router = match std::env::var("SYNAPSEGATE_IRT_ARTIFACT") {
        Ok(p) if !p.trim().is_empty() => Some(Arc::new(IrtColdStartRouter::load(&p)?)),
        _ => None,
    };
    let domain_clf = match std::env::var("SYNAPSEGATE_DOMAIN_ARTIFACT") {
        Ok(p) if !p.trim().is_empty() => Some(Arc::new(Domain6Classifier::load(&p)?)),
        _ => None,
    };
    let guard_v2 = match std::env::var("SYNAPSEGATE_GUARD_ARTIFACT") {
        Ok(p) if !p.trim().is_empty() => Some(Arc::new(SynapseGuardOnnx::load(&p)?)),
        _ => None,
    };

    let router_prefix = carrot_router
        .as_ref()
        .map(|r| r.encoder_prefix.clone())
        .unwrap_or_default();
    let router_max_len = carrot_router
        .as_ref()
        .map(|r| r.encoder_max_len)
        .unwrap_or(512);
    let guard_max_len = guard_v2.as_ref().map(|g| g.max_len).unwrap_or(512);

    let router_encoder = match (
        std::env::var("SYNAPSEGATE_ONNX_MODEL")
            .ok()
            .filter(|s| !s.trim().is_empty()),
        std::env::var("SYNAPSEGATE_TOKENIZER")
            .ok()
            .filter(|s| !s.trim().is_empty()),
    ) {
        (Some(m), Some(t)) => Some(Arc::new(OnnxEncoder::load(
            m,
            t,
            router_prefix,
            router_max_len,
            threads,
        )?)),
        _ => None,
    };

    let guard_encoder = match (
        std::env::var("SYNAPSEGATE_GUARD_ONNX_MODEL")
            .ok()
            .filter(|s| !s.trim().is_empty()),
        std::env::var("SYNAPSEGATE_GUARD_TOKENIZER")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                std::env::var("SYNAPSEGATE_TOKENIZER")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            }),
    ) {
        (Some(m), Some(t)) => Some(Arc::new(OnnxEncoder::load(m, t, "", guard_max_len, threads)?)),
        _ => None,
    };

    Ok(MlBundle {
        router_encoder,
        guard_encoder,
        carrot_router,
        irt_router,
        domain_clf,
        guard_v2,
    })
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt::init();
    let mut cfg = if let Ok(path) = std::env::var("SYNAPSEGATE_CONFIG")
        && !path.trim().is_empty()
    {
        let raw = std::fs::read_to_string(&path)?;
        let mut parsed = serde_json::from_str::<ProxyConfig>(&raw)?;
        parsed.config_path = Some(std::path::PathBuf::from(&path));
        parsed
    } else {
        ProxyConfig::default()
    };
    // Always apply environment overrides on top of file config (e.g., K8s Secret SYNAPSEGATE_ADMIN_TOKEN).
    cfg.apply_env_overrides();
    let ml = load_ml_from_env()?;
    let state = Arc::new(AppState::new(cfg, ml)?);
    serve(state).await
}
