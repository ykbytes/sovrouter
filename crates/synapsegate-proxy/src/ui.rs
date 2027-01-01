#![forbid(unsafe_code)]
//! Strict allowlist-based static UI file server for `ui/console/` and `ui/index.html`.
//! Blocks all path traversal, encoded separators, symlinks outside the UI root, and unknown files.

use axum::body::Body;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::json;
use std::path::{Path, PathBuf};

const ALLOWED_ASSETS: &[(&str, &str)] = &[
    ("index.html", "text/html; charset=utf-8"),
    ("styles.css", "text/css; charset=utf-8"),
    ("app.js", "application/javascript; charset=utf-8"),
];

pub fn resolve_ui_dir(configured: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = configured
        && p.is_dir()
    {
        return Some(p.to_path_buf());
    }
    let default = PathBuf::from("ui/console");
    if default.is_dir() {
        return Some(default);
    }
    None
}

fn serve_checked_file(root: &Path, filename: &str, content_type: &'static str) -> Response {
    let Ok(canon_root) = root.canonicalize() else {
        return (
            StatusCode::NOT_FOUND,
            axum::Json(json!({ "error": "ui directory not available" })),
        )
            .into_response();
    };
    let candidate = canon_root.join(filename);
    let Ok(canon_file) = candidate.canonicalize() else {
        return (
            StatusCode::NOT_FOUND,
            axum::Json(json!({ "error": "ui asset not found" })),
        )
            .into_response();
    };
    if !canon_file.starts_with(&canon_root) || !canon_file.is_file() {
        return (
            StatusCode::FORBIDDEN,
            axum::Json(json!({ "error": "forbidden ui path" })),
        )
            .into_response();
    }
    match std::fs::read(&canon_file) {
        Ok(bytes) => Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, content_type)
            .header(header::X_CONTENT_TYPE_OPTIONS, "nosniff")
            .header(header::CACHE_CONTROL, "no-cache")
            .body(Body::from(bytes))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response()),
        Err(_) => (
            StatusCode::NOT_FOUND,
            axum::Json(json!({ "error": "failed to read ui asset" })),
        )
            .into_response(),
    }
}

pub fn serve_console_asset(configured_ui_dir: Option<&Path>, raw_path: &str) -> Response {
    let Some(ui_dir) = resolve_ui_dir(configured_ui_dir) else {
        return (
            StatusCode::NOT_FOUND,
            axum::Json(json!({ "error": "control console UI not found (set SYNAPSEGATE_UI_DIR)" })),
        )
            .into_response();
    };
    let trimmed = raw_path.trim_start_matches('/');
    let rel = if trimmed.is_empty() {
        "index.html"
    } else {
        trimmed
    };
    // Reject any path traversal or nested segments outright.
    if rel.contains("..") || rel.contains('/') || rel.contains('\\') || rel.contains('\0') {
        return (
            StatusCode::NOT_FOUND,
            axum::Json(json!({ "error": "ui asset not found" })),
        )
            .into_response();
    }
    let Some(&(allowed_name, content_type)) =
        ALLOWED_ASSETS.iter().find(|(name, _)| *name == rel)
    else {
        return (
            StatusCode::NOT_FOUND,
            axum::Json(json!({ "error": "ui asset not found" })),
        )
            .into_response();
    };
    serve_checked_file(&ui_dir, allowed_name, content_type)
}

pub fn serve_benchmark_html(configured_ui_dir: Option<&Path>) -> Response {
    let candidates: Vec<PathBuf> = [
        configured_ui_dir.and_then(|d| d.parent().map(|p| p.to_path_buf())),
        Some(PathBuf::from("ui")),
    ]
    .into_iter()
    .flatten()
    .collect();
    for root in candidates {
        if root.join("index.html").is_file() {
            return serve_checked_file(&root, "index.html", "text/html; charset=utf-8");
        }
    }
    (
        StatusCode::NOT_FOUND,
        axum::Json(json!({ "error": "benchmark UI not found" })),
    )
        .into_response()
}
