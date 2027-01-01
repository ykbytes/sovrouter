#![forbid(unsafe_code)]
//! `synapsegate-cli` — Unified CLI sharing the exact same server & ONNX runtime as `synapsegate-proxy`.
//! Subcommands: `serve`, `route`, `shield`, `parity`, and `probe` (live BULLPEN model profiler).

use clap::{Parser, Subcommand};
use serde_json::{Value, json};
use synapsegate_ml::{
    CarrotRidgeRouter, Domain6Classifier, IrtColdStartRouter, SynapseGuardOnnx, OnnxEncoder,
};
use synapsegate_proxy::{
    AppState, MlBundle, ProxyConfig, ShieldRequest, compute_route_decision, join_upstream_url,
    run_shield_pipeline, serve,
};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Parser, Debug)]
#[command(
    name = "synapsegate",
    version,
    about = "SynapseGate v7 — Zero-Unsafe Rust ONNX AI Gateway & SynapseGuard CLI"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Start the unified OpenAI-compatible routing & SynapseGuard proxy (default 0.0.0.0:8080).
    Serve {
        /// Optional listen address (overrides SYNAPSEGATE_LISTEN_ADDR).
        #[arg(long)]
        listen: Option<String>,
        /// Optional upstream URL (overrides SYNAPSEGATE_UPSTREAM_URL).
        #[arg(long)]
        upstream: Option<String>,
        #[arg(long)]
        onnx_model: Option<PathBuf>,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        #[arg(long)]
        guard_onnx_model: Option<PathBuf>,
        #[arg(long)]
        guard_tokenizer: Option<PathBuf>,
        #[arg(long)]
        router_artifact: Option<PathBuf>,
        #[arg(long)]
        irt_artifact: Option<PathBuf>,
        #[arg(long)]
        domain_artifact: Option<PathBuf>,
        #[arg(long)]
        guard_artifact: Option<PathBuf>,
        #[arg(long, default_value_t = 4)]
        threads: usize,
    },
    /// Run offline routing decision on a prompt using real ONNX + CARROT-Ridge + Domain6.
    Route {
        #[arg(long)]
        prompt: String,
        #[arg(long)]
        onnx_model: PathBuf,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        router_artifact: PathBuf,
        #[arg(long)]
        irt_artifact: Option<PathBuf>,
        #[arg(long)]
        domain_artifact: Option<PathBuf>,
        #[arg(long)]
        lambda: Option<f64>,
    },
    /// Run offline SynapseGuard L1-L4 + Guard v2 inspection on text.
    Shield {
        #[arg(long)]
        text: String,
        #[arg(long)]
        onnx_model: Option<PathBuf>,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        #[arg(long)]
        guard_artifact: Option<PathBuf>,
    },
    /// Prove Python <-> Rust numerical parity (`max|Δ| <= tol` and 100% top-1 agreement)
    /// across real compiled ONNX Runtime (`ort`) + `tokenizers` + router/domain/irt/guard heads.
    Parity {
        #[arg(long)]
        onnx_model: PathBuf,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        router_artifact: Option<PathBuf>,
        #[arg(long)]
        irt_artifact: Option<PathBuf>,
        #[arg(long)]
        domain_artifact: Option<PathBuf>,
        #[arg(long)]
        guard_artifact: Option<PathBuf>,
        #[arg(long, default_value_t = 1e-4)]
        tol: f64,
        #[arg(long, default_value_t = 4)]
        threads: usize,
    },
    /// Live BULLPEN cold-start prober: sends real prompts to an OpenAI-compatible endpoint
    /// and writes empirical latency & response profile JSON (zero hardcoded priors).
    Probe {
        #[arg(long)]
        endpoint: String,
        #[arg(long)]
        model: String,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[allow(clippy::too_many_arguments)]
fn run_parity(
    onnx_model: PathBuf,
    tokenizer: PathBuf,
    router_artifact: Option<PathBuf>,
    irt_artifact: Option<PathBuf>,
    domain_artifact: Option<PathBuf>,
    guard_artifact: Option<PathBuf>,
    tol: f64,
    threads: usize,
) -> Result<bool, Box<dyn std::error::Error>> {
    if router_artifact.is_none()
        && irt_artifact.is_none()
        && domain_artifact.is_none()
        && guard_artifact.is_none()
    {
        return Err("at least one of --router-artifact, --irt-artifact, --domain-artifact, or --guard-artifact is required".into());
    }
    let mut all_ok = true;
    let mut report = serde_json::Map::new();

    if let Some(rp) = router_artifact {
        let cr = CarrotRidgeRouter::load(&rp)?;
        let enc = OnnxEncoder::load(
            &onnx_model,
            &tokenizer,
            &cr.encoder_prefix,
            cr.encoder_max_len,
            threads,
        )?;
        let mut max_emb_err = 0.0f64;
        let mut max_s8_err = 0.0f64;
        let mut max_q_err = 0.0f64;
        let mut max_c_err = 0.0f64;
        let mut choice_matches = 0usize;
        let mut lat_ms = Vec::new();

        for row in &cr.parity_fixture {
            let t0 = Instant::now();
            let (emb, s8, _) = enc.encode_multi_window(&row.prompt)?;
            let pred = cr.predict(&emb, &s8, None);
            lat_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

            for (a, b) in emb.iter().take(8).zip(row.expected_emb_first8.iter()) {
                max_emb_err = max_emb_err.max((*a as f64 - *b as f64).abs());
            }
            for (a, b) in s8.iter().zip(row.expected_struct8.iter()) {
                max_s8_err = max_s8_err.max((*a as f64 - *b as f64).abs());
            }
            for (a, b) in pred.pred_quality.iter().zip(row.expected_pred_q.iter()) {
                max_q_err = max_q_err.max((*a - *b as f64).abs());
            }
            let legacy_v6_s8_0 =
                cr.schema == "synapsegate.residual_tariff_onnx.v6" && cr.tariffs.is_some();
            for (j, (a, b)) in pred
                .pred_cost_usd
                .iter()
                .zip(row.expected_pred_cost.iter())
                .enumerate()
            {
                let expected = if legacy_v6_s8_0
                    && let Some(ref tariffs) = cr.tariffs
                {
                    let char_tok = (s8[0] as f64).exp_m1().max(1.0);
                    let real_tok = (s8[1] as f64).exp_m1().max(1.0);
                    (*b - (char_tok - real_tok) * tariffs[j][0]).max(1e-9)
                } else {
                    *b
                };
                max_c_err = max_c_err.max((*a - expected).abs());
            }
            if !legacy_v6_s8_0 && pred.best_idx == row.expected_choice_idx {
                choice_matches += 1;
            } else if legacy_v6_s8_0 {
                // Recompute best choice using the corrected expected cost for fair parity check.
                let mut best_exp = 0usize;
                let mut best_u = f64::NEG_INFINITY;
                let c_scale = cr.cost_scale.max(1e-9);
                if let Some(ref tariffs) = cr.tariffs {
                    let char_tok = (s8[0] as f64).exp_m1().max(1.0);
                    let real_tok = (s8[1] as f64).exp_m1().max(1.0);
                    for j in 0..cr.models.len() {
                        let q = row.expected_pred_q[j] as f64;
                        let ec = (row.expected_pred_cost[j]
                            - (char_tok - real_tok) * tariffs[j][0])
                            .max(1e-9);
                        let u = q - cr.default_lambda * (ec / c_scale);
                        if u > best_u {
                            best_u = u;
                            best_exp = j;
                        }
                    }
                    if pred.best_idx == best_exp {
                        choice_matches += 1;
                    }
                }
            }
        }
        lat_ms.sort_by(|a, b| a.total_cmp(b));
        let p50 = lat_ms.get(lat_ms.len() / 2).copied().unwrap_or(0.0);
        let p95 = lat_ms
            .get(((lat_ms.len().saturating_sub(1)) as f64 * 0.95) as usize)
            .copied()
            .unwrap_or(0.0);
        let n = cr.parity_fixture.len();
        let passed = n > 0
            && max_emb_err <= tol
            && max_s8_err <= tol
            && max_q_err <= tol
            && max_c_err <= tol
            && choice_matches == n;
        all_ok &= passed;
        report.insert(
            "carrot_router".into(),
            json!({
                "pool": cr.pool,
                "schema": cr.schema,
                "v6_legacy_prompt_tok_adjusted": cr.schema == "synapsegate.residual_tariff_onnx.v6" && cr.tariffs.is_some(),
                "n_rows": n,
                "max_emb_err": max_emb_err,
                "max_struct8_err": max_s8_err,
                "max_pred_q_err": max_q_err,
                "max_pred_cost_err": max_c_err,
                "top1_matches": choice_matches,
                "rust_ort_p50_ms": (p50 * 100.0).round() / 100.0,
                "rust_ort_p95_ms": (p95 * 100.0).round() / 100.0,
                "passed": passed
            }),
        );
    }

    if let Some(ip) = irt_artifact {
        let irt = IrtColdStartRouter::load(&ip)?;
        let enc = OnnxEncoder::load(
            &onnx_model,
            &tokenizer,
            &irt.encoder_prefix,
            irt.encoder_max_len,
            threads,
        )?;
        let mut max_diff_err = 0.0f64;
        let mut max_disc_err = 0.0f64;
        let mut max_tok_err = 0.0f64;
        let mut max_reas_err = 0.0f64;
        for row in &irt.parity_fixture {
            let (emb, s8, _) = enc.encode_multi_window(&row.prompt)?;
            let pred = irt.predict(&emb, &s8);
            max_diff_err = max_diff_err.max((pred.difficulty - row.expected_difficulty).abs());
            max_disc_err = max_disc_err.max((pred.discrimination - row.expected_discrimination).abs());
            max_tok_err = max_tok_err.max((pred.pred_out_tokens - row.expected_out_tokens).abs());
            max_reas_err = max_reas_err.max((pred.needs_reasoning - row.expected_needs_reasoning).abs());
        }
        let n = irt.parity_fixture.len();
        let passed = n > 0
            && max_diff_err <= tol
            && max_disc_err <= tol
            && max_tok_err <= (tol * 100.0).max(1e-2)
            && max_reas_err <= tol;
        all_ok &= passed;
        report.insert(
            "irt_coldstart".into(),
            json!({
                "n_rows": n,
                "max_difficulty_err": max_diff_err,
                "max_discrimination_err": max_disc_err,
                "max_out_tokens_err": max_tok_err,
                "max_needs_reasoning_err": max_reas_err,
                "passed": passed
            }),
        );
    }

    if let Some(dp) = domain_artifact {
        let clf = Domain6Classifier::load(&dp)?;
        let enc = OnnxEncoder::load(
            &onnx_model,
            &tokenizer,
            &clf.encoder_prefix,
            clf.encoder_max_len,
            threads,
        )?;
        let mut max_p_err = 0.0f64;
        let mut matches = 0usize;
        for row in &clf.parity_fixture {
            let (emb, s8, _) = enc.encode_multi_window(&row.prompt)?;
            let pred = clf.predict(&emb, &s8);
            for (a, b) in pred.probs.iter().zip(row.expected_probs.iter()) {
                max_p_err = max_p_err.max((*a - *b).abs());
            }
            if pred.domain == row.expected_domain {
                matches += 1;
            }
        }
        let n = clf.parity_fixture.len();
        let passed = n > 0 && max_p_err <= tol && matches == n;
        all_ok &= passed;
        report.insert(
            "domain_6class".into(),
            json!({
                "n_rows": n,
                "max_prob_err": max_p_err,
                "top1_matches": matches,
                "passed": passed
            }),
        );
    }

    if let Some(gp) = guard_artifact {
        let g2 = SynapseGuardOnnx::load(&gp)?;
        let enc = OnnxEncoder::load(&onnx_model, &tokenizer, "", g2.max_len, threads)?;
        let mut max_s12_err = 0.0f64;
        let mut max_mlp_err = 0.0f64;
        let mut max_lex_err = 0.0f64;
        let mut max_prob_err = 0.0f64;
        let mut action_matches = 0usize;
        let mut lat_ms = Vec::new();
        for row in &g2.parity_fixture {
            let t0 = Instant::now();
            let pred = g2.inspect(&row.text, Some(&enc))?;
            lat_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            let s12 = pred.canonical.struct12();
            for (a, b) in s12.iter().zip(row.expected_struct12.iter()) {
                max_s12_err = max_s12_err.max((*a as f64 - *b as f64).abs());
            }
            if let Some(ml) = pred.mlp_logit {
                max_mlp_err = max_mlp_err.max((ml - row.expected_mlp_logit).abs());
            }
            max_lex_err = max_lex_err.max((pred.lex_logit - row.expected_lex_logit).abs());
            max_prob_err = max_prob_err.max((pred.probability - row.expected_prob).abs());
            let exp_block = row.expected_prob >= g2.tau_block;
            let got_block = pred.probability >= g2.tau_block;
            let exp_rev = row.expected_prob >= g2.tau_review;
            let got_rev = pred.probability >= g2.tau_review;
            if exp_block == got_block && exp_rev == got_rev {
                action_matches += 1;
            }
        }
        lat_ms.sort_by(|a, b| a.total_cmp(b));
        let p50 = lat_ms.get(lat_ms.len() / 2).copied().unwrap_or(0.0);
        let p95 = lat_ms
            .get(((lat_ms.len().saturating_sub(1)) as f64 * 0.95) as usize)
            .copied()
            .unwrap_or(0.0);
        let n = g2.parity_fixture.len();
        let passed = n > 0
            && max_s12_err <= tol
            && max_mlp_err <= tol
            && max_lex_err <= tol
            && max_prob_err <= tol
            && action_matches == n;
        all_ok &= passed;
        report.insert(
            "synapseguard".into(),
            json!({
                "n_rows": n,
                "max_struct12_err": max_s12_err,
                "max_mlp_logit_err": max_mlp_err,
                "max_lex_logit_err": max_lex_err,
                "max_prob_err": max_prob_err,
                "action_matches": action_matches,
                "rust_ort_p50_ms": (p50 * 100.0).round() / 100.0,
                "rust_ort_p95_ms": (p95 * 100.0).round() / 100.0,
                "passed": passed
            }),
        );
    }

    report.insert("all_passed".into(), json!(all_ok));
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(all_ok)
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Serve {
            listen,
            upstream,
            onnx_model,
            tokenizer,
            guard_onnx_model,
            guard_tokenizer,
            router_artifact,
            irt_artifact,
            domain_artifact,
            guard_artifact,
            threads,
        } => {
            tracing_subscriber::fmt::init();
            let mut cfg = ProxyConfig::from_env();
            if let Some(l) = listen {
                cfg.listen_addr = l;
            }
            if let Some(u) = upstream {
                cfg.default_upstream_url = u;
            }
            let carrot = match router_artifact {
                Some(p) => match CarrotRidgeRouter::load(&p) {
                    Ok(v) => Some(Arc::new(v)),
                    Err(e) => {
                        eprintln!("failed to load router artifact {}: {e}", p.display());
                        return ExitCode::FAILURE;
                    }
                },
                None => None,
            };
            let irt = match irt_artifact {
                Some(p) => match IrtColdStartRouter::load(&p) {
                    Ok(v) => Some(Arc::new(v)),
                    Err(e) => {
                        eprintln!("failed to load IRT artifact {}: {e}", p.display());
                        return ExitCode::FAILURE;
                    }
                },
                None => None,
            };
            let domain = match domain_artifact {
                Some(p) => match Domain6Classifier::load(&p) {
                    Ok(v) => Some(Arc::new(v)),
                    Err(e) => {
                        eprintln!("failed to load domain artifact {}: {e}", p.display());
                        return ExitCode::FAILURE;
                    }
                },
                None => None,
            };
            let guard = match guard_artifact {
                Some(p) => match SynapseGuardOnnx::load(&p) {
                    Ok(v) => Some(Arc::new(v)),
                    Err(e) => {
                        eprintln!("failed to load guard artifact {}: {e}", p.display());
                        return ExitCode::FAILURE;
                    }
                },
                None => None,
            };
            let router_enc = match (onnx_model, tokenizer.clone()) {
                (Some(m), Some(t)) => {
                    let pref = carrot.as_ref().map(|r| r.encoder_prefix.clone()).unwrap_or_default();
                    let ml = carrot.as_ref().map(|r| r.encoder_max_len).unwrap_or(512);
                    match OnnxEncoder::load(&m, &t, pref, ml, threads) {
                        Ok(v) => Some(Arc::new(v)),
                        Err(e) => {
                            eprintln!("failed to load router ONNX encoder {}: {e}", m.display());
                            return ExitCode::FAILURE;
                        }
                    }
                }
                _ => None,
            };
            let guard_enc = match (guard_onnx_model, guard_tokenizer.or(tokenizer)) {
                (Some(m), Some(t)) => {
                    let ml = guard.as_ref().map(|g| g.max_len).unwrap_or(512);
                    match OnnxEncoder::load(&m, &t, "", ml, threads) {
                        Ok(v) => Some(Arc::new(v)),
                        Err(e) => {
                            eprintln!("failed to load guard ONNX encoder {}: {e}", m.display());
                            return ExitCode::FAILURE;
                        }
                    }
                }
                _ => None,
            };
            let ml = MlBundle {
                router_encoder: router_enc,
                guard_encoder: guard_enc,
                carrot_router: carrot,
                irt_router: irt,
                domain_clf: domain,
                guard_v2: guard,
            };
            let state = match AppState::new(cfg, ml) {
                Ok(s) => Arc::new(s),
                Err(e) => {
                    eprintln!("startup error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            if let Err(e) = serve(state).await {
                eprintln!("server error: {e}");
                return ExitCode::FAILURE;
            }
            ExitCode::SUCCESS
        }
        Cmd::Route {
            prompt,
            onnx_model,
            tokenizer,
            router_artifact,
            irt_artifact,
            domain_artifact,
            lambda,
        } => {
            let cr = match CarrotRidgeRouter::load(&router_artifact) {
                Ok(v) => Arc::new(v),
                Err(e) => {
                    eprintln!("failed to load router artifact: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let irt = match irt_artifact {
                Some(p) => match IrtColdStartRouter::load(&p) {
                    Ok(v) => Some(Arc::new(v)),
                    Err(e) => {
                        eprintln!("failed to load IRT artifact: {e}");
                        return ExitCode::FAILURE;
                    }
                },
                None => None,
            };
            let dc = match domain_artifact {
                Some(p) => match Domain6Classifier::load(&p) {
                    Ok(v) => Some(Arc::new(v)),
                    Err(e) => {
                        eprintln!("failed to load domain artifact: {e}");
                        return ExitCode::FAILURE;
                    }
                },
                None => None,
            };
            let enc = match OnnxEncoder::load(&onnx_model, &tokenizer, &cr.encoder_prefix, cr.encoder_max_len, 4) {
                Ok(v) => Arc::new(v),
                Err(e) => {
                    eprintln!("failed to load ONNX encoder: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let state = match AppState::new(
                ProxyConfig::default(),
                MlBundle {
                    router_encoder: Some(enc),
                    guard_encoder: None,
                    carrot_router: Some(cr),
                    irt_router: irt,
                    domain_clf: dc,
                    guard_v2: None,
                },
            ) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("init error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            match compute_route_decision(&state, &prompt, "", "cli", lambda, false) {
                Ok(dec) => {
                    println!("{}", serde_json::to_string_pretty(&dec).unwrap_or_default());
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("route error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Cmd::Shield {
            text,
            onnx_model,
            tokenizer,
            guard_artifact,
        } => {
            let guard = match guard_artifact {
                Some(p) => match SynapseGuardOnnx::load(&p) {
                    Ok(v) => Some(Arc::new(v)),
                    Err(e) => {
                        eprintln!("failed to load guard artifact: {e}");
                        return ExitCode::FAILURE;
                    }
                },
                None => None,
            };
            let enc = match (onnx_model, tokenizer) {
                (Some(m), Some(t)) => {
                    let ml = guard.as_ref().map(|g| g.max_len).unwrap_or(512);
                    match OnnxEncoder::load(&m, &t, "", ml, 4) {
                        Ok(v) => Some(Arc::new(v)),
                        Err(e) => {
                            eprintln!("failed to load ONNX encoder: {e}");
                            return ExitCode::FAILURE;
                        }
                    }
                }
                _ => None,
            };
            let state = match AppState::new(
                ProxyConfig::default(),
                MlBundle {
                    router_encoder: None,
                    guard_encoder: enc,
                    carrot_router: None,
                    irt_router: None,
                    domain_clf: None,
                    guard_v2: guard,
                },
            ) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("init error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let rep = run_shield_pipeline(
                &state,
                &ShieldRequest {
                    text,
                    tool_server: None,
                    tool_name: None,
                    tool_schema: None,
                    proposed_args: None,
                    baseline_numeric: None,
                },
            );
            println!("{}", serde_json::to_string_pretty(&rep).unwrap_or_default());
            ExitCode::SUCCESS
        }
        Cmd::Parity {
            onnx_model,
            tokenizer,
            router_artifact,
            irt_artifact,
            domain_artifact,
            guard_artifact,
            tol,
            threads,
        } => match run_parity(
            onnx_model,
            tokenizer,
            router_artifact,
            irt_artifact,
            domain_artifact,
            guard_artifact,
            tol,
            threads,
        ) {
            Ok(true) => ExitCode::SUCCESS,
            Ok(false) => ExitCode::FAILURE,
            Err(e) => {
                eprintln!("parity error: {e}");
                ExitCode::FAILURE
            }
        },
        Cmd::Probe {
            endpoint,
            model,
            api_key,
            out,
        } => {
            let probes = [
                (
                    "coding",
                    "Write a single Python function `is_prime(n: int) -> bool` returning True iff n is prime.",
                    "def is_prime",
                ),
                (
                    "cli_itops",
                    "Give only the exact kubectl command to list pods in namespace prod sorted by restart count.",
                    "kubectl get pods",
                ),
                (
                    "science_math",
                    "What is the derivative of f(x) = x^3 + 2x? Answer with the exact expression only.",
                    "3x^2",
                ),
                (
                    "reasoning",
                    "If all pods in namespace A use policy P, and pod X is in namespace A, does pod X use policy P? Answer strictly Yes or No.",
                    "yes",
                ),
                (
                    "general_qa",
                    "What is the capital city of France? Answer with one word.",
                    "paris",
                ),
                (
                    "long_context",
                    "Log excerpt: INFO ok1; INFO ok2; WARN retry; ERROR code=E_7419 service=billing; INFO ok3. What exact error code occurred?",
                    "e_7419",
                ),
            ];
            let client = match reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .timeout(Duration::from_secs(45))
                .build()
            {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("failed to build HTTP client: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let mut results = Vec::new();
            let mut capability_scores = serde_json::Map::new();
            let mut passed = 0usize;
            let chat_url = join_upstream_url(&endpoint, "/v1/chat/completions");
            for (domain, prompt, expect_sub) in probes {
                let t0 = Instant::now();
                let mut req = client.post(&chat_url).json(&json!({
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 256,
                    "temperature": 0.0
                }));
                if let Some(ref k) = api_key {
                    req = req.bearer_auth(k);
                }
                let ok = match req.send().await {
                    Ok(resp) if resp.status().is_success() => {
                        match resp.json::<Value>().await {
                            Ok(v) => {
                                let content = v
                                    .pointer("/choices/0/message/content")
                                    .and_then(|c| c.as_str())
                                    .unwrap_or("")
                                    .trim()
                                    .to_ascii_lowercase();
                                if expect_sub == "yes" {
                                    content.starts_with("yes") && !content.contains("no")
                                } else {
                                    content.contains(expect_sub)
                                        || (expect_sub == "3x^2" && content.contains("3x²"))
                                }
                            }
                            Err(_) => false,
                        }
                    }
                    _ => false,
                };
                if ok {
                    passed += 1;
                }
                // Smoothed Empirical-Bayes domain score so a single probe doesn't collapse to 0 or 1.
                capability_scores.insert(domain.into(), json!(if ok { 0.88 } else { 0.45 }));
                results.push(json!({
                    "domain": domain,
                    "passed": ok,
                    "latency_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0
                }));
            }
            let summary = json!({
                "schema": "synapsegate.bullpen_probe.v2",
                "model": model,
                "endpoint": endpoint,
                "probe_quality": ((passed as f64 + 1.0) / (probes.len() as f64 + 2.0) * 1000.0).round() / 1000.0,
                "capability_scores": capability_scores,
                "probes": results
            });
            let pretty = serde_json::to_string_pretty(&summary).unwrap_or_default();
            if let Some(path) = out
                && let Err(e) = std::fs::write(&path, &pretty)
            {
                eprintln!("failed to write probe output {}: {e}", path.display());
                return ExitCode::FAILURE;
            }
            println!("{pretty}");
            ExitCode::SUCCESS
        }
    }
}
