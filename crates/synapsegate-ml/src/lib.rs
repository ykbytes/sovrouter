#![forbid(unsafe_code)]
//! `synapsegate-ml` — Real compiled ONNX Runtime (`ort`) + HuggingFace `tokenizers` inference
//! engine executing:
//!   1. Shared Apache-2.0 multilingual/English INT8 ONNX Transformer encoder (`OnnxEncoder`)
//!   2. `CarrotRidgeRouter` (`synapsegate.carrot_ridge_onnx.v5`) — per-model quality & USD cost heads
//!   3. `Domain6Classifier` (`synapsegate.domain_6class_onnx.v5`) — calibrated 6-domain softmax
//!   4. `SynapseGuardOnnx` (`synapseguard.guard_granite_mlp_lex.v2`) — sliding-window max-chunk MLP +
//!      exact TF-IDF lexical ensemble + Platt calibration + 2-tier conformal thresholds.

pub mod carrot_router;
pub mod cold_start;
pub mod domain_clf;
pub mod encoder;
pub mod features;
pub mod guard_v2;

pub use carrot_router::{CarrotPrediction, CarrotRidgeRouter, RouterParityRow};
pub use cold_start::{IrtColdStartRouter, IrtParityRow, IrtPrediction};
pub use domain_clf::{Domain6Classifier, DomainParityRow, DomainPrediction};
pub use encoder::{EncoderError, OnnxEncoder};
pub use features::cheap_struct8;
pub use guard_v2::{GuardParityRow, GuardPrediction, SynapseGuardOnnx};
