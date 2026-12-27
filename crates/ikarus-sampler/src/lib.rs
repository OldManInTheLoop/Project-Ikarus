//! Ikarus: SAMPLER-001.
//!
//! This crate is the deterministic, request-scoped sampling core. It operates
//! on one logits row at a time and does not touch KV, decode kernels, HTTP,
//! tokenization or GPU state. The per-request RNG is derived from
//! `(seed, generated_index)`; there is no global RNG.
//!
//! The provisional quality chain is documented in `README.md`:
//! `penalties -> top_k -> top_p -> min_p -> temperature -> pick`.
//! Open board decisions (D1-D11) are intentionally not hidden in this crate.

mod error;
mod langfix;
mod params;
mod rng;
mod sampling;

pub use error::SamplingError;
pub use langfix::{LangfixTransform, class_bias};
pub use params::SamplingParams;
pub use rng::{Noise, SamplingRng};
pub use sampling::{
    LogitTransform, MAX_CANDIDATES, SampleOutput, candidate_limit, sample, sample_from_candidates,
};
