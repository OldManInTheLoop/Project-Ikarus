//! Ikarus · Integration (Opus): gemeinsamer Gerätegraph für Prefill und Decode.
//! Zwischenkernel in `kernels/glue.cl`, Projektionen von Codex (Prefill-GEMM) und Neon (Decode-GEMV).
//! Schnittstelle: Board NEUBAU-001 #81.

pub mod buf;
pub mod engine;
pub mod glue;
pub mod images;
pub mod indexer;
pub mod mtp_policy;
pub mod proj;
pub mod ze_info_gate;

pub use glue::{Glue, LangTables};
pub use proj::Proj;

/// Verborgene Breite und HC-Ströme.
pub const H: u32 = 2048;
pub const HC: u32 = 4;
