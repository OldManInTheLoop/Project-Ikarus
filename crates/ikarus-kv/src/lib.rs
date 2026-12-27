//! Ikarus Qwen4-35B KV state. The wire representation is independent of Rust padding.
#![deny(unsafe_code)]
mod codec;
pub use codec::*;

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Error {
    InvalidNumber,
    InvalidLayer,
    InvalidSelection,
    Budget,
    Stale,
    Position,
    Incomplete,
    Transfer,
}

// State and residency are independent, so one pool can serve multiple clients.
mod state;
pub use state::*;

// The transfer boundary accepts a CPU mirror or a device-specific slot store.
mod pool;
pub use pool::*;

// The only FFI boundary. All host state and packing remain safe Rust.
#[cfg(feature = "level-zero")]
#[allow(unsafe_code)]
pub mod level_zero;

pub mod snapshot;
