//! # ikarus-scheduler
//!
//! Eigenständiger CPU-Scheduler-Kern für den Ikarus (SCHEDULER-001).
//! Keine GPU-, HTTP-, Tokio-, Tokenizer- oder externen Crate-Abhängigkeiten.
//!
//! Der Kern besitzt die Zustandsmaschine je Request, die begrenzte Warteschlange,
//! Prefill-/Decode-Schrittplanung, KV-Reservierung vor jedem Schritt, Commit/Abort,
//! Abbruch und Backpressure. Rechnen, KV und Sampling werden über die Traits in
//! [`ports`] angebunden; [`fakes`] enthält deterministische CPU-Fakes.
//!
//! ## Vorläufige Entscheidungen
//!
//! Queue-Fairness (Priority + FIFO, Lookahead ohne Aging), Zeitlimits (keine im
//! Kern), Backpressure-Grenzen, Prefill-Anteil bei Decodes, Schrittdauer und die
//! Server-Grenze sind bewusst als sensible Defaults in [`SchedulerConfig`]
//! dokumentiert und noch keine Architektur-Entscheidung. Siehe `README.md` und
//! `STATE.md`.
//!
//! ## Minimaler Ablauf
//!
//! ```text
//! let mut sched = Scheduler::new(
//!     SchedulerConfig::default(),
//!     ModelLimits::default(),
//!     EngineCaps::default(),
//! ).unwrap();
//! let id = sched.submit(NewRequest::new(1, vec![1u32, 2, 3], 8), 10).unwrap();
//! let _ = id;
//! sched.admit_ready(kv, 11).unwrap();
//! while sched.has_pending_work() {
//!     if sched.run_step(kv, exec, sampler, 12).unwrap().is_none() {
//!         break;
//!     }
//! }
//! ```
#![forbid(unsafe_code)]

pub mod fakes;
pub mod ports;
pub mod scheduler;
pub mod types;

pub use fakes::{FakeExecutor, FakeKv, FakeSampler, SamplerBehavior, StepBehavior, VirtualClock};
pub use ports::{
    Clock, ItemOutcome, ItemResult, KvCapacity, KvError, KvEvent, KvLease, KvPort, KvReservation,
    KvState, KvView, LogitsHandle, PrefixMatch, SampleBatch, SampleItem, SampleOutcome,
    SampleResult, SampleResultEntry, SamplerPort, StepCompletion, StepExecutor, StepItem, StepKind,
    StepOutcome, StepPlan, StopReason, TokenDisposition, TokenHistoryView,
};
pub use scheduler::{Lane, Scheduler, Verified};
pub use types::*;
