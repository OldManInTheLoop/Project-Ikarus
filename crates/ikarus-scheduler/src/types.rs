//! Öffentliche Datentypen des Scheduler-Kerns.
//!
//! Der Scheduler kennt keine GPU, kein HTTP, keinen Tokenizer und keine
//! Umgebungsvariablen. Alle Politikwerte kommen aus [`SchedulerConfig`] und
//! [`EngineCaps`]; sensible Defaults sind in diesem ersten Stand **vorläufig**
//! und werden in `README.md` / `STATE.md` als offene Architektur-Entscheidungen geführt.

use std::sync::Arc;

pub type RequestId = u64;
pub type ClientId = u64;
pub type TokenId = u32;
pub type StepId = u64;
pub type ItemId = u64;
/// Logische Nanosekunden aus einer injizierten [`crate::ports::Clock`].
pub type Timestamp = u64;

/// Version der Plan-/Ergebnisverträge zwischen Scheduler und Executor/Sampler.
pub const API_VERSION: u32 = 1;

/// Höhere Zahl = dringlicher. Der Wert wird nur vom späteren Server gesetzt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Priority(pub u8);

impl Priority {
    pub const LOW: Self = Self(0);
    pub const NORMAL: Self = Self(128);
    pub const HIGH: Self = Self(255);
}

impl Default for Priority {
    fn default() -> Self {
        Self::NORMAL
    }
}

/// Undurchsichtiger Zusatzschlüssel für Prefix-Wiederverwendung (z. B. Vision-Kontext).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CacheSalt(pub u64);

/// Die Sampling-Parameter kommen aus SAMPLER-001. Der Scheduler interpretiert
/// sie nicht, sondern reicht sie unverändert an den Sampler weiter. Der Seed
/// gehört zur Anfrage und nicht in die reine Parameterstruktur.
pub use ikarus_sampler::SamplingParams as SamplingSpec;

/// Stop-Information für den Sampler. Der Scheduler prüft sie nicht inhaltlich.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StopPolicy {
    pub eos_tokens: Vec<TokenId>,
    pub stop_sequences: Vec<Vec<TokenId>>,
}

/// Neue Anfrage, wie sie vom Server/Adapter tokenisiert übergeben wird.
#[derive(Clone, Debug)]
pub struct NewRequest {
    pub client: ClientId,
    /// Bereits tokenisierter Prompt, nicht leer.
    pub tokens: Arc<[TokenId]>,
    /// Mindestens 1; der Adapter klemmt sie vorher auf die Modellgrenze.
    pub max_new_tokens: usize,
    /// Request-Seed für den Sampler; kein globaler RNG-Zustand.
    pub seed: u64,
    pub sampling: SamplingSpec,
    pub stop: StopPolicy,
    pub cache_salt: Option<CacheSalt>,
    pub priority: Priority,
}

impl NewRequest {
    pub fn new(client: ClientId, tokens: impl Into<Arc<[TokenId]>>, max_new_tokens: usize) -> Self {
        Self {
            client,
            tokens: tokens.into(),
            max_new_tokens,
            seed: 1,
            sampling: SamplingSpec::default(),
            stop: StopPolicy::default(),
            cache_salt: None,
            priority: Priority::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelLimits {
    pub max_context_tokens: usize,
}

impl Default for ModelLimits {
    fn default() -> Self {
        Self {
            max_context_tokens: 262_144,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefillConstraints {
    /// Nicht-finale Chunks haben eine Tokenzahl, die ein Vielfaches davon ist.
    pub alignment: usize,
    /// Mindestgröße eines nicht-finalen Chunks.
    pub min_tokens: usize,
    /// Obergrenze eines einzelnen Chunks.
    pub max_tokens: usize,
}

impl Default for PrefillConstraints {
    fn default() -> Self {
        Self {
            alignment: 1,
            min_tokens: 1,
            max_tokens: 4096,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogitsKind {
    F32,
    F16,
    Opaque,
}

/// Fähigkeiten des Rechen-Backends. Der Scheduler plant nur, was hier erlaubt ist.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineCaps {
    pub api_version: u32,
    pub supports_mixed_batch: bool,
    pub max_items_per_step: usize,
    pub max_tokens_per_step: usize,
    pub max_prefill_tokens_per_step: usize,
    /// Rows of a pass in `Lane::Short`. Zero: every prompt takes `Lane::Long`.
    pub max_short_tokens: usize,
    pub max_decode_tokens_per_step: usize,
    pub prefill_constraints: PrefillConstraints,
    pub logits_kind: LogitsKind,
    /// Erweiterungspunkt; in dieser v1 noch nicht geplant.
    pub supports_speculative_decode: bool,
    /// Muss zwischen KV-Port und Executor übereinstimmen.
    pub kv_layout: u32,
}

impl Default for EngineCaps {
    fn default() -> Self {
        Self {
            api_version: API_VERSION,
            supports_mixed_batch: true,
            max_items_per_step: 8,
            max_tokens_per_step: 1024,
            max_prefill_tokens_per_step: 1024,
            max_short_tokens: 0,
            max_decode_tokens_per_step: 8,
            prefill_constraints: PrefillConstraints::default(),
            logits_kind: LogitsKind::F32,
            supports_speculative_decode: false,
            kv_layout: 1,
        }
    }
}

/// Vorläufige Politik bei einem asynchronen oder synchronen Restore-Fehler.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RestoreFailurePolicy {
    /// Default (noch vorläufig): Request sauber mit `KvRestoreFailed` beenden.
    #[default]
    FailRequest,
    /// Request bleibt in `WaitingKv { reason: Suspended }`; ein späterer
    /// `restore_waiting`-Aufruf kann es erneut versuchen.
    KeepSuspended,
}

/// Vorläufige Scheduler-Konfiguration. Alle Werte sind explizit und validiert;
/// es gibt keinen Zugriff auf `std::env`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchedulerConfig {
    pub max_active_requests: usize,
    pub max_queued_requests: usize,
    pub max_queued_prompt_tokens: usize,
    pub max_tokens_per_step: usize,
    pub max_decode_tokens_per_step: usize,
    pub max_prefill_tokens_per_step: usize,
    /// Prozent des Restbudgets nach Decode, die Prefill bei aktiven Decodes erhält.
    pub prefill_share_when_decoding: u8,
    pub max_pending_events_per_request: usize,
    pub per_client_max_active: usize,
    pub per_client_max_queued: usize,
    /// Vorläufig (Default: true): Reservation-`WouldBlock` bzw. KV-Druck im
    /// Admission suspendiert einen Request (`WaitingKv` + `KvPort::suspend`).
    /// Bei `false` bleibt das alte Verhalten (Item auslassen / Request queued).
    pub kv_preemption_enabled: bool,
    /// Vorläufig (Default: `FailRequest`): Verhalten bei `RestoreFailed`.
    pub kv_restore_failure_policy: RestoreFailurePolicy,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_active_requests: 8,
            max_queued_requests: 64,
            max_queued_prompt_tokens: 262_144,
            max_tokens_per_step: 1024,
            max_decode_tokens_per_step: 8,
            max_prefill_tokens_per_step: 1024,
            prefill_share_when_decoding: 25,
            max_pending_events_per_request: 8,
            per_client_max_active: 4,
            per_client_max_queued: 16,
            kv_preemption_enabled: true,
            kv_restore_failure_policy: RestoreFailurePolicy::FailRequest,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConfigError {
    ZeroField(&'static str),
    PrefillShareOutOfRange(u8),
    PendingEventsTooSmall(usize),
    ModelContextZero,
    ApiVersionMismatch { expected: u32, found: u32 },
    InvalidCaps(&'static str),
    PrefillConstraintsInvalid,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValidationError {
    EmptyPrompt,
    MaxNewTokensZero,
    ContextExceeded {
        prompt: usize,
        max_new: usize,
        context: usize,
    },
    InvalidSampling(&'static str),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubmitError {
    InvalidRequest(ValidationError),
    QueueFull,
    ClientQuotaExceeded,
    SchedulerShuttingDown,
    EngineFaulted,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SchedulerError {
    EngineFaulted,
    NoStepInFlight,
    StepInFlight,
    StepMismatch {
        expected: Option<StepId>,
        found: StepId,
    },
    ProtocolViolation(&'static str),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CancelReason {
    ClientDisconnect,
    ClientCancelled,
    ServerShutdown,
    Timeout,
    Preempted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitReason {
    OffloadInProgress,
    RestoreInProgress,
    KvCapacity,
    Suspended,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepItemKind {
    Prefill,
    Decode,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ItemError {
    InvalidShape,
    Compute(&'static str),
    Kv(&'static str),
    Other(&'static str),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SampleError {
    InvalidLogits,
    Backend(&'static str),
    Other(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecuteErrorKind {
    /// Nur die Requests dieses Schritts sind betroffen; die Engine bleibt nutzbar.
    Backend,
    /// Die Engine ist nicht mehr vertrauenswürdig; alle Requests werden beendet.
    Fatal,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecuteError {
    pub kind: ExecuteErrorKind,
    pub detail: &'static str,
}

impl ExecuteError {
    pub fn backend(detail: &'static str) -> Self {
        Self {
            kind: ExecuteErrorKind::Backend,
            detail,
        }
    }
    pub fn fatal(detail: &'static str) -> Self {
        Self {
            kind: ExecuteErrorKind::Fatal,
            detail,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RequestError {
    ContextExceeded,
    KvCapacity {
        retryable: bool,
    },
    KvCorrupted,
    KvRestoreFailed {
        error: crate::ports::KvError,
    },
    ComputeItem {
        kind: StepItemKind,
        detail: ItemError,
    },
    ComputeBatch {
        detail: &'static str,
    },
    SamplerItem {
        detail: SampleError,
    },
    SamplerBatch {
        detail: SampleError,
    },
    BackendFatal {
        detail: &'static str,
    },
    ProtocolViolation {
        detail: &'static str,
    },
    EngineFaulted,
    Internal {
        detail: &'static str,
    },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub generated_tokens: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TerminalState {
    Finished { reason: FinishReason },
    Cancelled { reason: CancelReason },
    Failed { error: RequestError, partial: Usage },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RequestPhase {
    Queued,
    Prefill { processed: usize },
    Decode { generated: usize },
    WaitingKv { reason: WaitReason },
    Cancelling,
    Terminal(TerminalState),
}

#[derive(Clone, Debug, PartialEq)]
pub enum RequestEvent {
    Queued {
        request_id: RequestId,
        queue_seq: u64,
        position_hint: usize,
        at: Timestamp,
    },
    Admitted {
        request_id: RequestId,
        cached_prefix_tokens: usize,
        at: Timestamp,
    },
    Token {
        request_id: RequestId,
        token: TokenId,
        logprob: Option<f32>,
        generated_index: u32,
        at: Timestamp,
    },
    Finished {
        request_id: RequestId,
        reason: FinishReason,
        usage: Usage,
        at: Timestamp,
    },
    Cancelled {
        request_id: RequestId,
        reason: CancelReason,
        partial: Usage,
        at: Timestamp,
    },
    Failed {
        request_id: RequestId,
        error: RequestError,
        partial: Usage,
        at: Timestamp,
    },
}

impl RequestEvent {
    pub fn request_id(&self) -> RequestId {
        match self {
            Self::Queued { request_id, .. }
            | Self::Admitted { request_id, .. }
            | Self::Token { request_id, .. }
            | Self::Finished { request_id, .. }
            | Self::Cancelled { request_id, .. }
            | Self::Failed { request_id, .. } => *request_id,
        }
    }

    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            Self::Finished { .. } | Self::Cancelled { .. } | Self::Failed { .. }
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CancelAck {
    NotKnown,
    AlreadyTerminal,
    QueuedRemoved,
    CancelledNow,
    DeferredInStep,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestSnapshot {
    pub request_id: RequestId,
    pub client: ClientId,
    pub priority: Priority,
    pub phase: RequestPhase,
    pub prompt_tokens: usize,
    pub max_new_tokens: usize,
    pub generated_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub pending_events: usize,
    pub submitted_at: Timestamp,
    pub admitted_at: Option<Timestamp>,
    pub first_token_at: Option<Timestamp>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchedulerSnapshot {
    pub queued_requests: usize,
    pub queued_prompt_tokens: usize,
    pub active_requests: usize,
    pub active_prefill: usize,
    pub active_decode: usize,
    pub waiting_kv: usize,
    pub in_flight_step: Option<StepId>,
    pub engine_faulted: bool,
    pub shutting_down: bool,
    pub next_request_id: RequestId,
    pub next_step_id: StepId,
    pub steps_planned: u64,
    pub steps_committed: u64,
    pub cancellations: u64,
    pub errors: u64,
    pub requests: Vec<RequestSnapshot>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepObservation {
    /// Target rows checked, including rejected drafts. Zero for ordinary steps.
    pub verify_rows: usize,
    /// Requests in plan order, including prefills in mixed steps.
    pub request_ids: Vec<RequestId>,
    /// Subset of prefill_tokens belonging to requests admitted with a cache hit.
    /// Later chunks of an uncached prompt remain cold. A hit does not imply tool use.
    pub resumed_prefill_tokens: usize,
    pub step_id: StepId,
    pub item_count: usize,
    pub prefill_tokens: usize,
    pub decode_tokens: usize,
    pub compute_ns: u64,
    pub sample_ns: u64,
    pub at: Timestamp,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestObservation {
    pub request_id: RequestId,
    pub client: ClientId,
    pub priority: Priority,
    pub submitted_at: Timestamp,
    pub admitted_at: Option<Timestamp>,
    pub first_token_at: Option<Timestamp>,
    pub terminal_at: Timestamp,
    pub usage: Usage,
    pub terminal: TerminalState,
    pub prefill_chunks: u64,
    pub decode_steps: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Observation {
    Step(StepObservation),
    Request(RequestObservation),
}
