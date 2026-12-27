//! Ports (Erweiterungspunkte) zwischen Scheduler-Kern und Außenwelt.
//!
//! Alle Ports sind synchron. Der Kern startet keine Threads, keine Futures und
//! keine Timer. Der spätere Server/Adapter besitzt Tasks/Threads und ruft den
//! Kern an Schrittgrenzen.

use std::ops::Range;
use std::sync::Arc;

use crate::types::{
    API_VERSION, CacheSalt, EngineCaps, ExecuteError, ItemError, ItemId, RequestId, SampleError,
    SamplingSpec, StepId, StopPolicy, TokenId,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvCapacity {
    pub total_tokens: usize,
    pub free_tokens: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixMatch {
    pub cached_tokens: usize,
}

/// Undurchsichtiger KV-Lease. Wird vom KV-Port erzeugt und genau einmal freigegeben.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct KvLease {
    pub token: u64,
    pub request: RequestId,
}

/// Undurchsichtige KV-Reservierung für einen geplanten Schritt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvReservation {
    pub token: u64,
    pub lease: KvLease,
    pub start: usize,
    pub len: usize,
}

/// Öffentliche Sicht des Schedulers auf den für ein Item reservierten KV-Bereich.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvView {
    pub lease: KvLease,
    pub start: usize,
    pub len: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvError {
    /// Normaler Kapazitätszustand: aktuell nicht genug Platz. Kein Fehler des Requests.
    WouldBlock,
    Invalid,
    Corrupt,
    Backend,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvEvent {
    RestoreReady { request: RequestId, lease: KvLease },
    RestoreFailed { request: RequestId, error: KvError },
    Offloaded { request: RequestId },
    OffloadFailed { request: RequestId, error: KvError },
}

/// KV-Vertrag. Der Scheduler kennt keine Seiten, kein 4-Bit-Layout und keine Adressen.
pub trait KvPort {
    /// A pressure snapshot retains its lease but must not enter a device plan.
    fn deferred(&self, _lease: KvLease) -> bool { false }
    /// Tatsächliche Kapazität, keine zweite Scheduler-Konstante.
    fn capacity(&self) -> KvCapacity;

    /// The next position after `start` where a prefill pass has to end because the state there will be kept.
    fn cut(&mut self, _lease: &KvLease, _prompt: &[TokenId], _start: usize) -> Option<usize> {
        None
    }

    /// A running request is about to compute a long part that this prompt begins with. The prompt stays queued until
    /// the state there is kept, or the other request ends.
    fn waits(&mut self, _prompt: &[TokenId], _salt: Option<CacheSalt>) -> bool {
        false
    }

    fn lookup_prefix(
        &mut self,
        tokens: &[TokenId],
        salt: Option<CacheSalt>,
    ) -> Result<PrefixMatch, KvError>;

    fn admit(
        &mut self,
        request: RequestId,
        prompt_len: usize,
        prefix: &PrefixMatch,
    ) -> Result<KvLease, KvError>;

    /// Reserviert die Positionen für ein geplantes Item. `WouldBlock` ist ein
    /// normaler Zustand; der Scheduler plant das Item dann nicht.
    fn reserve(
        &mut self,
        lease: &KvLease,
        positions: Range<usize>,
    ) -> Result<KvReservation, KvError>;

    /// Macht die Reservierung nach erfolgreichem Rechnen dauerhaft.
    fn commit(&mut self, reservation: KvReservation) -> Result<(), KvError>;
    /// Only fixed resident slots may extend an exclusive anchor reservation.
    fn commit_verified(&mut self, _r: KvReservation, _kept: usize) -> Result<(), KvError> {
        Err(KvError::Invalid)
    }

    /// Gibt eine nicht verbrauchte Reservierung frei (Fehler/Abbruch).
    fn abort(&mut self, reservation: KvReservation) -> Result<(), KvError>;

    /// Gibt den Lease und allen dazugehörigen KV-Zustand des Requests frei.
    fn release(&mut self, lease: KvLease);

    /// Initiiert die Auslagerung des Lease-Zustands (Host/Disk). Der Lease
    /// bleibt im Besitz des Schedulers und wird erst bei Terminalisierung per
    /// `release` freigegeben. Der KV-Port meldet den Abschluss asynchron über
    /// [`KvEvent::Offloaded`] oder [`KvEvent::OffloadFailed`]. Bis dahin darf
    /// der Scheduler den Lease nicht reservieren oder committen.
    fn suspend(&mut self, _lease: KvLease) -> Result<(), KvError> {
        Ok(())
    }

    /// Initiiert das Zurückholen eines ausgelagerten Leases. Der KV-Port meldet
    /// den Abschluss über [`KvEvent::RestoreReady`] oder
    /// [`KvEvent::RestoreFailed`]; `WouldBlock` bedeutet, dass aktuell kein
    /// Geräteplatz frei ist und der Lease ausgelagert bleibt.
    fn restore(&mut self, _lease: KvLease) -> Result<(), KvError> {
        Err(KvError::Invalid)
    }

    /// Holt fällige asynchrone KV-Ereignisse ab (nicht blockierend).
    fn poll_events(&mut self) -> Vec<KvEvent> {
        Vec::new()
    }
}

/// Zeitquelle. Im Test eine virtuelle Uhr; Entscheidungen im Kern hängen nie von
/// Zeit ab, Zeitstempel dienen ausschließlich Events und Observations.
pub trait Clock {
    fn now(&self) -> u64;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LogitsHandle(pub u64);

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepKind {
    Prefill {
        tokens: Arc<[TokenId]>,
        start: usize,
        count: u32,
        emit_logits: bool,
    },
    Decode {
        token: TokenId,
        position: usize,
    },
}

impl StepKind {
    pub fn kind(&self) -> crate::types::StepItemKind {
        match self {
            Self::Prefill { .. } => crate::types::StepItemKind::Prefill,
            Self::Decode { .. } => crate::types::StepItemKind::Decode,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepItem {
    pub item_id: ItemId,
    pub request_id: RequestId,
    pub kind: StepKind,
    pub kv: KvView,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepPlan {
    pub step_id: StepId,
    pub api_version: u32,
    pub items: Vec<StepItem>,
}

impl StepPlan {
    pub(crate) fn new(step_id: StepId, items: Vec<StepItem>) -> Self {
        Self {
            step_id,
            api_version: API_VERSION,
            items,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvState {
    Clean,
    Poisoned,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ItemResult {
    PrefillDone {
        tokens_processed: u32,
        logits: Option<LogitsHandle>,
    },
    DecodeDone {
        logits: LogitsHandle,
    },
    Failed {
        error: ItemError,
        kv_state: KvState,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ItemOutcome {
    pub item_id: ItemId,
    pub result: ItemResult,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepOutcome {
    pub step_id: StepId,
    pub items: Vec<ItemOutcome>,
    pub compute_ns: u64,
}

/// Ergebnis eines kompletten Schritt-Zyklus für [`crate::Scheduler::commit_step`].
pub struct StepCompletion {
    pub step_id: StepId,
    pub compute: Result<StepOutcome, ExecuteError>,
    /// `None`, wenn kein Item Logits angefordert hat.
    pub sampling: Option<Result<SampleOutcome, SampleError>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    Eos,
    StopSequence,
    Grammar,
    PolicyHook,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenDisposition {
    Continue,
    Stop { reason: StopReason, emit: bool },
}

#[derive(Clone, Debug, PartialEq)]
pub enum SampleResult {
    Token {
        token: TokenId,
        logprob: Option<f32>,
        disposition: TokenDisposition,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenHistoryView {
    pub prompt: Arc<[TokenId]>,
    pub generated: Arc<[TokenId]>,
}

#[derive(Clone, Debug)]
pub struct SampleItem {
    pub item_id: ItemId,
    pub request_id: RequestId,
    pub logits: LogitsHandle,
    /// Position, an der das neue Token entsteht.
    pub position: usize,
    pub params: Arc<SamplingSpec>,
    pub stop: Arc<StopPolicy>,
    pub history: TokenHistoryView,
    pub seed: u64,
    pub generated_index: u32,
}

#[derive(Clone, Debug)]
pub struct SampleBatch {
    pub step_id: StepId,
    pub items: Vec<SampleItem>,
}

#[derive(Clone, Debug)]
pub struct SampleResultEntry {
    pub item_id: ItemId,
    pub result: Result<SampleResult, SampleError>,
}

#[derive(Clone, Debug)]
pub struct SampleOutcome {
    pub step_id: StepId,
    pub items: Vec<SampleResultEntry>,
    pub sample_ns: u64,
}

/// Rechen-Port (Prefill/Decode). Der Executor schreibt nur in die in `StepPlan`
/// reservierten KV-Bereiche und wählt selbst keine Tokens und keine Stop-Gründe.
pub trait StepExecutor {
    fn caps(&self) -> EngineCaps;

    fn execute(&mut self, plan: &StepPlan) -> Result<StepOutcome, ExecuteError>;

    /// Gibt ein Logits-Handle frei. Der Treiber ruft dies nach Sampling oder im
    /// Fehlerfall genau einmal je Handle auf.
    fn release_logits(&mut self, handle: LogitsHandle);
}

/// Nachgelagerter Token-Schritt. Batch-Zusammensetzung und Reihenfolge dürfen das
/// Ergebnis je Request nicht ändern; der Sampler schreibt kein KV.
pub trait SamplerPort {
    fn sample(&mut self, batch: &SampleBatch) -> Result<SampleOutcome, SampleError>;
}
