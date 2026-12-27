//! Deterministische CPU-Fakes für Scheduler-Tests ohne GPU und ohne Dienste.
//!
//! Die Fakes sind öffentlich und werden auch von Integrationstests benutzt.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::ports::{
    Clock, ItemOutcome, ItemResult, KvError, KvEvent, KvLease, KvPort, KvReservation, LogitsHandle,
    PrefixMatch, SampleBatch, SampleItem, SampleOutcome, SampleResult, SamplerPort, StepExecutor,
    StepKind, StepOutcome, StepPlan, StopReason, TokenDisposition,
};
use crate::types::{
    CacheSalt, EngineCaps, ExecuteError, ItemError, ItemId, RequestId, SampleError, TokenId,
};

#[derive(Clone, Debug, Default)]
pub struct VirtualClock {
    now: u64,
}

impl VirtualClock {
    pub const fn new(now: u64) -> Self {
        Self { now }
    }
    pub fn advance(&mut self, delta: u64) {
        self.now += delta;
    }
    pub fn set(&mut self, now: u64) {
        self.now = now;
    }
}

impl Clock for VirtualClock {
    fn now(&self) -> u64 {
        self.now
    }
}

// ---- FakeKv -----------------------------------------------------------------

#[derive(Clone, Debug)]
struct FakeLease {
    request: RequestId,
    device: usize,
    offloaded: usize,
    suspended: bool,
}

#[derive(Clone, Debug)]
struct FakeReservation {
    lease_token: u64,
    len: usize,
}

pub struct FakeKv {
    total_tokens: usize,
    free_tokens: usize,
    committed_tokens: usize,
    next_lease: u64,
    next_reservation: u64,
    prefix_matches: BTreeMap<(Vec<TokenId>, Option<CacheSalt>), usize>,
    leases: BTreeMap<u64, FakeLease>,
    reservations: BTreeMap<u64, FakeReservation>,
    fail_lookup: VecDeque<KvError>,
    fail_admit: VecDeque<KvError>,
    fail_reserve: VecDeque<KvError>,
    fail_suspend: VecDeque<KvError>,
    fail_restore: VecDeque<KvError>,
    offload_failures: VecDeque<KvError>,
    restore_failures: VecDeque<KvError>,
    events: VecDeque<KvEvent>,
    released_leases: u64,
    double_release_attempts: u64,
    leaked_reservations: u64,
    reserve_attempts: u64,
    reserve_denials: u64,
    suspend_calls: u64,
    restore_calls: u64,
}

impl FakeKv {
    pub fn new(total_tokens: usize) -> Self {
        Self {
            total_tokens,
            free_tokens: total_tokens,
            committed_tokens: 0,
            next_lease: 1,
            next_reservation: 1,
            prefix_matches: BTreeMap::new(),
            leases: BTreeMap::new(),
            reservations: BTreeMap::new(),
            fail_lookup: VecDeque::new(),
            fail_admit: VecDeque::new(),
            fail_reserve: VecDeque::new(),
            fail_suspend: VecDeque::new(),
            fail_restore: VecDeque::new(),
            offload_failures: VecDeque::new(),
            restore_failures: VecDeque::new(),
            events: VecDeque::new(),
            released_leases: 0,
            double_release_attempts: 0,
            leaked_reservations: 0,
            reserve_attempts: 0,
            reserve_denials: 0,
            suspend_calls: 0,
            restore_calls: 0,
        }
    }

    pub fn set_prefix(
        &mut self,
        tokens: &[TokenId],
        salt: Option<CacheSalt>,
        cached_tokens: usize,
    ) {
        self.prefix_matches
            .insert((tokens.to_vec(), salt), cached_tokens);
    }

    pub fn push_lookup_error(&mut self, err: KvError) {
        self.fail_lookup.push_back(err);
    }
    pub fn push_admit_error(&mut self, err: KvError) {
        self.fail_admit.push_back(err);
    }
    pub fn push_reserve_error(&mut self, err: KvError) {
        self.fail_reserve.push_back(err);
    }
    /// Synchroner Fehler beim nächsten `suspend` (Offload startet nicht).
    pub fn push_suspend_error(&mut self, err: KvError) {
        self.fail_suspend.push_back(err);
    }
    /// Asynchroner `OffloadFailed` nach dem nächsten sonst erfolgreichen `suspend`.
    pub fn queue_offload_failure(&mut self, err: KvError) {
        self.offload_failures.push_back(err);
    }
    /// Synchroner Fehler beim nächsten `restore`.
    pub fn push_restore_error(&mut self, err: KvError) {
        self.fail_restore.push_back(err);
    }
    /// Asynchroner `RestoreFailed` nach dem nächsten sonst erfolgreichen `restore`.
    pub fn queue_restore_failure(&mut self, err: KvError) {
        self.restore_failures.push_back(err);
    }
    pub fn push_event(&mut self, event: KvEvent) {
        self.events.push_back(event);
    }

    pub fn free_tokens(&self) -> usize {
        self.free_tokens
    }
    pub fn committed_tokens(&self) -> usize {
        self.committed_tokens
    }
    pub fn active_leases(&self) -> usize {
        self.leases.len()
    }
    pub fn outstanding_reservations(&self) -> usize {
        self.reservations.len()
    }
    pub fn leaked_reservations(&self) -> u64 {
        self.leaked_reservations
    }
    pub fn released_leases(&self) -> u64 {
        self.released_leases
    }
    pub fn double_release_attempts(&self) -> u64 {
        self.double_release_attempts
    }
    pub fn reserve_attempts(&self) -> u64 {
        self.reserve_attempts
    }
    pub fn reserve_denials(&self) -> u64 {
        self.reserve_denials
    }
    pub fn suspend_calls(&self) -> u64 {
        self.suspend_calls
    }
    pub fn restore_calls(&self) -> u64 {
        self.restore_calls
    }
    pub fn lease_of(&self, request: RequestId) -> Option<KvLease> {
        self.leases.iter().find_map(|(token, state)| {
            (state.request == request).then_some(KvLease {
                token: *token,
                request,
            })
        })
    }
    pub fn is_suspended(&self, request: RequestId) -> bool {
        self.leases
            .values()
            .any(|state| state.request == request && state.suspended)
    }
}

impl KvPort for FakeKv {
    fn capacity(&self) -> crate::ports::KvCapacity {
        crate::ports::KvCapacity {
            total_tokens: self.total_tokens,
            free_tokens: self.free_tokens,
        }
    }

    fn lookup_prefix(
        &mut self,
        tokens: &[TokenId],
        salt: Option<CacheSalt>,
    ) -> Result<PrefixMatch, KvError> {
        if let Some(err) = self.fail_lookup.pop_front() {
            return Err(err);
        }
        let cached = self
            .prefix_matches
            .get(&(tokens.to_vec(), salt))
            .copied()
            .unwrap_or(0);
        Ok(PrefixMatch {
            cached_tokens: cached,
        })
    }

    fn admit(
        &mut self,
        request: RequestId,
        _prompt_len: usize,
        _prefix: &PrefixMatch,
    ) -> Result<KvLease, KvError> {
        if let Some(err) = self.fail_admit.pop_front() {
            return Err(err);
        }
        let token = self.next_lease;
        self.next_lease += 1;
        self.leases.insert(
            token,
            FakeLease {
                request,
                device: 0,
                offloaded: 0,
                suspended: false,
            },
        );
        Ok(KvLease { token, request })
    }

    fn reserve(
        &mut self,
        lease: &KvLease,
        positions: std::ops::Range<usize>,
    ) -> Result<KvReservation, KvError> {
        self.reserve_attempts += 1;
        if let Some(err) = self.fail_reserve.pop_front() {
            if err == KvError::WouldBlock {
                self.reserve_denials += 1;
            }
            return Err(err);
        }
        let Some(state) = self.leases.get(&lease.token) else {
            return Err(KvError::Invalid);
        };
        if state.request != lease.request {
            return Err(KvError::Invalid);
        }
        if state.suspended {
            return Err(KvError::Invalid);
        }
        if positions.start >= positions.end {
            return Err(KvError::Invalid);
        }
        let len = positions.end - positions.start;
        if len > self.free_tokens {
            self.reserve_denials += 1;
            return Err(KvError::WouldBlock);
        }
        self.free_tokens -= len;
        let token = self.next_reservation;
        self.next_reservation += 1;
        self.reservations.insert(
            token,
            FakeReservation {
                lease_token: lease.token,
                len,
            },
        );
        Ok(KvReservation {
            token,
            lease: *lease,
            start: positions.start,
            len,
        })
    }

    fn commit(&mut self, reservation: KvReservation) -> Result<(), KvError> {
        let Some(res) = self.reservations.remove(&reservation.token) else {
            return Err(KvError::Invalid);
        };
        let Some(lease) = self.leases.get_mut(&res.lease_token) else {
            // Der Request wurde inzwischen freigegeben; Kapazität nicht doppelt freigeben.
            self.committed_tokens += res.len;
            return Err(KvError::Invalid);
        };
        if lease.suspended {
            return Err(KvError::Invalid);
        }
        lease.device += res.len;
        self.committed_tokens += res.len;
        Ok(())
    }

    fn abort(&mut self, reservation: KvReservation) -> Result<(), KvError> {
        let Some(res) = self.reservations.remove(&reservation.token) else {
            return Err(KvError::Invalid);
        };
        self.free_tokens += res.len;
        Ok(())
    }

    fn release(&mut self, lease: KvLease) {
        let Some(state) = self.leases.remove(&lease.token) else {
            self.double_release_attempts += 1;
            return;
        };
        self.released_leases += 1;
        self.free_tokens += state.device;
        self.committed_tokens = self
            .committed_tokens
            .saturating_sub(state.device + state.offloaded);
        // Defensive Bereinigung: der Scheduler sollte Reservierungen vorher
        // abbrechen; Leaks werden für Tests gezählt.
        let stale: Vec<u64> = self
            .reservations
            .iter()
            .filter(|(_, res)| res.lease_token == lease.token)
            .map(|(token, _)| *token)
            .collect();
        for token in stale {
            if let Some(res) = self.reservations.remove(&token) {
                self.leaked_reservations += 1;
                self.free_tokens += res.len;
            }
        }
    }

    fn suspend(&mut self, lease: KvLease) -> Result<(), KvError> {
        if let Some(err) = self.fail_suspend.pop_front() {
            return Err(err);
        }
        let Some(state) = self.leases.get_mut(&lease.token) else {
            return Err(KvError::Invalid);
        };
        if state.request != lease.request || state.suspended {
            return Err(KvError::Invalid);
        }
        self.suspend_calls += 1;
        if let Some(err) = self.offload_failures.pop_front() {
            self.events.push_back(KvEvent::OffloadFailed {
                request: lease.request,
                error: err,
            });
            return Ok(());
        }
        self.free_tokens += state.device;
        state.offloaded += state.device;
        state.device = 0;
        state.suspended = true;
        self.events.push_back(KvEvent::Offloaded {
            request: lease.request,
        });
        Ok(())
    }

    fn restore(&mut self, lease: KvLease) -> Result<(), KvError> {
        if let Some(err) = self.fail_restore.pop_front() {
            return Err(err);
        }
        let (offloaded, suspended) = match self.leases.get(&lease.token) {
            Some(state) if state.request == lease.request => (state.offloaded, state.suspended),
            _ => return Err(KvError::Invalid),
        };
        if !suspended {
            return Err(KvError::Invalid);
        }
        if let Some(err) = self.restore_failures.pop_front() {
            self.restore_calls += 1;
            self.events.push_back(KvEvent::RestoreFailed {
                request: lease.request,
                error: err,
            });
            return Ok(());
        }
        if offloaded > self.free_tokens {
            return Err(KvError::WouldBlock);
        }
        self.free_tokens -= offloaded;
        if let Some(state) = self.leases.get_mut(&lease.token) {
            state.device += offloaded;
            state.offloaded = 0;
            state.suspended = false;
        }
        self.restore_calls += 1;
        self.events.push_back(KvEvent::RestoreReady {
            request: lease.request,
            lease,
        });
        Ok(())
    }

    fn poll_events(&mut self) -> Vec<KvEvent> {
        self.events.drain(..).collect()
    }
}

// ---- FakeExecutor -----------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepBehavior {
    Normal,
    FailItem {
        request: RequestId,
        error: ItemError,
        kv_state: crate::ports::KvState,
    },
    FailBatch(ExecuteError),
    WrongStepId,
    DropFirstItem,
    DuplicateFirstItem,
    UnknownItem,
    WrongTokenCount,
    MissingLogits,
    UnexpectedLogits,
}

pub struct FakeExecutor {
    caps: EngineCaps,
    behaviors: VecDeque<StepBehavior>,
    next_handle: u64,
    pub executed_steps: Vec<crate::types::StepId>,
    pub plans: Vec<StepPlan>,
    pub released_logits: Vec<LogitsHandle>,
}

impl FakeExecutor {
    pub fn new(caps: EngineCaps) -> Self {
        Self {
            caps,
            behaviors: VecDeque::new(),
            next_handle: 1,
            executed_steps: Vec::new(),
            plans: Vec::new(),
            released_logits: Vec::new(),
        }
    }

    pub fn push_behavior(&mut self, behavior: StepBehavior) {
        self.behaviors.push_back(behavior);
    }

    fn alloc_handle(&mut self) -> LogitsHandle {
        let handle = LogitsHandle(self.next_handle);
        self.next_handle += 1;
        handle
    }
}

impl StepExecutor for FakeExecutor {
    fn caps(&self) -> EngineCaps {
        self.caps.clone()
    }

    fn execute(&mut self, plan: &StepPlan) -> Result<StepOutcome, ExecuteError> {
        self.executed_steps.push(plan.step_id);
        self.plans.push(plan.clone());
        let behavior = self.behaviors.pop_front().unwrap_or(StepBehavior::Normal);
        if let StepBehavior::FailBatch(err) = &behavior {
            return Err(err.clone());
        }

        let mut items: Vec<ItemOutcome> = Vec::new();
        let mut missing_logits_done = false;
        let mut unexpected_logits_done = false;
        let mut wrong_count_done = false;

        for (index, item) in plan.items.iter().enumerate() {
            if matches!(behavior, StepBehavior::DropFirstItem) && index == 0 {
                continue;
            }
            if let StepBehavior::FailItem {
                request,
                error,
                kv_state,
            } = &behavior
                && *request == item.request_id
            {
                items.push(ItemOutcome {
                    item_id: item.item_id,
                    result: ItemResult::Failed {
                        error: error.clone(),
                        kv_state: *kv_state,
                    },
                });
                continue;
            }
            let result = match &item.kind {
                StepKind::Prefill {
                    count, emit_logits, ..
                } => {
                    let mut tokens_processed = *count;
                    if matches!(behavior, StepBehavior::WrongTokenCount) && !wrong_count_done {
                        wrong_count_done = true;
                        tokens_processed = tokens_processed.wrapping_add(1);
                    }
                    let mut logits = if *emit_logits {
                        Some(self.alloc_handle())
                    } else {
                        None
                    };
                    if matches!(behavior, StepBehavior::MissingLogits)
                        && *emit_logits
                        && !missing_logits_done
                    {
                        missing_logits_done = true;
                        logits = None;
                    }
                    if matches!(behavior, StepBehavior::UnexpectedLogits)
                        && !*emit_logits
                        && !unexpected_logits_done
                    {
                        unexpected_logits_done = true;
                        logits = Some(self.alloc_handle());
                    }
                    ItemResult::PrefillDone {
                        tokens_processed,
                        logits,
                    }
                }
                StepKind::Decode { .. } => ItemResult::DecodeDone {
                    logits: self.alloc_handle(),
                },
            };
            items.push(ItemOutcome {
                item_id: item.item_id,
                result,
            });
        }

        match behavior {
            StepBehavior::DuplicateFirstItem => {
                if let Some(first) = items.first().cloned() {
                    items.push(first);
                }
            }
            StepBehavior::UnknownItem => {
                items.push(ItemOutcome {
                    item_id: ItemId::MAX,
                    result: ItemResult::DecodeDone {
                        logits: self.alloc_handle(),
                    },
                });
            }
            _ => {}
        }

        let step_id = if matches!(behavior, StepBehavior::WrongStepId) {
            plan.step_id.wrapping_add(1)
        } else {
            plan.step_id
        };
        Ok(StepOutcome {
            step_id,
            items,
            compute_ns: 1,
        })
    }

    fn release_logits(&mut self, handle: LogitsHandle) {
        self.released_logits.push(handle);
    }
}

// ---- FakeSampler ------------------------------------------------------------

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum SamplerBehavior {
    #[default]
    Normal,
    WrongStepId,
    MissingFirst,
    DuplicateFirst,
    ExtraItem,
}

pub struct FakeSampler {
    pub base_token: TokenId,
    pub logprob: Option<f32>,
    pub stop_hidden_at: BTreeMap<RequestId, u32>,
    pub stop_visible_at: BTreeMap<RequestId, u32>,
    pub fail_items: BTreeSet<RequestId>,
    pub fail_batch: Option<SampleError>,
    pub behavior: SamplerBehavior,
    pub reverse_items: bool,
    pub sample_ns: u64,
    pub batches: Vec<SampleBatch>,
    pub calls: usize,
}

impl Default for FakeSampler {
    fn default() -> Self {
        Self {
            base_token: 1000,
            logprob: Some(-0.25),
            stop_hidden_at: BTreeMap::new(),
            stop_visible_at: BTreeMap::new(),
            fail_items: BTreeSet::new(),
            fail_batch: None,
            behavior: SamplerBehavior::Normal,
            reverse_items: false,
            sample_ns: 2,
            batches: Vec::new(),
            calls: 0,
        }
    }
}

impl FakeSampler {
    pub fn new() -> Self {
        Self::default()
    }

    fn make_entry(&self, item: &SampleItem) -> (ItemId, Result<SampleResult, SampleError>) {
        if self.fail_items.contains(&item.request_id) {
            return (
                item.item_id,
                Err(SampleError::Backend("scripted sample failure")),
            );
        }
        let token = self.base_token.wrapping_add(item.generated_index);
        let disposition =
            if self.stop_hidden_at.get(&item.request_id) == Some(&item.generated_index) {
                TokenDisposition::Stop {
                    reason: StopReason::Eos,
                    emit: false,
                }
            } else if self.stop_visible_at.get(&item.request_id) == Some(&item.generated_index) {
                TokenDisposition::Stop {
                    reason: StopReason::Eos,
                    emit: true,
                }
            } else {
                TokenDisposition::Continue
            };
        (
            item.item_id,
            Ok(SampleResult::Token {
                token,
                logprob: self.logprob,
                disposition,
            }),
        )
    }
}

impl SamplerPort for FakeSampler {
    fn sample(&mut self, batch: &SampleBatch) -> Result<SampleOutcome, SampleError> {
        self.calls += 1;
        self.batches.push(batch.clone());
        if let Some(err) = &self.fail_batch {
            return Err(err.clone());
        }
        let mut items: Vec<_> = batch
            .items
            .iter()
            .map(|item| self.make_entry(item))
            .collect();
        match self.behavior {
            SamplerBehavior::Normal => {}
            SamplerBehavior::MissingFirst => {
                if !items.is_empty() {
                    let _ = items.remove(0);
                }
            }
            SamplerBehavior::DuplicateFirst => {
                if let Some(first) = items.first().cloned() {
                    items.push(first);
                }
            }
            SamplerBehavior::ExtraItem => {
                let id = batch
                    .items
                    .first()
                    .map(|item| item.item_id.wrapping_add(1_000_000))
                    .unwrap_or(ItemId::MAX);
                items.push((
                    id,
                    Ok(SampleResult::Token {
                        token: self.base_token,
                        logprob: self.logprob,
                        disposition: TokenDisposition::Continue,
                    }),
                ));
            }
            SamplerBehavior::WrongStepId => {}
        }
        if self.reverse_items {
            items.reverse();
        }
        let step_id = if self.behavior == SamplerBehavior::WrongStepId {
            batch.step_id.wrapping_add(1)
        } else {
            batch.step_id
        };
        let entries = items
            .into_iter()
            .map(|(item_id, result)| crate::ports::SampleResultEntry { item_id, result })
            .collect();
        Ok(SampleOutcome {
            step_id,
            items: entries,
            sample_ns: self.sample_ns,
        })
    }
}
