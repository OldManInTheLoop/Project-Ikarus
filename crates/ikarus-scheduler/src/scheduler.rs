//! Scheduler-Kern: Zustandsmaschine, Queue/Admission, Schrittplanung, Commit/Abort.
//!
//! Der Kern ist synchron und besitzt keine Threads, Timer, Futures oder Ports.
//! KV-, Rechen- und Sampling-Ports werden an den Operationen übergeben, damit
//! derselbe Zustandsautomat mit Fakes (CPU, deterministisch) und später mit den
//! echten Sektionen betrieben werden kann.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use crate::ports::{
    ItemResult, KvError, KvEvent, KvLease, KvPort, KvReservation, KvView, LogitsHandle,
    PrefixMatch, SampleBatch, SampleItem, SampleOutcome, SampleResult, SamplerPort, StepCompletion,
    StepExecutor, StepItem, StepKind, StepOutcome, StepPlan, TokenDisposition, TokenHistoryView,
};
use crate::types::{
    API_VERSION, CacheSalt, CancelAck, CancelReason, ClientId, ConfigError, EngineCaps,
    ExecuteErrorKind, FinishReason, ItemId, ModelLimits, NewRequest, Observation,
    PrefillConstraints, Priority, RequestError, RequestEvent, RequestId, RequestObservation,
    RequestPhase, RequestSnapshot, RestoreFailurePolicy, SampleError, SamplingSpec,
    SchedulerConfig, SchedulerError, SchedulerSnapshot, StepId, StepItemKind, StepObservation,
    StopPolicy, SubmitError, TerminalState, Timestamp, TokenId, Usage, ValidationError, WaitReason,
};

mod verify;
pub use verify::Verified;

const RECENT_TERMINAL_CAP: usize = 1024;

#[derive(Debug)]
struct RequestState {
    id: RequestId,
    client: ClientId,
    prompt: Arc<[TokenId]>,
    max_new_tokens: usize,
    seed: u64,
    sampling: Arc<SamplingSpec>,
    stop: Arc<StopPolicy>,
    cache_salt: Option<CacheSalt>,
    priority: Priority,
    queue_seq: u64,
    admitted_seq: Option<u64>,
    phase: RequestPhase,
    /// Phase vor einem Suspend; für Rückkehr nach `OffloadFailed`/`RestoreReady`.
    saved_phase: Option<RequestPhase>,
    lease: Option<KvLease>,
    cached_prefix_tokens: usize,
    generated: Vec<TokenId>,
    pending: VecDeque<RequestEvent>,
    submitted_at: Timestamp,
    admitted_at: Option<Timestamp>,
    first_token_at: Option<Timestamp>,
    terminal_at: Option<Timestamp>,
    last_served_step: u64,
    in_step: Option<StepId>,
    cancel_reason: Option<CancelReason>,
    prefill_chunks: u64,
    decode_steps: u64,
}

impl RequestState {
    fn usage(&self) -> Usage {
        Usage {
            prompt_tokens: self.prompt.len(),
            cached_prompt_tokens: self.cached_prefix_tokens,
            generated_tokens: self.generated.len(),
        }
    }

    fn is_terminal(&self) -> bool {
        matches!(self.phase, RequestPhase::Terminal(_))
    }

    fn is_queued(&self) -> bool {
        matches!(self.phase, RequestPhase::Queued)
    }

    fn can_schedule(&self, cfg: &SchedulerConfig) -> bool {
        !self.is_terminal()
            && self.in_step.is_none()
            && self.pending.len() + 2 <= cfg.max_pending_events_per_request
    }

    fn snapshot(&self) -> RequestSnapshot {
        RequestSnapshot {
            request_id: self.id,
            client: self.client,
            priority: self.priority,
            phase: self.phase.clone(),
            prompt_tokens: self.prompt.len(),
            max_new_tokens: self.max_new_tokens,
            generated_tokens: self.generated.len(),
            cached_prefix_tokens: self.cached_prefix_tokens,
            pending_events: self.pending.len(),
            submitted_at: self.submitted_at,
            admitted_at: self.admitted_at,
            first_token_at: self.first_token_at,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum ExpectedKind {
    Prefill { count: u32, emit_logits: bool },
    Decode,
}

impl ExpectedKind {
    fn step_kind(self) -> StepItemKind {
        match self {
            Self::Prefill { .. } => StepItemKind::Prefill,
            Self::Decode => StepItemKind::Decode,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ExpectedItem {
    request_id: RequestId,
    kind: ExpectedKind,
}

struct InFlight {
    step_id: StepId,
    /// None: a mixed step of `plan_step`, which runs alone.
    lane: Option<Lane>,
    expectations: BTreeMap<ItemId, ExpectedItem>,
    reservations: BTreeMap<ItemId, KvReservation>,
    order: Vec<ItemId>,
    requests: Vec<RequestId>,
    planned_prefill_tokens: usize,
    resumed_prefill_tokens: usize,
    planned_decode_tokens: usize,
}

struct PlannedItem {
    request_id: RequestId,
    kind: StepKind,
    kv: KvView,
    reservation: KvReservation,
    expected: ExpectedKind,
}

/// Kinds of work that may be in flight at the same time: a decode step of all running requests, and two
/// prefill passes, each over several prompts, that the graph interrupts between its layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lane {
    Decode,
    /// Whole prompt rests of up to `EngineCaps::max_short_tokens` rows. They overtake a long pass.
    Short,
    Long,
}

/// Der Scheduler-Kern. Ein Besitzer (Adapter) ruft die Methoden nacheinander auf.
pub struct Scheduler {
    cfg: SchedulerConfig,
    limits: ModelLimits,
    caps: EngineCaps,
    requests: BTreeMap<RequestId, RequestState>,
    queued: Vec<RequestId>,
    recent_terminal: VecDeque<RequestId>,
    recent_terminal_set: BTreeSet<RequestId>,
    queued_prompt_tokens: usize,
    queued_by_client: BTreeMap<ClientId, usize>,
    active_by_client: BTreeMap<ClientId, usize>,
    active_requests: usize,
    next_request_id: RequestId,
    next_step_id: StepId,
    next_item_id: ItemId,
    next_queue_seq: u64,
    next_admitted_seq: u64,
    last_planned_was_prefill: bool,
    /// At most one per lane.
    in_flight: Vec<InFlight>,
    observations: VecDeque<Observation>,
    engine_faulted: bool,
    shutting_down: bool,
    steps_planned: u64,
    steps_committed: u64,
    cancellations: u64,
    errors: u64,
}

impl Scheduler {
    /// Validiert Konfiguration und Fähigkeiten. Ein Mismatch ist ein Startfehler.
    pub fn new(
        cfg: SchedulerConfig,
        limits: ModelLimits,
        caps: EngineCaps,
    ) -> Result<Self, ConfigError> {
        validate_config(&cfg, limits, &caps)?;
        Ok(Self {
            cfg,
            limits,
            caps,
            requests: BTreeMap::new(),
            queued: Vec::new(),
            recent_terminal: VecDeque::new(),
            recent_terminal_set: BTreeSet::new(),
            queued_prompt_tokens: 0,
            queued_by_client: BTreeMap::new(),
            active_by_client: BTreeMap::new(),
            active_requests: 0,
            next_request_id: 1,
            next_step_id: 1,
            next_item_id: 1,
            next_queue_seq: 1,
            next_admitted_seq: 1,
            last_planned_was_prefill: false,
            in_flight: Vec::new(),
            observations: VecDeque::new(),
            engine_faulted: false,
            shutting_down: false,
            steps_planned: 0,
            steps_committed: 0,
            cancellations: 0,
            errors: 0,
        })
    }

    /// Read-only selection policy for adapters before executing the step.
    pub fn sampling_spec(&self, id: RequestId) -> Option<&SamplingSpec> {
        self.requests.get(&id).map(|r| r.sampling.as_ref())
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.cfg
    }

    pub fn limits(&self) -> ModelLimits {
        self.limits
    }

    pub fn caps(&self) -> &EngineCaps {
        &self.caps
    }

    pub fn is_engine_faulted(&self) -> bool {
        self.engine_faulted
    }

    pub fn is_shutting_down(&self) -> bool {
        self.shutting_down
    }

    pub fn in_flight_step(&self) -> Option<StepId> {
        self.in_flight.first().map(|f| f.step_id)
    }

    pub fn has_pending_work(&self) -> bool {
        !self.queued.is_empty() || self.active_requests > 0 || !self.in_flight.is_empty()
    }

    /// Neuzugänge ablehnen, bestehende Requests weiter bedienbar lassen.
    pub fn begin_shutdown(&mut self) {
        self.shutting_down = true;
    }

    /// Einreichern einer Anfrage. Die RequestId wird deterministisch vom Scheduler vergeben.
    pub fn submit(&mut self, req: NewRequest, now: Timestamp) -> Result<RequestId, SubmitError> {
        if self.shutting_down {
            return Err(SubmitError::SchedulerShuttingDown);
        }
        if self.engine_faulted {
            return Err(SubmitError::EngineFaulted);
        }
        self.validate_request(&req)
            .map_err(SubmitError::InvalidRequest)?;

        let prompt_len = req.tokens.len();
        let next_tokens = self
            .queued_prompt_tokens
            .checked_add(prompt_len)
            .ok_or(SubmitError::QueueFull)?;
        if self.queued.len() >= self.cfg.max_queued_requests
            || next_tokens > self.cfg.max_queued_prompt_tokens
        {
            return Err(SubmitError::QueueFull);
        }
        if self.queued_client_count(req.client) >= self.cfg.per_client_max_queued {
            return Err(SubmitError::ClientQuotaExceeded);
        }

        let id = self.next_request_id;
        self.next_request_id += 1;
        let queue_seq = self.next_queue_seq;
        self.next_queue_seq += 1;
        let position_hint = self.queued.len();
        let mut pending = VecDeque::new();
        pending.push_back(RequestEvent::Queued {
            request_id: id,
            queue_seq,
            position_hint,
            at: now,
        });

        let state = RequestState {
            id,
            client: req.client,
            prompt: req.tokens,
            max_new_tokens: req.max_new_tokens,
            seed: req.seed,
            sampling: Arc::new(req.sampling),
            stop: Arc::new(req.stop),
            cache_salt: req.cache_salt,
            priority: req.priority,
            queue_seq,
            admitted_seq: None,
            phase: RequestPhase::Queued,
            saved_phase: None,
            lease: None,
            cached_prefix_tokens: 0,
            generated: Vec::new(),
            pending,
            submitted_at: now,
            admitted_at: None,
            first_token_at: None,
            terminal_at: None,
            last_served_step: 0,
            in_step: None,
            cancel_reason: None,
            prefill_chunks: 0,
            decode_steps: 0,
        };
        let client = state.client;
        self.requests.insert(id, state);
        self.queued.push(id);
        self.queued_prompt_tokens = next_tokens;
        self.inc_queued_client(client);
        Ok(id)
    }

    fn validate_request(&self, req: &NewRequest) -> Result<(), ValidationError> {
        if req.tokens.is_empty() {
            return Err(ValidationError::EmptyPrompt);
        }
        if req.max_new_tokens == 0 {
            return Err(ValidationError::MaxNewTokensZero);
        }
        let prompt = req.tokens.len();
        let total =
            prompt
                .checked_add(req.max_new_tokens)
                .ok_or(ValidationError::ContextExceeded {
                    prompt,
                    max_new: req.max_new_tokens,
                    context: self.limits.max_context_tokens,
                })?;
        if total > self.limits.max_context_tokens {
            return Err(ValidationError::ContextExceeded {
                prompt,
                max_new: req.max_new_tokens,
                context: self.limits.max_context_tokens,
            });
        }
        if let Err(error) = req.sampling.validate() {
            let name = match error {
                ikarus_sampler::SamplingError::InvalidParameter(name) => name,
                _ => "sampling",
            };
            return Err(ValidationError::InvalidSampling(name));
        }
        Ok(())
    }

    /// Versucht wartende Requests aufzunehmen. Ein nicht aufnahmefähiger Request
    /// geht nicht verloren; die Prüfung schaut auch hinter ihn (kein HoL-Verlust).
    pub fn admit_ready(
        &mut self,
        kv: &mut dyn KvPort,
        now: Timestamp,
    ) -> Result<usize, SchedulerError> {
        if self.engine_faulted {
            return Err(SchedulerError::EngineFaulted);
        }
        let mut candidates = self.queued.clone();
        candidates.sort_by_key(|id| {
            let req = &self.requests[id];
            (Reverse(req.priority), req.queue_seq, *id)
        });
        let mut admitted = 0usize;

        for id in candidates {
            if self.active_requests >= self.cfg.max_active_requests {
                break;
            }
            let Some((client, prompt, salt, prompt_len)) = self.requests.get(&id).and_then(|req| {
                if req.is_queued() {
                    Some((
                        req.client,
                        req.prompt.clone(),
                        req.cache_salt,
                        req.prompt.len(),
                    ))
                } else {
                    None
                }
            }) else {
                // Nur aufräumen, wenn der Eintrag nicht mehr in der Queue steht.
                if self.requests.get(&id).is_none_or(|req| !req.is_queued()) {
                    self.queued.retain(|x| *x != id);
                }
                continue;
            };
            if self.active_client_count(client) >= self.cfg.per_client_max_active || kv.waits(&prompt, salt) {
                continue;
            }

            // Bei KV-Druck (WouldBlock in Lookup/Admit) wird höchstens ein
            // aktiver Victim suspendiert und der Versuch einmal wiederholt.
            let mut retried = false;
            let admitted_lease = loop {
                let prefix = match kv.lookup_prefix(&prompt, salt) {
                    Ok(prefix) => prefix,
                    Err(KvError::WouldBlock) => {
                        if self.cfg.kv_preemption_enabled && !retried && self.preempt_one_victim(kv)
                        {
                            retried = true;
                            continue;
                        }
                        break None;
                    }
                    Err(err) => {
                        self.fail_request(id, map_kv_error(err), kv, now);
                        break None;
                    }
                };
                // Immer mindestens ein Prompt-Token durch Prefill schicken (Logits).
                let cached = prefix.cached_tokens.min(prompt_len.saturating_sub(1));
                let prefix = PrefixMatch {
                    cached_tokens: cached,
                };
                match kv.admit(id, prompt_len, &prefix) {
                    Ok(lease) => break Some((cached, lease)),
                    Err(KvError::WouldBlock) => {
                        if self.cfg.kv_preemption_enabled && !retried && self.preempt_one_victim(kv)
                        {
                            retried = true;
                            continue;
                        }
                        break None;
                    }
                    Err(err) => {
                        self.fail_request(id, map_kv_error(err), kv, now);
                        break None;
                    }
                }
            };
            let Some((cached, lease)) = admitted_lease else {
                continue;
            };
            if lease.request != id {
                kv.release(lease);
                self.fail_request(
                    id,
                    RequestError::Internal {
                        detail: "kv lease request mismatch",
                    },
                    kv,
                    now,
                );
                continue;
            }

            // Ab hier ist die Aufnahme entschieden; Request aus Queue entfernen.
            self.queued.retain(|x| *x != id);
            self.queued_prompt_tokens = self.queued_prompt_tokens.saturating_sub(prompt_len);
            self.dec_queued_client(client);

            let admitted_seq = self.next_admitted_seq;
            self.next_admitted_seq += 1;
            let Some(req) = self.requests.get_mut(&id) else {
                // Sollte nicht vorkommen; Lease sauber zurückgeben.
                kv.release(lease);
                continue;
            };
            req.admitted_seq = Some(admitted_seq);
            req.lease = Some(lease);
            req.cached_prefix_tokens = cached;
            req.admitted_at = Some(now);
            req.phase = RequestPhase::Prefill { processed: cached };
            req.pending.push_back(RequestEvent::Admitted {
                request_id: id,
                cached_prefix_tokens: cached,
                at: now,
            });

            self.inc_active_client(client);
            self.active_requests += 1;
            admitted += 1;
        }
        Ok(admitted)
    }

    /// Plant genau einen Schritt und reserviert KV für jedes enthaltene Item.
    pub fn plan_step(
        &mut self,
        kv: &mut dyn KvPort,
        now: Timestamp,
    ) -> Result<Option<StepPlan>, SchedulerError> {
        self.plan(kv, now, None)
    }

    /// Plans one lane. The other lane may still be in flight: its requests stay out of this plan.
    /// A prefill pass takes as many prompts as fit. In a long one the oldest gets at least half of the rows, so it
    /// cannot starve. The others follow with the shortest rest first, because they answer soonest.
    pub fn plan_lane(
        &mut self,
        lane: Lane,
        kv: &mut dyn KvPort,
        now: Timestamp,
    ) -> Result<Option<StepPlan>, SchedulerError> {
        self.plan(kv, now, Some(lane))
    }

    fn plan(
        &mut self,
        kv: &mut dyn KvPort,
        now: Timestamp,
        lane: Option<Lane>,
    ) -> Result<Option<StepPlan>, SchedulerError> {
        if self.engine_faulted {
            return Err(SchedulerError::EngineFaulted);
        }
        if self.in_flight.iter().any(|f| lane.is_none() || f.lane.is_none() || f.lane == lane) {
            return Err(SchedulerError::StepInFlight);
        }

        let mut decode_ids = Vec::new();
        let mut prefill_ids = Vec::new();
        for req in self.requests.values() {
            if !req.can_schedule(&self.cfg) || req.lease.is_none_or(|l| kv.deferred(l)) {
                continue;
            }
            let key = (
                req.last_served_step,
                req.admitted_seq.unwrap_or(u64::MAX),
                req.id,
            );
            match req.phase {
                RequestPhase::Decode { .. } if matches!(lane, None | Some(Lane::Decode)) => decode_ids.push(key),
                RequestPhase::Prefill { processed } if lane.is_none_or(|l| {
                    l == if req.prompt.len() - processed <= self.caps.max_short_tokens { Lane::Short } else { Lane::Long }
                }) => prefill_ids.push(key),
                _ => {}
            }
        }
        decode_ids.sort_unstable();
        prefill_ids.sort_unstable();
        let decode_ids: Vec<RequestId> = decode_ids.into_iter().map(|k| k.2).collect();
        let prefill_ids: Vec<RequestId> = prefill_ids.into_iter().map(|k| k.2).collect();
        let total_budget = self
            .cfg
            .max_tokens_per_step
            .min(self.caps.max_tokens_per_step);
        let mut chosen: Vec<PlannedItem> = Vec::new();
        let max_items = self.caps.max_items_per_step;

        let both_kinds = !decode_ids.is_empty() && !prefill_ids.is_empty();
        let (decode_budget, mut prefill_budget, mixed) =
            if both_kinds && !self.caps.supports_mixed_batch {
                if self.last_planned_was_prefill {
                    (
                        self.cfg
                            .max_decode_tokens_per_step
                            .min(self.caps.max_decode_tokens_per_step)
                            .min(total_budget),
                        0usize,
                        false,
                    )
                } else {
                    (
                        0usize,
                        self.cfg
                            .max_prefill_tokens_per_step
                            .min(self.caps.max_prefill_tokens_per_step)
                            .min(total_budget),
                        false,
                    )
                }
            } else if decode_ids.is_empty() {
                (
                    0usize,
                    self.cfg
                        .max_prefill_tokens_per_step
                        .min(self.caps.max_prefill_tokens_per_step)
                        .min(total_budget),
                    true,
                )
            } else {
                (
                    self.cfg
                        .max_decode_tokens_per_step
                        .min(self.caps.max_decode_tokens_per_step)
                        .min(total_budget),
                    0usize,
                    true,
                )
            };

        // 1) Decode zuerst: ein Token je Request.
        let decode_cap = decode_budget;
        let mut decode_tokens = 0usize;
        if decode_cap > 0 {
            for id in decode_ids {
                if decode_tokens >= decode_cap || chosen.len() >= max_items {
                    break;
                }
                let Some(req) = self.requests.get(&id) else {
                    continue;
                };
                let Some(lease) = req.lease else {
                    continue;
                };
                let (generated, token, prompt_len) = match &req.phase {
                    RequestPhase::Decode { .. } if !req.generated.is_empty() => (
                        req.generated.len(),
                        *req.generated.last().unwrap(),
                        req.prompt.len(),
                    ),
                    _ => continue,
                };
                let position = prompt_len + generated - 1;
                match kv.reserve(&lease, position..position + 1) {
                    Ok(reservation) => {
                        chosen.push(PlannedItem {
                            request_id: id,
                            kind: StepKind::Decode { token, position },
                            kv: KvView {
                                lease,
                                start: position,
                                len: 1,
                            },
                            reservation,
                            expected: ExpectedKind::Decode,
                        });
                        decode_tokens += 1;
                    }
                    Err(KvError::WouldBlock) => {
                        if self.cfg.kv_preemption_enabled {
                            let chosen_ids: Vec<RequestId> =
                                chosen.iter().map(|item| item.request_id).collect();
                            let _ = self.preempt_one_victim_excluding(kv, &chosen_ids);
                        }
                    }
                    Err(err) => {
                        self.fail_request(id, map_kv_error(err), kv, now);
                    }
                }
            }
        }

        // 2) Prefill mit Restbudget und fairer Verteilung.
        if prefill_ids.is_empty() {
            prefill_budget = 0;
        } else if mixed && decode_tokens > 0 {
            let remaining = total_budget.saturating_sub(decode_tokens);
            prefill_budget = remaining * (self.cfg.prefill_share_when_decoding as usize) / 100;
            prefill_budget = prefill_budget
                .min(self.cfg.max_prefill_tokens_per_step)
                .min(self.caps.max_prefill_tokens_per_step);
        } else if mixed {
            let remaining = total_budget.saturating_sub(decode_tokens);
            prefill_budget = remaining
                .min(self.cfg.max_prefill_tokens_per_step)
                .min(self.caps.max_prefill_tokens_per_step);
        } else {
            prefill_budget = prefill_budget
                .min(self.cfg.max_prefill_tokens_per_step)
                .min(self.caps.max_prefill_tokens_per_step);
        }

        let shares = match lane {
            Some(Lane::Long) => self.pack(&prefill_ids, prefill_budget),
            Some(Lane::Short) => self.pack_whole(&prefill_ids),
            _ => Vec::new(),
        };
        let prefill_ids = if shares.is_empty() { prefill_ids } else { shares.iter().map(|s| s.0).collect() };
        let mut shares = shares.into_iter();
        let mut remaining_prefills = prefill_ids.len();
        for id in prefill_ids {
            if prefill_budget == 0 || chosen.len() >= max_items {
                break;
            }
            let fair = (prefill_budget / remaining_prefills.max(1)).max(1);
            remaining_prefills = remaining_prefills.saturating_sub(1);
            let available = shares.next().map_or(fair, |s| s.1).min(prefill_budget);

            let Some(req) = self.requests.get(&id) else {
                continue;
            };
            let Some(lease) = req.lease else {
                continue;
            };
            let (processed, prompt) = match &req.phase {
                RequestPhase::Prefill { processed } => (*processed, req.prompt.clone()),
                _ => continue,
            };
            // The state at this position is kept for other requests, so a pass ends there.
            let available = match kv.cut(&lease, &prompt, processed) {
                Some(end) if end > processed => available.min(end - processed),
                _ => available,
            };
            let remaining = prompt.len().saturating_sub(processed);
            let take = choose_prefill_len(
                processed,
                remaining,
                available,
                &self.caps.prefill_constraints,
            );
            if take == 0 {
                continue;
            }
            let emit_logits = processed + take == prompt.len();
            match kv.reserve(&lease, processed..processed + take) {
                Ok(reservation) => {
                    let count = take as u32;
                    chosen.push(PlannedItem {
                        request_id: id,
                        kind: StepKind::Prefill {
                            tokens: prompt,
                            start: processed,
                            count,
                            emit_logits,
                        },
                        kv: KvView {
                            lease,
                            start: processed,
                            len: take,
                        },
                        reservation,
                        expected: ExpectedKind::Prefill { count, emit_logits },
                    });
                    prefill_budget = prefill_budget.saturating_sub(take);
                }
                Err(KvError::WouldBlock) => {
                    if self.cfg.kv_preemption_enabled {
                        let chosen_ids: Vec<RequestId> =
                            chosen.iter().map(|item| item.request_id).collect();
                        let _ = self.preempt_one_victim_excluding(kv, &chosen_ids);
                    }
                }
                Err(err) => {
                    self.fail_request(id, map_kv_error(err), kv, now);
                }
            }
        }

        if chosen.is_empty() {
            return Ok(None);
        }

        let step_id = self.next_step_id;
        self.next_step_id += 1;
        self.steps_planned += 1;

        let mut items = Vec::with_capacity(chosen.len());
        let mut expectations = BTreeMap::new();
        let mut reservations = BTreeMap::new();
        let mut order = Vec::with_capacity(chosen.len());
        let mut requests = Vec::new();
        let mut planned_prefill_tokens = 0usize;
        let mut resumed_prefill_tokens = 0usize;
        let mut planned_decode_tokens = 0usize;
        let mut has_prefill = false;
        let mut has_decode = false;

        for planned in chosen {
            let item_id = self.next_item_id;
            self.next_item_id += 1;
            match planned.expected {
                ExpectedKind::Prefill { count, .. } => {
                    planned_prefill_tokens += count as usize;
                    // Attribute by admission, not by chunk offset (also nonzero on cold prompts).
                    if self.requests[&planned.request_id].cached_prefix_tokens > 0 {
                        resumed_prefill_tokens += count as usize;
                    }
                    has_prefill = true;
                }
                ExpectedKind::Decode => {
                    planned_decode_tokens += 1;
                    has_decode = true;
                }
            }
            expectations.insert(
                item_id,
                ExpectedItem {
                    request_id: planned.request_id,
                    kind: planned.expected,
                },
            );
            reservations.insert(item_id, planned.reservation);
            order.push(item_id);
            if !requests.contains(&planned.request_id) {
                requests.push(planned.request_id);
            }
            items.push(StepItem {
                item_id,
                request_id: planned.request_id,
                kind: planned.kind,
                kv: planned.kv,
            });
        }

        for id in &requests {
            if let Some(req) = self.requests.get_mut(id) {
                req.in_step = Some(step_id);
                req.last_served_step = step_id;
            }
        }
        self.last_planned_was_prefill = has_prefill && !has_decode;
        self.in_flight.push(InFlight {
            step_id,
            lane,
            expectations,
            reservations,
            order,
            requests,
            planned_prefill_tokens,
            resumed_prefill_tokens,
            planned_decode_tokens,
        });
        Ok(Some(StepPlan::new(step_id, items)))
    }

    /// A parked prefix was admitted but could not be loaded. No step may be open.
    pub fn reject_restore_capacity(&mut self, lease: KvLease, kv: &mut dyn KvPort,
                                    now: Timestamp) -> Result<(), SchedulerError> {
        if self.requests.get(&lease.request).is_some_and(|r| r.in_step.is_some()) || self.requests.get(&lease.request).and_then(|r| r.lease) != Some(lease) {
            return Err(SchedulerError::ProtocolViolation("invalid restore rejection"));
        }
        self.fail_request(lease.request, RequestError::KvCapacity { retryable: true }, kv, now);
        Ok(())
    }

    /// No graph work was submitted. Replan unaffected peers with their leases intact.
    pub fn reject_capacity(&mut self, step: StepId, id: RequestId, kv: &mut dyn KvPort,
                           now: Timestamp) -> Result<(), SchedulerError> {
        if !self.in_flight.iter().any(|f| f.step_id == step && f.requests.contains(&id)) {
            return Err(SchedulerError::ProtocolViolation("capacity rejection outside plan"));
        }
        self.abort_step(step, kv, now)?;
        self.fail_request(id, RequestError::KvCapacity { retryable: true }, kv, now);
        Ok(())
    }

    fn flight(&self, step: StepId) -> Option<&InFlight> {
        self.in_flight.iter().find(|f| f.step_id == step)
    }

    /// Takes the step out of flight.
    fn land(&mut self, step: StepId) -> Result<InFlight, SchedulerError> {
        match self.in_flight.iter().position(|f| f.step_id == step) {
            Some(i) => Ok(self.in_flight.remove(i)),
            None if self.in_flight.is_empty() => Err(SchedulerError::NoStepInFlight),
            None => Err(SchedulerError::StepMismatch { expected: self.in_flight_step(), found: step }),
        }
    }

    /// The oldest prompts that fit into a short pass as a whole.
    fn pack_whole(&self, ids: &[RequestId]) -> Vec<(RequestId, usize)> {
        let mut left = self.caps.max_short_tokens;
        let rest = |id: &RequestId| match &self.requests[id] {
            r @ RequestState { phase: RequestPhase::Prefill { processed }, .. } => r.prompt.len() - processed,
            _ => 0,
        };
        ids.iter().map(|id| (*id, rest(id))).take_while(|&(_, n)| {
            let fits = n <= left;
            left = left.saturating_sub(n.next_multiple_of(self.caps.prefill_constraints.alignment.max(1)));
            fits
        }).collect()
    }

    /// Rows per prompt for one pass of at most `rows` rows, see `plan_lane`. A piece that is not the last of its
    /// prompt ends on a multiple of the alignment, and every piece occupies whole multiples of it.
    fn pack(&self, ids: &[RequestId], rows: usize) -> Vec<(RequestId, usize)> {
        let step = self.caps.prefill_constraints.alignment.max(1);
        let rows = rows / step * step;
        let mut rest: Vec<(usize, u64, RequestId)> = ids
            .iter()
            .map(|id| {
                let r = &self.requests[id];
                let RequestPhase::Prefill { processed } = r.phase else { return (0, 0, *id) };
                (r.prompt.len() - processed, r.admitted_seq.unwrap_or(u64::MAX), *id)
            })
            .collect();
        let Some(first) = (0..rest.len()).min_by_key(|&i| (rest[i].1, rest[i].2)) else { return Vec::new() };
        let first = rest.remove(first);
        rest.sort_unstable();
        let whole = |n: usize| n.next_multiple_of(step);
        let others: usize = rest.iter().map(|r| whole(r.0)).sum();
        let half = (rows / 2).next_multiple_of(step).max(rows.saturating_sub(others));
        // Never leave a rest below one step: short pieces take another numeric path in some graphs.
        let piece = |n: usize, room: usize| if n > room && n - room < step && room > step { room - step } else { n.min(room) };
        let mut left = rows;
        let mut out = Vec::new();
        for (i, (n, _, id)) in std::iter::once(first).chain(rest).enumerate() {
            let n = piece(n, if i == 0 { half } else { left });
            if n == 0 { break; }
            out.push((id, n));
            left -= whole(n).min(left);
        }
        out
    }

    /// Verwirft einen geplanten, aber nicht ausgeführten Schritt.
    pub fn abort_step(
        &mut self,
        step_id: StepId,
        kv: &mut dyn KvPort,
        now: Timestamp,
    ) -> Result<(), SchedulerError> {
        let in_flight = self.land(step_id)?;
        for (_, reservation) in in_flight.reservations {
            let _ = kv.abort(reservation);
        }
        for id in in_flight.requests {
            let should_terminalize = match self.requests.get(&id) {
                Some(req) if matches!(req.phase, RequestPhase::Cancelling) => Some(
                    req.cancel_reason
                        .clone()
                        .unwrap_or(CancelReason::ClientCancelled),
                ),
                _ => None,
            };
            if let Some(reason) = should_terminalize {
                self.terminalize(id, TerminalState::Cancelled { reason }, kv, now);
            } else if let Some(req) = self.requests.get_mut(&id)
                && req.in_step == Some(step_id)
            {
                req.in_step = None;
            }
        }
        Ok(())
    }

    /// Verarbeitet das Ergebnis eines geplanten Schritts und der optionalen SampleBatch.
    ///
    /// `Err` bedeutet: Der Aufruf war strukturell nicht verwertbar (Protokoll- oder
    /// fataler Engine-Fehler) und der Scheduler wurde dabei in einen sauberen
    /// Terminal-/Faulted-Zustand gebracht. Normale Item-/Batch-Fehler liefern `Ok(())`
    /// und werden als Request-Events sichtbar.
    pub fn commit_step(
        &mut self,
        completion: StepCompletion,
        kv: &mut dyn KvPort,
        now: Timestamp,
    ) -> Result<(), SchedulerError> {
        let in_flight = self.land(completion.step_id)?;
        let StepCompletion {
            step_id,
            compute,
            sampling,
        } = completion;

        // Compute-Fehler auf Batch-Ebene.
        let compute_outcome = match compute {
            Ok(outcome) => outcome,
            Err(err) => {
                if err.kind == ExecuteErrorKind::Fatal {
                    self.fault_engine(
                        in_flight,
                        kv,
                        now,
                        RequestError::BackendFatal { detail: err.detail },
                    );
                    return Err(SchedulerError::EngineFaulted);
                }
                self.abort_reservations(in_flight.reservations, kv);
                let error = RequestError::ComputeBatch { detail: err.detail };
                for id in in_flight.requests {
                    self.fail_request(id, error.clone(), kv, now);
                }
                return Ok(());
            }
        };

        let compute_ns = compute_outcome.compute_ns;
        let sample_ns = match &sampling {
            Some(Ok(outcome)) => outcome.sample_ns,
            _ => 0,
        };

        // Struktur von Compute-Outcome gegen den Plan prüfen, bevor irgendetwas mutiert wird.
        let validate = validate_compute_outcome(&in_flight, &compute_outcome);
        let outcomes = match validate {
            Ok(outcomes) => outcomes,
            Err(detail) => {
                return self.protocol_fault(in_flight, kv, now, detail);
            }
        };
        let logits_ids: BTreeSet<ItemId> = outcomes
            .iter()
            .filter_map(|(item_id, result)| match result {
                ItemResult::PrefillDone {
                    logits: Some(_), ..
                } => Some(*item_id),
                ItemResult::DecodeDone { .. } => Some(*item_id),
                _ => None,
            })
            .collect();

        // Sampling-Struktur prüfen.
        let mut sample_entries: BTreeMap<ItemId, Result<SampleResult, SampleError>> =
            BTreeMap::new();
        let mut sampling_batch_error: Option<SampleError> = None;
        match (logits_ids.is_empty(), sampling) {
            (true, None) => {}
            (true, Some(_)) => {
                return self.protocol_fault(
                    in_flight,
                    kv,
                    now,
                    "sampling supplied without logits items",
                );
            }
            (false, None) => {
                return self.protocol_fault(in_flight, kv, now, "sampling missing");
            }
            (false, Some(Err(err))) => {
                sampling_batch_error = Some(err);
            }
            (false, Some(Ok(sample_outcome))) => {
                let validation = validate_sample_outcome(&logits_ids, &sample_outcome, step_id);
                match validation {
                    Ok(entries) => sample_entries = entries,
                    Err(detail) => {
                        return self.protocol_fault(in_flight, kv, now, detail);
                    }
                }
            }
        }

        // Ab hier ist die Struktur gültig; Ergebnisse anwenden.
        let order = in_flight.order.clone();
        let expectations = in_flight.expectations;
        let mut reservations = in_flight.reservations;
        for item_id in order {
            let Some(expected) = expectations.get(&item_id).copied() else {
                continue;
            };
            let Some(result) = outcomes.get(&item_id).cloned() else {
                continue;
            };
            let Some(reservation) = reservations.remove(&item_id) else {
                continue;
            };
            let request_id = expected.request_id;

            // Abbruch während des Schritts gewinnt gegen das Ergebnis.
            if let Some(reason) = self.cancelling_reason(request_id) {
                let _ = kv.abort(reservation);
                self.terminalize(request_id, TerminalState::Cancelled { reason }, kv, now);
                continue;
            }

            match result {
                ItemResult::Failed { error, kv_state: _ } => {
                    let _ = kv.abort(reservation);
                    self.fail_request(
                        request_id,
                        RequestError::ComputeItem {
                            kind: expected.kind.step_kind(),
                            detail: error,
                        },
                        kv,
                        now,
                    );
                }
                ItemResult::PrefillDone {
                    tokens_processed,
                    logits: _,
                } => {
                    let ExpectedKind::Prefill { count, emit_logits } = expected.kind else {
                        continue;
                    };
                    // Die Struktur wurde oben bereits gegen den Plan validiert.
                    debug_assert_eq!(tokens_processed, count);
                    if !emit_logits {
                        if let Err(err) = kv.commit(reservation) {
                            self.fail_request(request_id, map_kv_error(err), kv, now);
                            continue;
                        }
                        if let Some(req) = self.requests.get_mut(&request_id)
                            && let RequestPhase::Prefill { processed } = &mut req.phase
                        {
                            *processed += count as usize;
                            req.prefill_chunks += 1;
                            req.in_step = None;
                        }
                        continue;
                    }
                    // Sampling-Ergebnis für dieses Item.
                    let sample_result = if let Some(err) = &sampling_batch_error {
                        Err(RequestError::SamplerBatch {
                            detail: err.clone(),
                        })
                    } else if let Some(entry) = sample_entries.remove(&item_id) {
                        match entry {
                            Ok(result) => Ok(result),
                            Err(err) => Err(RequestError::SamplerItem { detail: err }),
                        }
                    } else {
                        let _ = kv.abort(reservation);
                        self.fail_request(
                            request_id,
                            RequestError::Internal {
                                detail: "sampling entry missing",
                            },
                            kv,
                            now,
                        );
                        continue;
                    };
                    let sample_result = match sample_result {
                        Ok(result) => result,
                        Err(error) => {
                            let _ = kv.abort(reservation);
                            self.fail_request(request_id, error, kv, now);
                            continue;
                        }
                    };
                    if let Err(err) = kv.commit(reservation) {
                        self.fail_request(request_id, map_kv_error(err), kv, now);
                        continue;
                    }
                    if let Some(req) = self.requests.get_mut(&request_id)
                        && let RequestPhase::Prefill { processed } = &mut req.phase
                    {
                        *processed += count as usize;
                        req.prefill_chunks += 1;
                        req.in_step = None;
                    }
                    self.apply_sampled_token(request_id, sample_result, kv, now);
                }
                ItemResult::DecodeDone { logits: _ } => {
                    let logits_ok = if let Some(err) = &sampling_batch_error {
                        Err(RequestError::SamplerBatch {
                            detail: err.clone(),
                        })
                    } else if let Some(entry) = sample_entries.remove(&item_id) {
                        match entry {
                            Ok(result) => Ok(result),
                            Err(err) => Err(RequestError::SamplerItem { detail: err }),
                        }
                    } else {
                        let _ = kv.abort(reservation);
                        self.fail_request(
                            request_id,
                            RequestError::Internal {
                                detail: "sampling entry missing",
                            },
                            kv,
                            now,
                        );
                        continue;
                    };
                    let sample_result = match logits_ok {
                        Ok(result) => result,
                        Err(error) => {
                            let _ = kv.abort(reservation);
                            self.fail_request(request_id, error, kv, now);
                            continue;
                        }
                    };
                    if let Err(err) = kv.commit(reservation) {
                        self.fail_request(request_id, map_kv_error(err), kv, now);
                        continue;
                    }
                    if let Some(req) = self.requests.get_mut(&request_id) {
                        req.decode_steps += 1;
                        req.in_step = None;
                    }
                    self.apply_sampled_token(request_id, sample_result, kv, now);
                }
            }
        }

        self.steps_committed += 1;
        self.push_observation(Observation::Step(StepObservation {
                step_id,
                item_count: in_flight.order.len(),
                request_ids: in_flight.requests,
                resumed_prefill_tokens: in_flight.resumed_prefill_tokens,
                prefill_tokens: in_flight.planned_prefill_tokens,
                decode_tokens: in_flight.planned_decode_tokens,
                verify_rows: 0,
                compute_ns,
                sample_ns,
                at: now,
            }));
        Ok(())
    }

    /// Baut aus einem Compute-Ergebnis die SampleBatch für alle Logits-Items.
    /// Validierungsfehler werden nicht als Zustandsänderung behandelt; der Treiber
    /// soll anschließend `commit_step` mit `sampling: None` aufrufen, damit der
    /// Protokollfehler sauber terminalisiert wird.
    pub fn build_sample_batch(
        &self,
        outcome: &StepOutcome,
    ) -> Result<Option<SampleBatch>, SchedulerError> {
        if self.in_flight.is_empty() {
            return Err(SchedulerError::NoStepInFlight);
        }
        let Some(in_flight) = self.flight(outcome.step_id) else {
            return Err(SchedulerError::ProtocolViolation(
                "compute outcome step mismatch",
            ));
        };
        if outcome.items.len() != in_flight.expectations.len() {
            return Err(SchedulerError::ProtocolViolation("item count mismatch"));
        }
        let mut seen = BTreeSet::new();
        let mut handles: BTreeMap<ItemId, LogitsHandle> = BTreeMap::new();
        for item in &outcome.items {
            if !seen.insert(item.item_id) {
                return Err(SchedulerError::ProtocolViolation("duplicate item id"));
            }
            let Some(expected) = in_flight.expectations.get(&item.item_id) else {
                return Err(SchedulerError::ProtocolViolation("unknown item id"));
            };
            match (expected.kind, &item.result) {
                (
                    ExpectedKind::Prefill { count, emit_logits },
                    ItemResult::PrefillDone {
                        tokens_processed,
                        logits,
                    },
                ) => {
                    if *tokens_processed != count || logits.is_some() != emit_logits {
                        return Err(SchedulerError::ProtocolViolation(
                            "prefill result does not match plan",
                        ));
                    }
                    if let Some(handle) = logits {
                        handles.insert(item.item_id, *handle);
                    }
                }
                (ExpectedKind::Decode, ItemResult::DecodeDone { logits }) => {
                    handles.insert(item.item_id, *logits);
                }
                (_, ItemResult::Failed { .. }) => {}
                _ => {
                    return Err(SchedulerError::ProtocolViolation(
                        "item result kind does not match plan",
                    ));
                }
            }
        }
        if seen.len() != in_flight.expectations.len() {
            return Err(SchedulerError::ProtocolViolation("missing item id"));
        }
        if handles.is_empty() {
            return Ok(None);
        }

        let mut items = Vec::new();
        for item_id in &in_flight.order {
            let Some(handle) = handles.get(item_id).copied() else {
                continue;
            };
            let Some(expected) = in_flight.expectations.get(item_id) else {
                continue;
            };
            let Some(req) = self.requests.get(&expected.request_id) else {
                return Err(SchedulerError::ProtocolViolation("request missing"));
            };
            let generated: Arc<[TokenId]> = req.generated.clone().into();
            items.push(SampleItem {
                item_id: *item_id,
                request_id: req.id,
                logits: handle,
                position: req.prompt.len() + req.generated.len(),
                params: req.sampling.clone(),
                stop: req.stop.clone(),
                history: TokenHistoryView {
                    prompt: req.prompt.clone(),
                    generated,
                },
                seed: req.seed,
                generated_index: req.generated.len() as u32,
            });
        }
        if items.is_empty() {
            return Ok(None);
        }
        Ok(Some(SampleBatch {
            step_id: in_flight.step_id,
            items,
        }))
    }

    /// Bequemer Treiber für einen Zyklus: planen, rechnen, samplen, committen.
    /// Gibt `Ok(None)` zurück, wenn aktuell kein Request planbar ist.
    pub fn run_step<E, S>(
        &mut self,
        kv: &mut dyn KvPort,
        executor: &mut E,
        sampler: &mut S,
        now: Timestamp,
    ) -> Result<Option<StepId>, SchedulerError>
    where
        E: StepExecutor + ?Sized,
        S: SamplerPort + ?Sized,
    {
        let Some(plan) = self.plan_step(kv, now)? else {
            return Ok(None);
        };
        let step_id = plan.step_id;
        let outcome_result = executor.execute(&plan);
        let (completion, handles) = match outcome_result {
            Err(err) => (
                StepCompletion {
                    step_id,
                    compute: Err(err),
                    sampling: None,
                },
                Vec::new(),
            ),
            Ok(outcome) => {
                let handles = collect_logits_handles(&outcome);
                let completion = match self.build_sample_batch(&outcome) {
                    Ok(None) => StepCompletion {
                        step_id,
                        compute: Ok(outcome),
                        sampling: None,
                    },
                    Ok(Some(batch)) => {
                        let sampling = sampler.sample(&batch);
                        StepCompletion {
                            step_id,
                            compute: Ok(outcome),
                            sampling: Some(sampling),
                        }
                    }
                    Err(_) => StepCompletion {
                        step_id,
                        compute: Ok(outcome),
                        sampling: None,
                    },
                };
                (completion, handles)
            }
        };
        let result = self.commit_step(completion, kv, now);
        for handle in handles {
            executor.release_logits(handle);
        }
        result?;
        Ok(Some(step_id))
    }

    /// Verarbeitet fällige KV-Ereignisse (`Offloaded`, `OffloadFailed`,
    /// `RestoreReady`, `RestoreFailed`). Unbekannte, verspätete, doppelte oder
    /// lease-fremde Ereignisse werden ignoriert. Gibt die vom KV-Port geholten
    /// Ereignisse zurück (für Adapter/Telemetrie/Tests).
    pub fn poll_kv_events(&mut self, kv: &mut dyn KvPort, now: Timestamp) -> Vec<KvEvent> {
        let events = kv.poll_events();
        for event in &events {
            self.handle_kv_event(*event, kv, now);
        }
        events
    }

    /// Fordert das Zurückholen aller ausgelagerten (`Suspended`) Requests an.
    /// `WouldBlock` lässt einen Request ausgelagert; andere Fehler folgen
    /// `kv_restore_failure_policy`. Die tatsächliche Rückkehr in Prefill/Decode
    /// geschieht erst mit `KvEvent::RestoreReady` über [`Self::poll_kv_events`].
    /// Gibt die Anzahl erfolgreich gestarteter Restore-Vorgänge zurück.
    pub fn restore_waiting(&mut self, kv: &mut dyn KvPort, now: Timestamp) -> usize {
        let mut ids: Vec<RequestId> = self
            .requests
            .values()
            .filter(|req| {
                matches!(
                    req.phase,
                    RequestPhase::WaitingKv {
                        reason: WaitReason::Suspended
                    }
                )
            })
            .map(|req| req.id)
            .collect();
        ids.sort_by_key(|id| {
            let req = &self.requests[id];
            (
                Reverse(req.priority),
                req.admitted_seq.unwrap_or(u64::MAX),
                *id,
            )
        });
        let mut started = 0usize;
        let mut evicted = false;
        for id in ids {
            let Some(lease) = self.requests.get(&id).and_then(|req| req.lease) else {
                continue;
            };
            match kv.restore(lease) {
                Ok(()) => {
                    if let Some(req) = self.requests.get_mut(&id)
                        && matches!(
                            req.phase,
                            RequestPhase::WaitingKv {
                                reason: WaitReason::Suspended
                            }
                        )
                    {
                        req.phase = RequestPhase::WaitingKv {
                            reason: WaitReason::RestoreInProgress,
                        };
                        started += 1;
                    }
                }
                Err(KvError::WouldBlock) => {
                    // Ein Restore kann am fehlenden Geräteplatz scheitern, während
                    // andere Requests belegte Slots halten. Dann genau ein Opfer
                    // (niedrigste Priorität) suspendieren; laufende Offloads werden
                    // nicht ein zweites Mal überlagert (kein Thrash im selben Aufruf).
                    if self.cfg.kv_preemption_enabled
                        && !evicted
                        && !self.requests.values().any(|req| {
                            matches!(
                                req.phase,
                                RequestPhase::WaitingKv {
                                    reason: WaitReason::OffloadInProgress
                                }
                            )
                        })
                    {
                        evicted = true;
                        let _ = self.preempt_one_victim(kv);
                    }
                }
                Err(error) => {
                    self.apply_restore_failure(id, error, kv, now);
                }
            }
        }
        started
    }

    /// Abbruch eines Requests. Idempotent; die erste Ursache gewinnt.
    pub fn cancel(
        &mut self,
        id: RequestId,
        reason: CancelReason,
        kv: &mut dyn KvPort,
        now: Timestamp,
    ) -> CancelAck {
        let Some(req) = self.requests.get(&id) else {
            if self.recent_terminal_set.contains(&id) {
                return CancelAck::AlreadyTerminal;
            }
            return CancelAck::NotKnown;
        };
        if req.is_terminal() {
            return CancelAck::AlreadyTerminal;
        }
        match req.phase {
            RequestPhase::Queued => {
                self.terminalize(id, TerminalState::Cancelled { reason }, kv, now);
                CancelAck::QueuedRemoved
            }
            RequestPhase::Cancelling => CancelAck::DeferredInStep,
            RequestPhase::Prefill { .. }
            | RequestPhase::Decode { .. }
            | RequestPhase::WaitingKv { .. } => {
                if req.in_step.is_some() {
                    if let Some(req) = self.requests.get_mut(&id) {
                        req.phase = RequestPhase::Cancelling;
                        req.cancel_reason = Some(reason);
                    }
                    CancelAck::DeferredInStep
                } else {
                    self.terminalize(id, TerminalState::Cancelled { reason }, kv, now);
                    CancelAck::CancelledNow
                }
            }
            RequestPhase::Terminal(_) => CancelAck::AlreadyTerminal,
        }
    }

    /// Stoppt die Annahme neuer Requests und bricht alle bestehenden ab.
    /// Requests, die mitten in einem Schritt stehen, werden beim Commit/Abort terminalisiert.
    pub fn shutdown(&mut self, reason: CancelReason, kv: &mut dyn KvPort, now: Timestamp) -> usize {
        self.shutting_down = true;
        let ids: Vec<RequestId> = self
            .requests
            .values()
            .filter(|req| !req.is_terminal())
            .map(|req| req.id)
            .collect();
        let mut affected = 0usize;
        for id in ids {
            let ack = self.cancel(id, reason.clone(), kv, now);
            if !matches!(ack, CancelAck::NotKnown | CancelAck::AlreadyTerminal) {
                affected += 1;
            }
        }
        affected
    }

    /// Holt alle fälligen Events. Terminale Requests werden nach dem Abholen ihres
    /// Terminalereignisses aus der Karte entfernt; ihre ID bleibt begrenzt als
    /// „bereits terminal“ gemerkt (idempotenter Cancel).
    pub fn drain_events(&mut self) -> Vec<RequestEvent> {
        let ids: Vec<RequestId> = self.requests.keys().copied().collect();
        let mut out = Vec::new();
        let mut remove = Vec::new();
        for id in ids {
            let (events, terminal_drained) = {
                let Some(req) = self.requests.get_mut(&id) else {
                    continue;
                };
                let events: Vec<RequestEvent> = req.pending.drain(..).collect();
                let terminal_drained =
                    matches!(req.phase, RequestPhase::Terminal(_)) && req.pending.is_empty();
                (events, terminal_drained)
            };
            out.extend(events);
            if terminal_drained {
                remove.push(id);
            }
        }
        for id in remove {
            self.requests.remove(&id);
            self.remember_terminal(id);
        }
        out
    }

    /// Stream observations without allocating a second queue in the server hot path.
    pub fn take_observations(&mut self) -> impl Iterator<Item = Observation> + '_ {
        self.observations.drain(..)
    }

    pub fn drain_observations(&mut self) -> Vec<Observation> {
        self.take_observations().collect()
    }

    /// Admission pressure without allocating per-request observations.
    pub fn outstanding(&self) -> usize {
        self.active_requests + self.queued.len()
    }

    pub fn snapshot(&self) -> SchedulerSnapshot {
        let requests: Vec<RequestSnapshot> = self.requests.values().map(|r| r.snapshot()).collect();
        let active_prefill = self
            .requests
            .values()
            .filter(|r| matches!(r.phase, RequestPhase::Prefill { .. }))
            .count();
        let active_decode = self
            .requests
            .values()
            .filter(|r| matches!(r.phase, RequestPhase::Decode { .. }))
            .count();
        let waiting_kv = self
            .requests
            .values()
            .filter(|r| matches!(r.phase, RequestPhase::WaitingKv { .. }))
            .count();
        SchedulerSnapshot {
            queued_requests: self.queued.len(),
            queued_prompt_tokens: self.queued_prompt_tokens,
            active_requests: self.active_requests,
            active_prefill,
            active_decode,
            waiting_kv,
            in_flight_step: self.in_flight_step(),
            engine_faulted: self.engine_faulted,
            shutting_down: self.shutting_down,
            next_request_id: self.next_request_id,
            next_step_id: self.next_step_id,
            steps_planned: self.steps_planned,
            steps_committed: self.steps_committed,
            cancellations: self.cancellations,
            errors: self.errors,
            requests,
        }
    }

    // ---- intern -----------------------------------------------------------------

    fn queued_client_count(&self, client: ClientId) -> usize {
        self.queued_by_client.get(&client).copied().unwrap_or(0)
    }

    fn active_client_count(&self, client: ClientId) -> usize {
        self.active_by_client.get(&client).copied().unwrap_or(0)
    }

    fn inc_queued_client(&mut self, client: ClientId) {
        *self.queued_by_client.entry(client).or_insert(0) += 1;
    }

    fn dec_queued_client(&mut self, client: ClientId) {
        if let Some(v) = self.queued_by_client.get_mut(&client) {
            *v = v.saturating_sub(1);
        }
        if self.queued_by_client.get(&client) == Some(&0) {
            self.queued_by_client.remove(&client);
        }
    }

    fn inc_active_client(&mut self, client: ClientId) {
        *self.active_by_client.entry(client).or_insert(0) += 1;
    }

    fn dec_active_client(&mut self, client: ClientId) {
        if let Some(v) = self.active_by_client.get_mut(&client) {
            *v = v.saturating_sub(1);
        }
        if self.active_by_client.get(&client) == Some(&0) {
            self.active_by_client.remove(&client);
        }
    }

    fn cancelling_reason(&self, id: RequestId) -> Option<CancelReason> {
        match self.requests.get(&id) {
            Some(req) if matches!(req.phase, RequestPhase::Cancelling) => Some(
                req.cancel_reason
                    .clone()
                    .unwrap_or(CancelReason::ClientCancelled),
            ),
            _ => None,
        }
    }

    /// Deterministische Victim-Auswahl bei KV-Druck im Admission: niedrigste
    /// Priorität zuerst, innerhalb gleicher Priorität der zuletzt aufgenommene
    /// Request. Laufende Schritte und bereits wartende Requests sind geschützt.
    fn select_preemption_victim_excluding(&self, excluded: &[RequestId]) -> Option<RequestId> {
        self.requests
            .values()
            .filter(|req| {
                !excluded.contains(&req.id)
                    && req.in_step.is_none()
                    && req.lease.is_some()
                    && matches!(
                        req.phase,
                        RequestPhase::Prefill { .. } | RequestPhase::Decode { .. }
                    )
            })
            .min_by_key(|req| {
                (
                    req.priority,
                    Reverse(req.admitted_seq.unwrap_or(0)),
                    Reverse(req.id),
                )
            })
            .map(|req| req.id)
    }

    fn preempt_one_victim(&mut self, kv: &mut dyn KvPort) -> bool {
        self.preempt_one_victim_excluding(kv, &[])
    }

    fn preempt_one_victim_excluding(
        &mut self,
        kv: &mut dyn KvPort,
        excluded: &[RequestId],
    ) -> bool {
        let Some(id) = self.select_preemption_victim_excluding(excluded) else {
            return false;
        };
        self.try_preempt(id, kv)
    }

    /// Versucht einen aktiven Request zu suspendieren. Bei synchronem
    /// `suspend`-Fehler bleibt der Request unverändert in seiner Phase
    /// (Offloadfehler fällt zurück).
    fn try_preempt(&mut self, id: RequestId, kv: &mut dyn KvPort) -> bool {
        if !self.cfg.kv_preemption_enabled {
            return false;
        }
        let (lease, phase) = match self.requests.get(&id) {
            Some(req) => {
                if req.in_step.is_some() {
                    return false;
                }
                if !matches!(
                    req.phase,
                    RequestPhase::Prefill { .. } | RequestPhase::Decode { .. }
                ) {
                    return false;
                }
                let Some(lease) = req.lease else {
                    return false;
                };
                (lease, req.phase.clone())
            }
            None => return false,
        };
        match kv.suspend(lease) {
            Ok(()) => {
                if let Some(req) = self.requests.get_mut(&id)
                    && matches!(
                        req.phase,
                        RequestPhase::Prefill { .. } | RequestPhase::Decode { .. }
                    )
                {
                    req.saved_phase = Some(phase);
                    req.phase = RequestPhase::WaitingKv {
                        reason: WaitReason::OffloadInProgress,
                    };
                }
                true
            }
            Err(_) => false,
        }
    }

    fn apply_restore_failure(
        &mut self,
        id: RequestId,
        error: KvError,
        kv: &mut dyn KvPort,
        now: Timestamp,
    ) {
        match self.cfg.kv_restore_failure_policy {
            RestoreFailurePolicy::FailRequest => {
                self.fail_request(id, RequestError::KvRestoreFailed { error }, kv, now);
            }
            RestoreFailurePolicy::KeepSuspended => {
                if let Some(req) = self.requests.get_mut(&id)
                    && matches!(req.phase, RequestPhase::WaitingKv { .. })
                {
                    req.phase = RequestPhase::WaitingKv {
                        reason: WaitReason::Suspended,
                    };
                }
            }
        }
    }

    fn handle_kv_event(&mut self, event: KvEvent, kv: &mut dyn KvPort, now: Timestamp) {
        match event {
            KvEvent::Offloaded { request } => {
                if let Some(req) = self.requests.get_mut(&request)
                    && matches!(
                        req.phase,
                        RequestPhase::WaitingKv {
                            reason: WaitReason::OffloadInProgress
                        }
                    )
                {
                    req.phase = RequestPhase::WaitingKv {
                        reason: WaitReason::Suspended,
                    };
                }
            }
            KvEvent::OffloadFailed { request, .. } => {
                let should_resume = self.requests.get(&request).is_some_and(|req| {
                    matches!(
                        req.phase,
                        RequestPhase::WaitingKv {
                            reason: WaitReason::OffloadInProgress
                        }
                    ) && req.saved_phase.is_some()
                });
                if should_resume
                    && let Some(req) = self.requests.get_mut(&request)
                    && let Some(phase) = req.saved_phase.take()
                {
                    req.phase = phase;
                }
            }
            KvEvent::RestoreReady { request, lease } => {
                let should_resume = self.requests.get(&request).is_some_and(|req| {
                    matches!(req.phase, RequestPhase::WaitingKv { .. })
                        && req.lease == Some(lease)
                        && req.saved_phase.is_some()
                });
                if should_resume
                    && let Some(req) = self.requests.get_mut(&request)
                    && let Some(phase) = req.saved_phase.take()
                {
                    req.phase = phase;
                }
            }
            KvEvent::RestoreFailed { request, error } => {
                let applies = self.requests.get(&request).is_some_and(|req| {
                    matches!(req.phase, RequestPhase::WaitingKv { .. }) && req.saved_phase.is_some()
                });
                if applies {
                    self.apply_restore_failure(request, error, kv, now);
                }
            }
        }
    }

    fn fail_request(
        &mut self,
        id: RequestId,
        error: RequestError,
        kv: &mut dyn KvPort,
        now: Timestamp,
    ) {
        let Some(req) = self.requests.get(&id) else {
            return;
        };
        if req.is_terminal() {
            return;
        }
        let terminal = if matches!(req.phase, RequestPhase::Cancelling) {
            TerminalState::Cancelled {
                reason: req
                    .cancel_reason
                    .clone()
                    .unwrap_or(CancelReason::ClientCancelled),
            }
        } else {
            TerminalState::Failed {
                error,
                partial: req.usage(),
            }
        };
        self.terminalize(id, terminal, kv, now);
    }

    fn terminalize(
        &mut self,
        id: RequestId,
        mut terminal: TerminalState,
        kv: &mut dyn KvPort,
        now: Timestamp,
    ) {
        let cap = self.cfg.max_pending_events_per_request;
        let data = {
            let Some(req) = self.requests.get_mut(&id) else {
                return;
            };
            if req.is_terminal() {
                return;
            }
            let was_queued = req.is_queued();
            let client = req.client;
            let prompt_len = req.prompt.len();
            let usage = req.usage();
            if let TerminalState::Failed { partial, .. } = &mut terminal {
                *partial = usage;
            }
            let event = match &terminal {
                TerminalState::Finished { reason } => RequestEvent::Finished {
                    request_id: id,
                    reason: reason.clone(),
                    usage,
                    at: now,
                },
                TerminalState::Cancelled { reason } => RequestEvent::Cancelled {
                    request_id: id,
                    reason: reason.clone(),
                    partial: usage,
                    at: now,
                },
                TerminalState::Failed { error, .. } => RequestEvent::Failed {
                    request_id: id,
                    error: error.clone(),
                    partial: usage,
                    at: now,
                },
            };
            // Terminalereignis hat Vorrang und passt immer; bei vollem Puffer
            // dürfen ältere (nicht zugestellte) Events verdrängt werden.
            while req.pending.len() >= cap {
                req.pending.pop_front();
            }
            req.pending.push_back(event);
            req.terminal_at = Some(now);
            req.phase = RequestPhase::Terminal(terminal.clone());
            req.in_step = None;
            req.saved_phase = None;
            let lease = req.lease.take();
            let obs = RequestObservation {
                request_id: id,
                client,
                priority: req.priority,
                submitted_at: req.submitted_at,
                admitted_at: req.admitted_at,
                first_token_at: req.first_token_at,
                terminal_at: now,
                usage,
                terminal,
                prefill_chunks: req.prefill_chunks,
                decode_steps: req.decode_steps,
            };
            (was_queued, client, prompt_len, lease, obs)
        };
        let (was_queued, client, prompt_len, lease, obs) = data;
        if was_queued {
            self.queued.retain(|x| *x != id);
            self.queued_prompt_tokens = self.queued_prompt_tokens.saturating_sub(prompt_len);
            self.dec_queued_client(client);
        } else {
            self.active_requests = self.active_requests.saturating_sub(1);
            self.dec_active_client(client);
        }
        if let Some(lease) = lease {
            kv.release(lease);
        }
        match obs.terminal {
            TerminalState::Cancelled { .. } => self.cancellations += 1,
            TerminalState::Failed { .. } => self.errors += 1,
            TerminalState::Finished { .. } => {}
        }
        self.push_observation(Observation::Request(obs));
    }

    pub(super) fn push_observation(&mut self, obs: Observation) {
        const OBSERVATION_CAP: usize = 4096;
        if self.observations.len() >= OBSERVATION_CAP {
            self.observations.pop_front();
        }
        self.observations.push_back(obs);
    }

    fn remember_terminal(&mut self, id: RequestId) {
        self.recent_terminal.push_back(id);
        self.recent_terminal_set.insert(id);
        while self.recent_terminal.len() > RECENT_TERMINAL_CAP {
            if let Some(old) = self.recent_terminal.pop_front() {
                self.recent_terminal_set.remove(&old);
            }
        }
    }

    fn abort_reservations(
        &mut self,
        reservations: BTreeMap<ItemId, KvReservation>,
        kv: &mut dyn KvPort,
    ) {
        for (_, reservation) in reservations {
            let _ = kv.abort(reservation);
        }
    }

    fn fault_engine(
        &mut self,
        in_flight: InFlight,
        kv: &mut dyn KvPort,
        now: Timestamp,
        plan_error: RequestError,
    ) {
        self.engine_faulted = true;
        self.abort_reservations(in_flight.reservations, kv);
        for other in std::mem::take(&mut self.in_flight) {
            self.abort_reservations(other.reservations, kv);
        }
        let plan_requests: BTreeSet<RequestId> = in_flight.requests.iter().copied().collect();
        for id in in_flight.requests {
            self.fail_request(id, plan_error.clone(), kv, now);
        }
        self.fail_other_requests(kv, now, &plan_requests, RequestError::EngineFaulted);
    }

    fn protocol_fault(
        &mut self,
        in_flight: InFlight,
        kv: &mut dyn KvPort,
        now: Timestamp,
        detail: &'static str,
    ) -> Result<(), SchedulerError> {
        self.fault_engine(
            in_flight,
            kv,
            now,
            RequestError::ProtocolViolation { detail },
        );
        Err(SchedulerError::ProtocolViolation(detail))
    }

    fn fail_other_requests(
        &mut self,
        kv: &mut dyn KvPort,
        now: Timestamp,
        skip: &BTreeSet<RequestId>,
        error: RequestError,
    ) {
        let ids: Vec<RequestId> = self
            .requests
            .values()
            .filter(|req| !req.is_terminal() && !skip.contains(&req.id))
            .map(|req| req.id)
            .collect();
        for id in ids {
            self.fail_request(id, error.clone(), kv, now);
        }
    }

    fn apply_sampled_token(
        &mut self,
        id: RequestId,
        sample_result: SampleResult,
        kv: &mut dyn KvPort,
        now: Timestamp,
    ) {
        let SampleResult::Token {
            token,
            logprob,
            disposition,
        } = sample_result;

        let (finish, emit_event) = {
            let Some(req) = self.requests.get_mut(&id) else {
                return;
            };
            if req.is_terminal() {
                return;
            }
            let generated_index = req.generated.len() as u32;
            match disposition {
                TokenDisposition::Stop { emit, .. } => {
                    if emit {
                        req.generated.push(token);
                        req.pending.push_back(RequestEvent::Token {
                            request_id: id,
                            token,
                            logprob,
                            generated_index,
                            at: now,
                        });
                        if req.first_token_at.is_none() {
                            req.first_token_at = Some(now);
                        }
                    }
                    (Some(FinishReason::Stop), emit)
                }
                TokenDisposition::Continue => {
                    req.generated.push(token);
                    req.pending.push_back(RequestEvent::Token {
                        request_id: id,
                        token,
                        logprob,
                        generated_index,
                        at: now,
                    });
                    if req.first_token_at.is_none() {
                        req.first_token_at = Some(now);
                    }
                    if req.generated.len() >= req.max_new_tokens {
                        (Some(FinishReason::Length), true)
                    } else {
                        req.phase = RequestPhase::Decode {
                            generated: req.generated.len(),
                        };
                        (None, true)
                    }
                }
            }
        };
        let _ = emit_event;
        if let Some(reason) = finish {
            self.terminalize(id, TerminalState::Finished { reason }, kv, now);
        }
    }
}

fn choose_prefill_len(
    _pos: usize,
    remaining: usize,
    budget: usize,
    constraints: &PrefillConstraints,
) -> usize {
    if remaining == 0 || budget == 0 {
        return 0;
    }
    let cap = remaining
        .min(budget)
        .min(constraints.max_tokens.max(1))
        .min(u32::MAX as usize);
    if cap == 0 {
        return 0;
    }
    // Der letzte Chunk darf die Tail-Länge haben und muss nicht ausgerichtet sein.
    if cap == remaining {
        return remaining;
    }
    let alignment = constraints.alignment.max(1);
    let aligned = if alignment == 1 {
        cap
    } else {
        cap - (cap % alignment)
    };
    if aligned == 0 || aligned < constraints.min_tokens {
        0
    } else {
        aligned
    }
}

fn map_kv_error(err: KvError) -> RequestError {
    match err {
        KvError::WouldBlock => RequestError::KvCapacity { retryable: true },
        KvError::Invalid => RequestError::Internal {
            detail: "kv invalid",
        },
        KvError::Corrupt => RequestError::KvCorrupted,
        KvError::Backend => RequestError::Internal {
            detail: "kv backend",
        },
    }
}

fn validate_compute_outcome(
    in_flight: &InFlight,
    outcome: &StepOutcome,
) -> Result<BTreeMap<ItemId, ItemResult>, &'static str> {
    if outcome.step_id != in_flight.step_id {
        return Err("compute outcome step mismatch");
    }
    if outcome.items.len() != in_flight.expectations.len() {
        return Err("item count mismatch");
    }
    let mut map = BTreeMap::new();
    for item in &outcome.items {
        let Some(expected) = in_flight.expectations.get(&item.item_id) else {
            return Err("unknown item id");
        };
        if map.contains_key(&item.item_id) {
            return Err("duplicate item id");
        }
        match (expected.kind, &item.result) {
            (
                ExpectedKind::Prefill { count, emit_logits },
                ItemResult::PrefillDone {
                    tokens_processed,
                    logits,
                },
            ) => {
                if *tokens_processed != count || logits.is_some() != emit_logits {
                    return Err("prefill result does not match plan");
                }
            }
            (ExpectedKind::Decode, ItemResult::DecodeDone { .. }) => {}
            (_, ItemResult::Failed { .. }) => {}
            _ => return Err("item result kind does not match plan"),
        }
        map.insert(item.item_id, item.result.clone());
    }
    if map.len() != in_flight.expectations.len() {
        return Err("missing item id");
    }
    Ok(map)
}

fn validate_sample_outcome(
    logits_ids: &BTreeSet<ItemId>,
    outcome: &SampleOutcome,
    step_id: StepId,
) -> Result<BTreeMap<ItemId, Result<SampleResult, SampleError>>, &'static str> {
    if outcome.step_id != step_id {
        return Err("sample outcome step mismatch");
    }
    if outcome.items.len() != logits_ids.len() {
        return Err("sample item count mismatch");
    }
    let mut map = BTreeMap::new();
    for entry in &outcome.items {
        if !logits_ids.contains(&entry.item_id) {
            return Err("unexpected sample item id");
        }
        if map.insert(entry.item_id, entry.result.clone()).is_some() {
            return Err("duplicate sample item id");
        }
    }
    if map.len() != logits_ids.len() {
        return Err("missing sample item id");
    }
    Ok(map)
}

fn collect_logits_handles(outcome: &StepOutcome) -> Vec<LogitsHandle> {
    let mut handles = Vec::new();
    for item in &outcome.items {
        match &item.result {
            ItemResult::PrefillDone {
                logits: Some(handle),
                ..
            } => handles.push(*handle),
            ItemResult::DecodeDone { logits } => handles.push(*logits),
            _ => {}
        }
    }
    handles
}

fn validate_config(
    cfg: &SchedulerConfig,
    limits: ModelLimits,
    caps: &EngineCaps,
) -> Result<(), ConfigError> {
    macro_rules! nonzero {
        ($field:ident) => {
            if cfg.$field == 0 {
                return Err(ConfigError::ZeroField(stringify!($field)));
            }
        };
    }
    nonzero!(max_active_requests);
    nonzero!(max_queued_requests);
    nonzero!(max_queued_prompt_tokens);
    nonzero!(max_tokens_per_step);
    nonzero!(max_decode_tokens_per_step);
    nonzero!(max_prefill_tokens_per_step);
    nonzero!(per_client_max_active);
    nonzero!(per_client_max_queued);
    if cfg.prefill_share_when_decoding > 100 {
        return Err(ConfigError::PrefillShareOutOfRange(
            cfg.prefill_share_when_decoding,
        ));
    }
    if cfg.max_pending_events_per_request < 2 {
        return Err(ConfigError::PendingEventsTooSmall(
            cfg.max_pending_events_per_request,
        ));
    }
    if limits.max_context_tokens == 0 {
        return Err(ConfigError::ModelContextZero);
    }
    if caps.api_version != API_VERSION {
        return Err(ConfigError::ApiVersionMismatch {
            expected: API_VERSION,
            found: caps.api_version,
        });
    }
    if caps.max_items_per_step == 0 {
        return Err(ConfigError::InvalidCaps("max_items_per_step"));
    }
    if caps.max_tokens_per_step == 0 {
        return Err(ConfigError::InvalidCaps("max_tokens_per_step"));
    }
    if caps.max_prefill_tokens_per_step == 0 {
        return Err(ConfigError::InvalidCaps("max_prefill_tokens_per_step"));
    }
    if caps.max_decode_tokens_per_step == 0 {
        return Err(ConfigError::InvalidCaps("max_decode_tokens_per_step"));
    }
    let pc = &caps.prefill_constraints;
    if pc.alignment == 0
        || pc.min_tokens == 0
        || pc.max_tokens == 0
        || pc.min_tokens > pc.max_tokens
    {
        return Err(ConfigError::PrefillConstraintsInvalid);
    }
    if caps.kv_layout == 0 {
        return Err(ConfigError::InvalidCaps("kv_layout"));
    }
    Ok(())
}
