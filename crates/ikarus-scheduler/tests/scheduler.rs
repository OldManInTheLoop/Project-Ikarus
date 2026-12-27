use ikarus_scheduler::*;

struct Rig {
    sched: Scheduler,
    kv: FakeKv,
    exec: FakeExecutor,
    sampler: FakeSampler,
    now: u64,
}

impl Rig {
    fn complete(&mut self, plan: &StepPlan) {
        let out = self.exec.execute(plan);
        let sampling = out.as_ref().ok().and_then(|o| self.sched.build_sample_batch(o).unwrap()).map(|b| self.sampler.sample(&b));
        self.sched.commit_step(StepCompletion { step_id: plan.step_id, compute: out, sampling }, &mut self.kv, 1).unwrap();
    }
    fn new(cfg: SchedulerConfig, caps: EngineCaps, kv_total: usize) -> Self {
        let sched = Scheduler::new(cfg, ModelLimits::default(), caps.clone()).unwrap();
        Self {
            sched,
            kv: FakeKv::new(kv_total),
            exec: FakeExecutor::new(caps),
            sampler: FakeSampler::new(),
            now: 10,
        }
    }

    fn tick(&mut self) -> Result<Option<StepId>, SchedulerError> {
        self.now += 1;
        self.sched.admit_ready(&mut self.kv, self.now)?;
        self.sched
            .run_step(&mut self.kv, &mut self.exec, &mut self.sampler, self.now)
    }

    fn submit(&mut self, req: NewRequest) -> Result<RequestId, SubmitError> {
        self.now += 1;
        self.sched.submit(req, self.now)
    }

    fn cancel(&mut self, id: RequestId, reason: CancelReason) -> CancelAck {
        self.now += 1;
        self.sched.cancel(id, reason, &mut self.kv, self.now)
    }

    fn admit(&mut self) -> Result<usize, SchedulerError> {
        self.now += 1;
        self.sched.admit_ready(&mut self.kv, self.now)
    }

    fn plan(&mut self) -> Result<Option<StepPlan>, SchedulerError> {
        self.now += 1;
        self.sched.plan_step(&mut self.kv, self.now)
    }

    fn poll_kv_events(&mut self) -> Vec<KvEvent> {
        self.now += 1;
        self.sched.poll_kv_events(&mut self.kv, self.now)
    }

    fn restore_waiting(&mut self) -> usize {
        self.now += 1;
        self.sched.restore_waiting(&mut self.kv, self.now)
    }

    fn pump(&mut self, max_steps: usize) -> (Vec<RequestEvent>, Vec<Observation>) {
        let mut events = Vec::new();
        let mut observations = Vec::new();
        for _ in 0..max_steps {
            let res = self.tick();
            events.extend(self.sched.drain_events());
            observations.extend(self.sched.drain_observations());
            match res {
                Ok(Some(_)) => continue,
                Ok(None) => break,
                Err(_) => break,
            }
        }
        (events, observations)
    }
}

fn short(prompt_len: usize, max_new: usize) -> NewRequest {
    let tokens: Vec<TokenId> = (0..prompt_len as u32).map(|i| i + 1).collect();
    NewRequest::new(1, tokens, max_new)
}

fn terminal_event(events: &[RequestEvent], id: RequestId) -> Option<&RequestEvent> {
    events
        .iter()
        .rev()
        .find(|e| e.request_id() == id && e.is_terminal())
}

fn tokens_for(events: &[RequestEvent], id: RequestId) -> Vec<TokenId> {
    events
        .iter()
        .filter_map(|e| match e {
            RequestEvent::Token {
                request_id, token, ..
            } if *request_id == id => Some(*token),
            _ => None,
        })
        .collect()
}

fn request_events(events: &[RequestEvent], id: RequestId) -> Vec<RequestEvent> {
    events
        .iter()
        .filter(|e| e.request_id() == id)
        .cloned()
        .collect()
}

fn assert_kv_clean(kv: &FakeKv, total: usize) {
    assert_eq!(kv.active_leases(), 0, "leases must be released");
    assert_eq!(
        kv.outstanding_reservations(),
        0,
        "reservations must be committed or aborted"
    );
    assert_eq!(kv.leaked_reservations(), 0, "no leaked reservations");
    assert_eq!(kv.free_tokens(), total, "all KV capacity returned");
    assert_eq!(kv.committed_tokens(), 0);
}

#[test]
fn normal_lifecycle_emits_ordered_events_and_releases_kv() {
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 128);
    let id = rig.submit(short(4, 3)).unwrap();
    let (events, observations) = rig.pump(20);

    let kinds: Vec<&str> = request_events(&events, id)
        .iter()
        .map(|e| match e {
            RequestEvent::Queued { .. } => "queued",
            RequestEvent::Admitted { .. } => "admitted",
            RequestEvent::Token { .. } => "token",
            RequestEvent::Finished { .. } => "finished",
            RequestEvent::Cancelled { .. } => "cancelled",
            RequestEvent::Failed { .. } => "failed",
        })
        .collect();
    assert_eq!(
        kinds,
        vec!["queued", "admitted", "token", "token", "token", "finished"]
    );
    assert_eq!(tokens_for(&events, id), vec![1000, 1001, 1002]);
    match terminal_event(&events, id).unwrap() {
        RequestEvent::Finished { reason, usage, .. } => {
            assert_eq!(*reason, FinishReason::Length);
            assert_eq!(usage.prompt_tokens, 4);
            assert_eq!(usage.cached_prompt_tokens, 0);
            assert_eq!(usage.generated_tokens, 3);
        }
        other => panic!("unexpected terminal {other:?}"),
    }

    let request_obs: Vec<&RequestObservation> = observations
        .iter()
        .filter_map(|o| match o {
            Observation::Request(r) => Some(r),
            _ => None,
        })
        .collect();
    assert_eq!(request_obs.len(), 1);
    let obs = request_obs[0];
    assert_eq!(obs.usage.generated_tokens, 3);
    assert!(obs.admitted_at.is_some());
    assert!(obs.first_token_at.is_some());
    assert!(obs.terminal_at > obs.submitted_at);
    assert!(obs.prefill_chunks >= 1);
    assert_eq!(obs.decode_steps, 2);

    let snapshot = rig.sched.snapshot();
    assert_eq!(snapshot.active_requests, 0);
    assert_eq!(snapshot.queued_requests, 0);
    assert_eq!(snapshot.steps_planned, 3);
    assert_eq!(snapshot.steps_committed, 3);
    assert_kv_clean(&rig.kv, 128);
    assert_eq!(rig.exec.released_logits.len(), 3);
    assert_eq!(rig.sampler.calls, 3);
    assert!(!rig.sched.has_pending_work());
}

#[test]
fn finish_stop_hidden_and_visible_token_accounting() {
    // Hidden stop at generated_index 0: no token event and no generated token usage.
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 64);
    let id = rig.submit(short(2, 10)).unwrap();
    rig.sampler.stop_hidden_at.insert(id, 0);
    let (events, _) = rig.pump(10);
    assert!(tokens_for(&events, id).is_empty());
    match terminal_event(&events, id).unwrap() {
        RequestEvent::Finished { reason, usage, .. } => {
            assert_eq!(*reason, FinishReason::Stop);
            assert_eq!(usage.generated_tokens, 0);
        }
        other => panic!("unexpected terminal {other:?}"),
    }
    assert_kv_clean(&rig.kv, 64);

    // Visible stop token is emitted and counted before Finished(Stop).
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 64);
    let id = rig.submit(short(2, 10)).unwrap();
    rig.sampler.stop_visible_at.insert(id, 1);
    let (events, _) = rig.pump(10);
    assert_eq!(tokens_for(&events, id), vec![1000, 1001]);
    match terminal_event(&events, id).unwrap() {
        RequestEvent::Finished { reason, usage, .. } => {
            assert_eq!(*reason, FinishReason::Stop);
            assert_eq!(usage.generated_tokens, 2);
        }
        other => panic!("unexpected terminal {other:?}"),
    }
    assert_kv_clean(&rig.kv, 64);
}

#[test]
fn sample_batch_contains_positions_history_and_params() {
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 64);
    let mut req = short(2, 2);
    req.seed = 77;
    let id = rig.submit(req).unwrap();
    rig.pump(10);
    assert_eq!(rig.sampler.batches.len(), 2);
    let first = &rig.sampler.batches[0].items;
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].request_id, id);
    assert_eq!(first[0].position, 2);
    assert_eq!(first[0].generated_index, 0);
    assert_eq!(first[0].seed, 77);
    assert!(first[0].history.generated.is_empty());
    assert_eq!(&*first[0].history.prompt, &[1u32, 2]);
    let second = &rig.sampler.batches[1].items;
    assert_eq!(second[0].position, 3);
    assert_eq!(second[0].generated_index, 1);
    assert_eq!(&*second[0].history.generated, &[1000u32]);
}

#[test]
fn chunked_prefill_interleaves_with_decode_and_respects_budgets() {
    let mut cfg = SchedulerConfig::default();
    cfg.max_tokens_per_step = 4;
    cfg.max_prefill_tokens_per_step = 4;
    cfg.max_decode_tokens_per_step = 4;
    cfg.prefill_share_when_decoding = 50;
    cfg.max_pending_events_per_request = 32;
    let mut caps = EngineCaps::default();
    caps.max_tokens_per_step = 4;
    caps.max_prefill_tokens_per_step = 4;
    caps.max_decode_tokens_per_step = 4;
    caps.max_items_per_step = 8;
    let mut rig = Rig::new(cfg, caps, 512);

    let a = rig.submit(short(2, 5)).unwrap();
    rig.admit().unwrap();
    let plan1 = rig.plan().unwrap().unwrap();
    assert_eq!(plan1.items.len(), 1);
    assert!(matches!(plan1.items[0].kind, StepKind::Prefill { .. }));
    let outcome = rig.exec.execute(&plan1).unwrap();
    let batch = rig.sched.build_sample_batch(&outcome).unwrap().unwrap();
    let sampled = rig.sampler.sample(&batch).unwrap();
    rig.sched
        .commit_step(
            StepCompletion {
                step_id: plan1.step_id,
                compute: Ok(outcome),
                sampling: Some(Ok(sampled)),
            },
            &mut rig.kv,
            rig.now + 1,
        )
        .unwrap();

    let b = rig.submit(short(10, 3)).unwrap();
    rig.admit().unwrap();
    // Nach A's Prefill ist A Decode, B Prefill. Nächster Schritt enthält beide.
    let (events, _) = rig.pump(80);
    assert!(
        rig.exec.plans.iter().any(|p| {
            p.items
                .iter()
                .any(|i| matches!(i.kind, StepKind::Prefill { .. }))
                && p.items
                    .iter()
                    .any(|i| matches!(i.kind, StepKind::Decode { .. }))
        }),
        "expected at least one mixed prefill/decode plan"
    );
    for plan in &rig.exec.plans {
        let tokens: usize = plan
            .items
            .iter()
            .map(|i| match i.kind {
                StepKind::Prefill { count, .. } => count as usize,
                StepKind::Decode { .. } => 1,
            })
            .sum();
        assert!(tokens <= 4, "step exceeded token budget: {tokens}");
        assert!(plan.items.len() <= 8);
    }
    assert!(matches!(
        terminal_event(&events, a),
        Some(RequestEvent::Finished {
            reason: FinishReason::Length,
            ..
        })
    ));
    assert!(matches!(
        terminal_event(&events, b),
        Some(RequestEvent::Finished {
            reason: FinishReason::Length,
            ..
        })
    ));
    assert_eq!(tokens_for(&events, a).len(), 5);
    assert_eq!(tokens_for(&events, b).len(), 3);
    assert_kv_clean(&rig.kv, 512);
}

#[test]
fn prefill_alignment_and_tail_chunk() {
    let mut cfg = SchedulerConfig::default();
    cfg.max_tokens_per_step = 10;
    cfg.max_prefill_tokens_per_step = 10;
    let mut caps = EngineCaps::default();
    caps.max_tokens_per_step = 10;
    caps.max_prefill_tokens_per_step = 10;
    caps.prefill_constraints = PrefillConstraints {
        alignment: 4,
        min_tokens: 4,
        max_tokens: 8,
    };
    let mut rig = Rig::new(cfg, caps, 64);
    let id = rig.submit(short(10, 1)).unwrap();
    rig.admit().unwrap();
    let p1 = rig.plan().unwrap().unwrap();
    assert_eq!(p1.items.len(), 1);
    match &p1.items[0].kind {
        StepKind::Prefill {
            start,
            count,
            emit_logits,
            ..
        } => {
            assert_eq!(*start, 0);
            assert_eq!(*count, 8);
            assert!(!*emit_logits);
        }
        other => panic!("unexpected {other:?}"),
    }
    let outcome = rig.exec.execute(&p1).unwrap();
    rig.sched
        .commit_step(
            StepCompletion {
                step_id: p1.step_id,
                compute: Ok(outcome),
                sampling: None,
            },
            &mut rig.kv,
            rig.now + 1,
        )
        .unwrap();
    let p2 = rig.plan().unwrap().unwrap();
    match &p2.items[0].kind {
        StepKind::Prefill {
            start,
            count,
            emit_logits,
            ..
        } => {
            assert_eq!(*start, 8);
            assert_eq!(*count, 2);
            assert!(*emit_logits);
        }
        other => panic!("unexpected {other:?}"),
    }
    let outcome = rig.exec.execute(&p2).unwrap();
    let batch = rig.sched.build_sample_batch(&outcome).unwrap().unwrap();
    let sampled = rig.sampler.sample(&batch).unwrap();
    rig.sched
        .commit_step(
            StepCompletion {
                step_id: p2.step_id,
                compute: Ok(outcome),
                sampling: Some(Ok(sampled)),
            },
            &mut rig.kv,
            rig.now + 2,
        )
        .unwrap();
    let events = rig.sched.drain_events();
    assert_eq!(tokens_for(&events, id), vec![1000]);
    assert!(matches!(
        terminal_event(&events, id),
        Some(RequestEvent::Finished { .. })
    ));
    assert_kv_clean(&rig.kv, 64);
}

#[test]
fn prefix_hit_always_leaves_one_prefill_token() {
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 64);
    let req = NewRequest::new(1, vec![5u32, 6, 7, 8], 1);
    rig.kv.set_prefix(&[5, 6, 7, 8], None, 4); // voller Treffer wird geklemmt
    let id = rig.submit(req).unwrap();
    rig.admit().unwrap();
    let snap = rig.sched.snapshot();
    let req_snap = snap.requests.iter().find(|r| r.request_id == id).unwrap();
    assert_eq!(req_snap.cached_prefix_tokens, 3);
    assert_eq!(req_snap.phase, RequestPhase::Prefill { processed: 3 });

    let plan = rig.plan().unwrap().unwrap();
    match &plan.items[0].kind {
        StepKind::Prefill {
            start,
            count,
            emit_logits,
            ..
        } => {
            assert_eq!(*start, 3);
            assert_eq!(*count, 1);
            assert!(*emit_logits);
        }
        other => panic!("unexpected {other:?}"),
    }
    rig.sched
        .abort_step(plan.step_id, &mut rig.kv, rig.now + 1)
        .unwrap();
    // Sauber weiterlaufen lassen.
    let (events, _) = rig.pump(10);
    match terminal_event(&events, id).unwrap() {
        RequestEvent::Finished { usage, .. } => {
            assert_eq!(usage.prompt_tokens, 4);
            assert_eq!(usage.cached_prompt_tokens, 3);
            assert_eq!(usage.generated_tokens, 1);
        }
        other => panic!("unexpected {other:?}"),
    }
    assert_kv_clean(&rig.kv, 64);
}

#[test]
fn request_validation_has_no_queue_side_effects() {
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 64);
    assert_eq!(
        rig.submit(NewRequest::new(1, Vec::<TokenId>::new(), 1)),
        Err(SubmitError::InvalidRequest(ValidationError::EmptyPrompt))
    );
    assert_eq!(
        rig.submit(short(2, 0)),
        Err(SubmitError::InvalidRequest(
            ValidationError::MaxNewTokensZero
        ))
    );
    let mut too_long = short(262_144, 1);
    too_long.tokens = vec![1u32; 262_144].into();
    assert!(matches!(
        rig.submit(too_long),
        Err(SubmitError::InvalidRequest(
            ValidationError::ContextExceeded { .. }
        ))
    ));
    let mut bad = short(2, 1);
    bad.sampling.temperature = f32::NAN;
    assert_eq!(
        rig.submit(bad),
        Err(SubmitError::InvalidRequest(
            ValidationError::InvalidSampling("temperature")
        ))
    );
    let mut bad = short(2, 1);
    bad.sampling.top_p = 0.0;
    assert_eq!(
        rig.submit(bad),
        Err(SubmitError::InvalidRequest(
            ValidationError::InvalidSampling("top_p")
        ))
    );
    let snap = rig.sched.snapshot();
    assert_eq!(snap.queued_requests, 0);
    assert_eq!(snap.next_request_id, 1);
}

#[test]
fn config_and_caps_validation() {
    let cfg = SchedulerConfig::default();
    let caps = EngineCaps::default();
    let limits = ModelLimits::default();

    let mut bad = cfg.clone();
    bad.max_active_requests = 0;
    assert_eq!(
        Scheduler::new(bad, limits, caps.clone()).err(),
        Some(ConfigError::ZeroField("max_active_requests"))
    );

    let mut bad = cfg.clone();
    bad.prefill_share_when_decoding = 101;
    assert_eq!(
        Scheduler::new(bad, limits, caps.clone()).err(),
        Some(ConfigError::PrefillShareOutOfRange(101))
    );

    let mut bad = cfg.clone();
    bad.max_pending_events_per_request = 1;
    assert_eq!(
        Scheduler::new(bad, limits, caps.clone()).err(),
        Some(ConfigError::PendingEventsTooSmall(1))
    );

    assert_eq!(
        Scheduler::new(
            cfg.clone(),
            ModelLimits {
                max_context_tokens: 0
            },
            caps.clone()
        )
        .err(),
        Some(ConfigError::ModelContextZero)
    );

    let mut c = caps.clone();
    c.api_version = API_VERSION + 1;
    assert!(matches!(
        Scheduler::new(cfg.clone(), limits, c).err(),
        Some(ConfigError::ApiVersionMismatch { .. })
    ));

    let mut c = caps.clone();
    c.prefill_constraints.min_tokens = 5;
    c.prefill_constraints.max_tokens = 4;
    assert_eq!(
        Scheduler::new(cfg.clone(), limits, c).err(),
        Some(ConfigError::PrefillConstraintsInvalid)
    );

    let mut c = caps;
    c.kv_layout = 0;
    assert_eq!(
        Scheduler::new(cfg, limits, c).err(),
        Some(ConfigError::InvalidCaps("kv_layout"))
    );
}

#[test]
fn queue_limits_and_per_client_quotas() {
    let mut cfg = SchedulerConfig::default();
    cfg.max_queued_requests = 2;
    cfg.max_queued_prompt_tokens = 10;
    cfg.per_client_max_queued = 2;
    let mut rig = Rig::new(cfg, EngineCaps::default(), 128);
    let mut a = short(2, 1);
    a.client = 1;
    let mut b = short(2, 1);
    b.client = 2;
    let mut c_req = short(2, 1);
    c_req.client = 3;
    assert!(rig.submit(a).is_ok());
    assert!(rig.submit(b).is_ok());
    assert_eq!(rig.submit(c_req), Err(SubmitError::QueueFull));
    assert_eq!(rig.sched.snapshot().queued_requests, 2);

    // Prompt-Token-Limit
    let mut cfg = SchedulerConfig::default();
    cfg.max_queued_requests = 10;
    cfg.max_queued_prompt_tokens = 3;
    cfg.per_client_max_queued = 10;
    let mut rig = Rig::new(cfg, EngineCaps::default(), 128);
    assert!(rig.submit(short(2, 1)).is_ok());
    assert_eq!(rig.submit(short(2, 1)), Err(SubmitError::QueueFull));

    // Per-Client-Queue-Limit
    let mut cfg = SchedulerConfig::default();
    cfg.max_queued_requests = 10;
    cfg.max_queued_prompt_tokens = 100;
    cfg.per_client_max_queued = 1;
    let mut rig = Rig::new(cfg, EngineCaps::default(), 128);
    assert!(rig.submit(short(2, 1)).is_ok());
    assert_eq!(
        rig.submit(short(2, 1)),
        Err(SubmitError::ClientQuotaExceeded)
    );
    let mut other = short(2, 1);
    other.client = 2;
    assert!(rig.submit(other).is_ok());

    // Per-Client-Active-Limit: zweiter Request desselben Clients bleibt in der Queue.
    let mut cfg = SchedulerConfig::default();
    cfg.per_client_max_active = 1;
    cfg.max_active_requests = 4;
    let mut rig = Rig::new(cfg, EngineCaps::default(), 128);
    let id1 = rig.submit(short(1, 2)).unwrap();
    let id2 = rig.submit(short(1, 2)).unwrap();
    assert_eq!(rig.admit().unwrap(), 1);
    let snap = rig.sched.snapshot();
    assert_eq!(snap.active_requests, 1);
    assert_eq!(snap.queued_requests, 1);
    assert_eq!(
        snap.requests
            .iter()
            .find(|r| r.request_id == id1)
            .unwrap()
            .phase,
        RequestPhase::Prefill { processed: 0 }
    );
    assert_eq!(
        snap.requests
            .iter()
            .find(|r| r.request_id == id2)
            .unwrap()
            .phase,
        RequestPhase::Queued
    );
    rig.cancel(id1, CancelReason::ClientCancelled);
    assert_eq!(rig.admit().unwrap(), 1);
    let snap = rig.sched.snapshot();
    assert_eq!(snap.queued_requests, 0);
    assert!(
        snap.requests
            .iter()
            .find(|r| r.request_id == id2)
            .unwrap()
            .phase
            != RequestPhase::Queued
    );
}

#[test]
fn cancel_queued_removed_and_idempotent() {
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 64);
    let id = rig.submit(short(2, 2)).unwrap();
    assert_eq!(
        rig.cancel(id, CancelReason::ClientCancelled),
        CancelAck::QueuedRemoved
    );
    assert_eq!(
        rig.cancel(id, CancelReason::ClientCancelled),
        CancelAck::AlreadyTerminal
    );
    let events = rig.sched.drain_events();
    let kinds: Vec<&str> = events
        .iter()
        .map(|e| match e {
            RequestEvent::Queued { .. } => "queued",
            RequestEvent::Cancelled { .. } => "cancelled",
            _ => "other",
        })
        .collect();
    assert_eq!(kinds, vec!["queued", "cancelled"]);
    assert_eq!(rig.sched.snapshot().queued_requests, 0);
    assert_eq!(rig.sched.snapshot().active_requests, 0);
    // Nach drain bleibt die ID begrenzt als terminal bekannt.
    assert_eq!(
        rig.cancel(id, CancelReason::ClientCancelled),
        CancelAck::AlreadyTerminal
    );
    assert_eq!(
        rig.cancel(999, CancelReason::ClientCancelled),
        CancelAck::NotKnown
    );
    assert_kv_clean(&rig.kv, 64);
}

#[test]
fn cancel_during_prefill_and_decode_releases_resources() {
    // Prefill zwischen zwei Chunks abbrechen.
    let mut cfg = SchedulerConfig::default();
    cfg.max_tokens_per_step = 2;
    cfg.max_prefill_tokens_per_step = 2;
    let mut caps = EngineCaps::default();
    caps.max_tokens_per_step = 2;
    caps.max_prefill_tokens_per_step = 2;
    let mut rig = Rig::new(cfg, caps, 64);
    let id = rig.submit(short(8, 2)).unwrap();
    rig.admit().unwrap();
    let plan = rig.plan().unwrap().unwrap();
    assert_eq!(plan.items.len(), 1);
    let outcome = rig.exec.execute(&plan).unwrap();
    rig.sched
        .commit_step(
            StepCompletion {
                step_id: plan.step_id,
                compute: Ok(outcome),
                sampling: None,
            },
            &mut rig.kv,
            rig.now + 1,
        )
        .unwrap();
    assert_eq!(
        rig.cancel(id, CancelReason::ClientCancelled),
        CancelAck::CancelledNow
    );
    let events = rig.sched.drain_events();
    assert!(tokens_for(&events, id).is_empty());
    assert!(matches!(
        terminal_event(&events, id),
        Some(RequestEvent::Cancelled { .. })
    ));
    assert!(rig.plan().unwrap().is_none());
    assert_kv_clean(&rig.kv, 64);

    // Decode nach einem Token abbrechen.
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 64);
    let id = rig.submit(short(2, 5)).unwrap();
    // Erster Tick Prefill -> Token 0; dann abbrechen.
    let _ = rig.tick().unwrap();
    assert_eq!(tokens_for(&rig.sched.drain_events(), id), vec![1000]);
    assert_eq!(
        rig.cancel(id, CancelReason::Timeout),
        CancelAck::CancelledNow
    );
    let events = rig.sched.drain_events();
    match terminal_event(&events, id).unwrap() {
        RequestEvent::Cancelled {
            reason, partial, ..
        } => {
            assert_eq!(*reason, CancelReason::Timeout);
            assert_eq!(partial.generated_tokens, 1);
        }
        other => panic!("unexpected {other:?}"),
    }
    assert_eq!(rig.sched.snapshot().active_requests, 0);
    assert_kv_clean(&rig.kv, 64);
}

#[test]
fn cancel_in_step_defers_and_discards_result() {
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 64);
    let id = rig.submit(short(2, 3)).unwrap();
    rig.admit().unwrap();
    let plan = rig.plan().unwrap().unwrap();
    let outcome = rig.exec.execute(&plan).unwrap();
    let handle = match &outcome.items[0].result {
        ItemResult::PrefillDone {
            logits: Some(h), ..
        } => *h,
        other => panic!("expected logits, got {other:?}"),
    };
    assert_eq!(
        rig.cancel(id, CancelReason::ClientDisconnect),
        CancelAck::DeferredInStep
    );
    assert_eq!(
        rig.cancel(id, CancelReason::ClientDisconnect),
        CancelAck::DeferredInStep
    );
    let snap = rig.sched.snapshot();
    assert_eq!(
        snap.requests
            .iter()
            .find(|r| r.request_id == id)
            .unwrap()
            .phase,
        RequestPhase::Cancelling
    );
    let batch = rig.sched.build_sample_batch(&outcome).unwrap().unwrap();
    let sampled = rig.sampler.sample(&batch).unwrap();
    rig.sched
        .commit_step(
            StepCompletion {
                step_id: plan.step_id,
                compute: Ok(outcome),
                sampling: Some(Ok(sampled)),
            },
            &mut rig.kv,
            rig.now + 1,
        )
        .unwrap();
    let events = rig.sched.drain_events();
    assert!(
        tokens_for(&events, id).is_empty(),
        "discarded step must not emit token"
    );
    match terminal_event(&events, id).unwrap() {
        RequestEvent::Cancelled {
            reason, partial, ..
        } => {
            assert_eq!(*reason, CancelReason::ClientDisconnect);
            assert_eq!(partial.generated_tokens, 0);
        }
        other => panic!("unexpected {other:?}"),
    }
    assert_kv_clean(&rig.kv, 64);
    rig.exec.release_logits(handle);
    assert_eq!(rig.exec.released_logits, vec![handle]);
}

#[test]
fn abort_step_frees_reservations_and_terminalizes_deferred_cancel() {
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 64);
    let id = rig.submit(short(4, 2)).unwrap();
    rig.admit().unwrap();
    let plan = rig.plan().unwrap().unwrap();
    assert_eq!(rig.kv.outstanding_reservations(), 1);
    assert!(rig.kv.free_tokens() < 64);
    rig.sched
        .abort_step(plan.step_id, &mut rig.kv, rig.now + 1)
        .unwrap();
    assert_eq!(rig.kv.outstanding_reservations(), 0);
    assert_eq!(rig.kv.free_tokens(), 64);
    assert_eq!(rig.kv.leaked_reservations(), 0);
    // Request bleibt aktiv und kann neu geplant werden.
    let snap = rig.sched.snapshot();
    assert_eq!(
        snap.requests
            .iter()
            .find(|r| r.request_id == id)
            .unwrap()
            .phase,
        RequestPhase::Prefill { processed: 0 }
    );
    assert!(
        rig.sched
            .abort_step(plan.step_id, &mut rig.kv, rig.now + 1)
            .is_err()
    );

    // Plan, Abbruch während in_step, dann abort_step: Terminalisierung folgt.
    let plan2 = rig.plan().unwrap().unwrap();
    assert_eq!(
        rig.cancel(id, CancelReason::Timeout),
        CancelAck::DeferredInStep
    );
    rig.sched
        .abort_step(plan2.step_id, &mut rig.kv, rig.now + 2)
        .unwrap();
    let events = rig.sched.drain_events();
    assert!(matches!(
        terminal_event(&events, id),
        Some(RequestEvent::Cancelled {
            reason: CancelReason::Timeout,
            ..
        })
    ));
    assert_kv_clean(&rig.kv, 64);
}

#[test]
fn shutdown_cancels_all_and_rejects_new_requests() {
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 64);
    let a = rig.submit(short(2, 2)).unwrap();
    let b = rig.submit(short(2, 2)).unwrap();
    rig.admit().unwrap(); // a aktiv, b queued
    let affected = rig
        .sched
        .shutdown(CancelReason::ServerShutdown, &mut rig.kv, rig.now + 1);
    assert_eq!(affected, 2);
    assert_eq!(
        rig.submit(short(2, 2)),
        Err(SubmitError::SchedulerShuttingDown)
    );
    let events = rig.sched.drain_events();
    assert!(matches!(
        terminal_event(&events, a),
        Some(RequestEvent::Cancelled {
            reason: CancelReason::ServerShutdown,
            ..
        })
    ));
    assert!(matches!(
        terminal_event(&events, b),
        Some(RequestEvent::Cancelled {
            reason: CancelReason::ServerShutdown,
            ..
        })
    ));
    assert_kv_clean(&rig.kv, 64);
    assert!(!rig.sched.has_pending_work());
}

#[test]
fn item_error_isolates_request_and_other_request_continues() {
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 128);
    let a = rig.submit(short(1, 3)).unwrap();
    let b = rig.submit(short(1, 3)).unwrap();
    rig.admit().unwrap();
    rig.exec.push_behavior(StepBehavior::FailItem {
        request: a,
        error: ItemError::Compute("boom"),
        kv_state: KvState::Poisoned,
    });
    let (events, _) = rig.pump(20);
    match terminal_event(&events, a).unwrap() {
        RequestEvent::Failed { error, .. } => match error {
            RequestError::ComputeItem { kind, detail } => {
                assert_eq!(*kind, StepItemKind::Prefill);
                assert_eq!(*detail, ItemError::Compute("boom"));
            }
            other => panic!("unexpected error {other:?}"),
        },
        other => panic!("unexpected terminal {other:?}"),
    }
    assert_eq!(tokens_for(&events, b).len(), 3);
    assert!(matches!(
        terminal_event(&events, b),
        Some(RequestEvent::Finished { .. })
    ));
    assert!(!rig.sched.is_engine_faulted());
    assert_eq!(rig.sched.snapshot().errors, 1);
    assert_kv_clean(&rig.kv, 128);
}

#[test]
fn batch_backend_error_fails_plan_only_and_engine_stays_usable() {
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 128);
    let a = rig.submit(short(1, 2)).unwrap();
    let b = rig.submit(short(1, 2)).unwrap();
    rig.admit().unwrap();
    rig.exec
        .push_behavior(StepBehavior::FailBatch(ExecuteError::backend("transient")));
    let first = rig.tick();
    assert!(matches!(first, Ok(Some(_))));
    let events = rig.sched.drain_events();
    for id in [a, b] {
        match terminal_event(&events, id).unwrap() {
            RequestEvent::Failed { error, .. } => {
                assert!(matches!(
                    error,
                    RequestError::ComputeBatch {
                        detail: "transient"
                    }
                ))
            }
            other => panic!("unexpected {other:?}"),
        }
    }
    assert!(!rig.sched.is_engine_faulted());
    assert_kv_clean(&rig.kv, 128);

    let c = rig.submit(short(1, 1)).unwrap();
    let (events, _) = rig.pump(10);
    assert!(matches!(
        terminal_event(&events, c),
        Some(RequestEvent::Finished { .. })
    ));
    assert_kv_clean(&rig.kv, 128);
}

#[test]
fn batch_fatal_error_faults_all_and_releases_everything() {
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 128);
    let a = rig.submit(short(1, 2)).unwrap();
    let b = rig.submit(short(2, 2)).unwrap();
    rig.admit().unwrap(); // nur a wird aktiv (max_active=8, aber Admission nimmt beide? default 8 -> beide)
    // b bleibt ggf. aktiv; wir planen a+b zusammen; fataler Fehler muss alle beenden.
    rig.exec
        .push_behavior(StepBehavior::FailBatch(ExecuteError::fatal("gpu dead")));
    let res = rig.tick();
    assert!(matches!(res, Err(SchedulerError::EngineFaulted)));
    assert!(rig.sched.is_engine_faulted());
    let events = rig.sched.drain_events();
    for id in [a, b] {
        match terminal_event(&events, id).unwrap() {
            RequestEvent::Failed { error, .. } => assert!(matches!(
                error,
                RequestError::BackendFatal { .. } | RequestError::EngineFaulted
            )),
            other => panic!("unexpected {other:?}"),
        }
    }
    assert_eq!(rig.submit(short(1, 1)), Err(SubmitError::EngineFaulted));
    assert!(rig.plan().is_err());
    assert_kv_clean(&rig.kv, 128);
    assert!(!rig.sched.has_pending_work());
}

#[test]
fn protocol_errors_fault_and_terminalize_all() {
    for behavior in [
        StepBehavior::WrongStepId,
        StepBehavior::DropFirstItem,
        StepBehavior::DuplicateFirstItem,
        StepBehavior::UnknownItem,
        StepBehavior::WrongTokenCount,
        StepBehavior::MissingLogits,
    ] {
        let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 64);
        let id = rig.submit(short(1, 2)).unwrap();
        rig.admit().unwrap();
        rig.exec.push_behavior(behavior.clone());
        let res = rig.tick();
        assert!(
            matches!(res, Err(SchedulerError::ProtocolViolation(_))),
            "behavior {behavior:?} gave {res:?}"
        );
        assert!(rig.sched.is_engine_faulted(), "behavior {behavior:?}");
        let events = rig.sched.drain_events();
        match terminal_event(&events, id).unwrap() {
            RequestEvent::Failed { error, .. } => assert!(matches!(
                error,
                RequestError::ProtocolViolation { .. } | RequestError::EngineFaulted
            )),
            other => panic!("unexpected {other:?}"),
        }
        assert_kv_clean(&rig.kv, 64);
    }

    // UnexpectedLogits braucht einen nicht-finalen Prefill-Chunk.
    let mut cfg = SchedulerConfig::default();
    cfg.max_tokens_per_step = 1;
    cfg.max_prefill_tokens_per_step = 1;
    let mut caps = EngineCaps::default();
    caps.max_tokens_per_step = 1;
    caps.max_prefill_tokens_per_step = 1;
    let mut rig = Rig::new(cfg, caps, 64);
    let id = rig.submit(short(2, 2)).unwrap();
    rig.admit().unwrap();
    rig.exec.push_behavior(StepBehavior::UnexpectedLogits);
    let res = rig.tick();
    assert!(matches!(res, Err(SchedulerError::ProtocolViolation(_))));
    let events = rig.sched.drain_events();
    assert!(matches!(
        terminal_event(&events, id),
        Some(RequestEvent::Failed { .. })
    ));
    assert_kv_clean(&rig.kv, 64);
}

#[test]
fn sampling_batch_item_failure_isolates_request() {
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 128);
    let a = rig.submit(short(1, 2)).unwrap();
    let b = rig.submit(short(1, 2)).unwrap();
    rig.admit().unwrap();
    rig.sampler.fail_items.insert(a);
    let (events, _) = rig.pump(20);
    match terminal_event(&events, a).unwrap() {
        RequestEvent::Failed { error, .. } => {
            assert!(matches!(error, RequestError::SamplerItem { .. }))
        }
        other => panic!("unexpected {other:?}"),
    }
    assert_eq!(tokens_for(&events, b).len(), 2);
    assert!(matches!(
        terminal_event(&events, b),
        Some(RequestEvent::Finished { .. })
    ));
    assert!(!rig.sched.is_engine_faulted());
    assert_kv_clean(&rig.kv, 128);
}

#[test]
fn sampling_protocol_errors_fault_engine() {
    for behavior in [
        SamplerBehavior::WrongStepId,
        SamplerBehavior::MissingFirst,
        SamplerBehavior::DuplicateFirst,
        SamplerBehavior::ExtraItem,
    ] {
        let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 64);
        let id = rig.submit(short(1, 2)).unwrap();
        rig.admit().unwrap();
        rig.sampler.behavior = behavior.clone();
        let res = rig.tick();
        assert!(
            matches!(res, Err(SchedulerError::ProtocolViolation(_))),
            "behavior {behavior:?} gave {res:?}"
        );
        assert!(rig.sched.is_engine_faulted());
        let events = rig.sched.drain_events();
        assert!(matches!(
            terminal_event(&events, id),
            Some(RequestEvent::Failed { .. })
        ));
        assert_kv_clean(&rig.kv, 64);
    }
}

#[test]
fn sampling_batch_error_fails_logits_requests_but_commits_chunk_progress() {
    let mut cfg = SchedulerConfig::default();
    cfg.max_tokens_per_step = 3;
    cfg.max_prefill_tokens_per_step = 3;
    let mut caps = EngineCaps::default();
    caps.max_tokens_per_step = 3;
    caps.max_prefill_tokens_per_step = 3;
    let mut rig = Rig::new(cfg, caps, 256);
    let a = rig.submit(short(1, 2)).unwrap();
    let b = rig.submit(short(1, 2)).unwrap();
    let c = rig.submit(short(3, 2)).unwrap();
    rig.admit().unwrap();
    rig.sampler.fail_batch = Some(SampleError::Backend("sampler batch broken"));
    let _ = rig.tick().unwrap();

    let events = rig.sched.drain_events();
    for id in [a, b] {
        match terminal_event(&events, id).unwrap() {
            RequestEvent::Failed { error, .. } => {
                assert!(matches!(error, RequestError::SamplerBatch { .. }))
            }
            other => panic!("unexpected {other:?}"),
        }
    }
    assert!(terminal_event(&events, c).is_none());
    let snap = rig.sched.snapshot();
    let c_snap = snap.requests.iter().find(|r| r.request_id == c).unwrap();
    assert_eq!(c_snap.phase, RequestPhase::Prefill { processed: 1 });
    assert!(!rig.sched.is_engine_faulted());

    rig.sampler.fail_batch = None;
    let (events, _) = rig.pump(20);
    assert!(matches!(
        terminal_event(&events, c),
        Some(RequestEvent::Finished { .. })
    ));
    assert_kv_clean(&rig.kv, 256);
    let _ = b;
}

#[test]
fn missing_sampling_or_sampling_without_logits_is_protocol_error() {
    // Prefill mit Logits, aber sampling None.
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 64);
    let id = rig.submit(short(2, 2)).unwrap();
    rig.admit().unwrap();
    let plan = rig.plan().unwrap().unwrap();
    let outcome = rig.exec.execute(&plan).unwrap();
    let res = rig.sched.commit_step(
        StepCompletion {
            step_id: plan.step_id,
            compute: Ok(outcome),
            sampling: None,
        },
        &mut rig.kv,
        rig.now + 1,
    );
    assert!(matches!(res, Err(SchedulerError::ProtocolViolation(_))));
    assert!(rig.sched.is_engine_faulted());
    let events = rig.sched.drain_events();
    assert!(terminal_event(&events, id).is_some());
    assert_kv_clean(&rig.kv, 64);

    // Nicht-finaler Prefill-Chunk, aber sampling Some(empty).
    let mut cfg = SchedulerConfig::default();
    cfg.max_tokens_per_step = 1;
    cfg.max_prefill_tokens_per_step = 1;
    let mut caps = EngineCaps::default();
    caps.max_tokens_per_step = 1;
    caps.max_prefill_tokens_per_step = 1;
    let mut rig = Rig::new(cfg, caps, 64);
    let id = rig.submit(short(2, 2)).unwrap();
    rig.admit().unwrap();
    let plan = rig.plan().unwrap().unwrap();
    let outcome = rig.exec.execute(&plan).unwrap();
    let empty = SampleOutcome {
        step_id: plan.step_id,
        items: Vec::new(),
        sample_ns: 0,
    };
    let res = rig.sched.commit_step(
        StepCompletion {
            step_id: plan.step_id,
            compute: Ok(outcome),
            sampling: Some(Ok(empty)),
        },
        &mut rig.kv,
        rig.now + 1,
    );
    assert!(matches!(
        res,
        Err(SchedulerError::ProtocolViolation(
            "sampling supplied without logits items"
        ))
    ));
    let events = rig.sched.drain_events();
    assert!(terminal_event(&events, id).is_some());
    assert_kv_clean(&rig.kv, 64);
}

#[test]
fn kv_would_block_at_lookup_or_admit_keeps_request_queued() {
    for phase in 0..2 {
        let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 64);
        let id = rig.submit(short(2, 1)).unwrap();
        if phase == 0 {
            rig.kv.push_lookup_error(KvError::WouldBlock);
        } else {
            rig.kv.push_admit_error(KvError::WouldBlock);
        }
        assert_eq!(rig.admit().unwrap(), 0);
        let snap = rig.sched.snapshot();
        assert_eq!(snap.queued_requests, 1);
        assert_eq!(
            snap.requests
                .iter()
                .find(|r| r.request_id == id)
                .unwrap()
                .phase,
            RequestPhase::Queued
        );
        assert!(terminal_event(&rig.sched.drain_events(), id).is_none());
        assert_eq!(rig.admit().unwrap(), 1);
        let (events, _) = rig.pump(10);
        assert!(matches!(
            terminal_event(&events, id),
            Some(RequestEvent::Finished { .. })
        ));
        assert_kv_clean(&rig.kv, 64);
    }
}

#[test]
fn kv_reserve_would_block_skips_request_and_other_request_is_served() {
    // Legacy-Verhalten ohne Präemption: WouldBlock lässt das Item aus, Request bleibt aktiv.
    let mut cfg = SchedulerConfig::default();
    cfg.kv_preemption_enabled = false;
    let mut rig = Rig::new(cfg, EngineCaps::default(), 64);
    let a = rig.submit(short(2, 1)).unwrap();
    let b = rig.submit(short(2, 1)).unwrap();
    rig.admit().unwrap();
    // Erster reserve()-Aufruf im Plan (A) blockiert normal; B wird stattdessen geplant.
    rig.kv.push_reserve_error(KvError::WouldBlock);
    let plan = rig.plan().unwrap().unwrap();
    assert_eq!(plan.items.len(), 1);
    assert_eq!(plan.items[0].request_id, b);
    // A bleibt aktiv und unversehrt.
    let snap = rig.sched.snapshot();
    let a_snap = snap.requests.iter().find(|r| r.request_id == a).unwrap();
    assert_eq!(a_snap.phase, RequestPhase::Prefill { processed: 0 });
    let outcome = rig.exec.execute(&plan).unwrap();
    let batch = rig.sched.build_sample_batch(&outcome).unwrap().unwrap();
    let sampled = rig.sampler.sample(&batch).unwrap();
    rig.sched
        .commit_step(
            StepCompletion {
                step_id: plan.step_id,
                compute: Ok(outcome),
                sampling: Some(Ok(sampled)),
            },
            &mut rig.kv,
            rig.now + 1,
        )
        .unwrap();
    let (events, _) = rig.pump(20);
    assert!(matches!(
        terminal_event(&events, a),
        Some(RequestEvent::Finished { .. })
    ));
    assert!(matches!(
        terminal_event(&events, b),
        Some(RequestEvent::Finished { .. })
    ));
    assert_kv_clean(&rig.kv, 64);
}

#[test]
fn kv_reserve_corrupt_fails_only_affected_request() {
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 64);
    let a = rig.submit(short(2, 1)).unwrap();
    let b = rig.submit(short(2, 1)).unwrap();
    rig.admit().unwrap();
    rig.kv.push_reserve_error(KvError::Corrupt);
    let plan = rig.plan().unwrap().unwrap();
    assert_eq!(plan.items.len(), 1);
    assert_eq!(plan.items[0].request_id, b);
    let events = rig.sched.drain_events();
    match terminal_event(&events, a).unwrap() {
        RequestEvent::Failed { error, .. } => {
            assert_eq!(*error, RequestError::KvCorrupted)
        }
        other => panic!("unexpected {other:?}"),
    }
    let outcome = rig.exec.execute(&plan).unwrap();
    let batch = rig.sched.build_sample_batch(&outcome).unwrap().unwrap();
    let sampled = rig.sampler.sample(&batch).unwrap();
    rig.sched
        .commit_step(
            StepCompletion {
                step_id: plan.step_id,
                compute: Ok(outcome),
                sampling: Some(Ok(sampled)),
            },
            &mut rig.kv,
            rig.now + 1,
        )
        .unwrap();
    let (events, _) = rig.pump(10);
    assert!(matches!(
        terminal_event(&events, b),
        Some(RequestEvent::Finished { .. })
    ));
    assert!(!rig.sched.is_engine_faulted());
    assert_kv_clean(&rig.kv, 64);
}

#[test]
fn kv_reservation_uses_plan_range_and_abort_frees_capacity() {
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 10);
    let _id = rig.submit(short(4, 1)).unwrap();
    rig.admit().unwrap();
    let plan = rig.plan().unwrap().unwrap();
    assert_eq!(plan.items.len(), 1);
    assert_eq!(plan.items[0].kv.start, 0);
    assert_eq!(plan.items[0].kv.len, 4);
    assert_eq!(rig.kv.free_tokens(), 6);
    assert_eq!(rig.kv.outstanding_reservations(), 1);
    rig.sched
        .abort_step(plan.step_id, &mut rig.kv, rig.now + 1)
        .unwrap();
    assert_eq!(rig.kv.free_tokens(), 10);
    assert_eq!(rig.kv.outstanding_reservations(), 0);
    assert_eq!(rig.kv.leaked_reservations(), 0);
}

#[test]
fn output_backpressure_pauses_request_until_events_are_drained() {
    let mut cfg = SchedulerConfig::default();
    cfg.max_pending_events_per_request = 4;
    let mut rig = Rig::new(cfg, EngineCaps::default(), 64);
    let id = rig.submit(short(1, 5)).unwrap();
    rig.admit().unwrap();
    // Schritt 1: Prefill final -> Token 0. Puffer: Queued, Admitted, Token = 3.
    assert!(rig.tick().unwrap().is_some());
    let snap = rig.sched.snapshot();
    let s = snap.requests.iter().find(|r| r.request_id == id).unwrap();
    assert_eq!(s.phase, RequestPhase::Decode { generated: 1 });
    assert_eq!(s.pending_events, 3);
    // Planung ist jetzt blockiert (3 + 2 > 4).
    assert!(rig.plan().unwrap().is_none());
    let events = rig.sched.drain_events();
    assert_eq!(tokens_for(&events, id), vec![1000]);
    // Nach Drain geht es weiter.
    let (events, _) = rig.pump(30);
    assert_eq!(tokens_for(&events, id), vec![1001, 1002, 1003, 1004]);
    assert!(matches!(
        terminal_event(&events, id),
        Some(RequestEvent::Finished {
            reason: FinishReason::Length,
            ..
        })
    ));
    assert_kv_clean(&rig.kv, 64);
}

#[test]
fn cancel_terminal_event_fits_bounded_buffer() {
    let mut cfg = SchedulerConfig::default();
    cfg.max_pending_events_per_request = 2;
    let mut rig = Rig::new(cfg, EngineCaps::default(), 64);
    let id = rig.submit(short(2, 2)).unwrap();
    rig.admit().unwrap();
    // Puffer ist mit Queued + Admitted voll (2). Terminalereignis muss trotzdem passen.
    assert_eq!(
        rig.cancel(id, CancelReason::ClientCancelled),
        CancelAck::CancelledNow
    );
    let events = rig.sched.drain_events();
    assert!(events.len() <= 2);
    assert!(matches!(
        terminal_event(&events, id),
        Some(RequestEvent::Cancelled { .. })
    ));
    assert_eq!(events.iter().filter(|e| e.is_terminal()).count(), 1);
    assert_kv_clean(&rig.kv, 64);
}

#[test]
fn decode_budget_rotates_between_two_clients() {
    let mut cfg = SchedulerConfig::default();
    cfg.max_tokens_per_step = 2;
    cfg.max_decode_tokens_per_step = 1;
    cfg.max_prefill_tokens_per_step = 2;
    cfg.max_pending_events_per_request = 32;
    let mut caps = EngineCaps::default();
    caps.max_tokens_per_step = 2;
    caps.max_decode_tokens_per_step = 1;
    caps.max_prefill_tokens_per_step = 2;
    let mut rig = Rig::new(cfg, caps, 128);
    let mut ra = short(1, 3);
    ra.client = 1;
    let mut rb = short(1, 3);
    rb.client = 2;
    let a = rig.submit(ra).unwrap();
    let b = rig.submit(rb).unwrap();
    rig.admit().unwrap();
    // Schritt 1: zwei Prefills -> beide Decode.
    let p1 = rig.plan().unwrap().unwrap();
    assert_eq!(p1.items.len(), 2);
    let out = rig.exec.execute(&p1).unwrap();
    let batch = rig.sched.build_sample_batch(&out).unwrap().unwrap();
    let sampled = rig.sampler.sample(&batch).unwrap();
    rig.sched
        .commit_step(
            StepCompletion {
                step_id: p1.step_id,
                compute: Ok(out),
                sampling: Some(Ok(sampled)),
            },
            &mut rig.kv,
            rig.now + 1,
        )
        .unwrap();
    let p2 = rig.plan().unwrap().unwrap();
    assert_eq!(p2.items.len(), 1);
    assert!(matches!(p2.items[0].kind, StepKind::Decode { .. }));
    let first = p2.items[0].request_id;
    let out = rig.exec.execute(&p2).unwrap();
    let batch = rig.sched.build_sample_batch(&out).unwrap().unwrap();
    let sampled = rig.sampler.sample(&batch).unwrap();
    rig.sched
        .commit_step(
            StepCompletion {
                step_id: p2.step_id,
                compute: Ok(out),
                sampling: Some(Ok(sampled)),
            },
            &mut rig.kv,
            rig.now + 2,
        )
        .unwrap();
    let p3 = rig.plan().unwrap().unwrap();
    assert_eq!(p3.items.len(), 1);
    assert_eq!(p3.items[0].request_id, if first == a { b } else { a });
    rig.sched
        .abort_step(p3.step_id, &mut rig.kv, rig.now + 3)
        .unwrap();
    // Beide beenden sauber.
    let (events, _) = rig.pump(20);
    assert!(matches!(
        terminal_event(&events, a),
        Some(RequestEvent::Finished { .. })
    ));
    assert!(matches!(
        terminal_event(&events, b),
        Some(RequestEvent::Finished { .. })
    ));
    assert_eq!(tokens_for(&events, a).len(), 3);
    assert_eq!(tokens_for(&events, b).len(), 3);
    assert_kv_clean(&rig.kv, 128);
}

#[test]
fn non_mixed_batch_alternates_prefill_and_decode() {
    let mut cfg = SchedulerConfig::default();
    cfg.max_tokens_per_step = 4;
    cfg.max_prefill_tokens_per_step = 4;
    cfg.max_decode_tokens_per_step = 4;
    cfg.max_pending_events_per_request = 32;
    let mut caps = EngineCaps::default();
    caps.supports_mixed_batch = false;
    caps.max_tokens_per_step = 4;
    caps.max_prefill_tokens_per_step = 4;
    caps.max_decode_tokens_per_step = 4;
    let mut rig = Rig::new(cfg, caps, 256);
    let a = rig.submit(short(1, 4)).unwrap();
    let b = rig.submit(short(6, 1)).unwrap();
    rig.admit().unwrap();
    let (events, _) = rig.pump(100);
    assert!(matches!(
        terminal_event(&events, a),
        Some(RequestEvent::Finished { .. })
    ));
    assert!(matches!(
        terminal_event(&events, b),
        Some(RequestEvent::Finished { .. })
    ));
    // Sobald beide Arten vorhanden sind, müssen die Pläne die Art wechseln.
    let mut last_kind: Option<StepItemKind> = None;
    let mut saw_switch = false;
    for plan in &rig.exec.plans {
        let has_prefill = plan
            .items
            .iter()
            .any(|i| matches!(i.kind, StepKind::Prefill { .. }));
        let has_decode = plan
            .items
            .iter()
            .any(|i| matches!(i.kind, StepKind::Decode { .. }));
        assert!(!(has_prefill && has_decode), "mixed batch not allowed");
        let kind = if has_prefill {
            Some(StepItemKind::Prefill)
        } else if has_decode {
            Some(StepItemKind::Decode)
        } else {
            None
        };
        if let (Some(prev), Some(cur)) = (last_kind, kind) {
            if prev != cur {
                saw_switch = true;
            }
        }
        last_kind = kind;
    }
    assert!(saw_switch);
    assert_eq!(tokens_for(&events, a).len(), 4);
    assert_eq!(tokens_for(&events, b).len(), 1);
    assert_kv_clean(&rig.kv, 256);
}

#[test]
fn same_script_is_deterministic_and_batch_order_independent() {
    fn run(
        reverse: bool,
    ) -> (
        Vec<RequestEvent>,
        Vec<Observation>,
        Vec<StepPlan>,
        Vec<SampleBatch>,
    ) {
        let mut cfg = SchedulerConfig::default();
        cfg.max_tokens_per_step = 4;
        cfg.max_prefill_tokens_per_step = 4;
        cfg.max_decode_tokens_per_step = 2;
        cfg.prefill_share_when_decoding = 50;
        cfg.max_pending_events_per_request = 32;
        let mut caps = EngineCaps::default();
        caps.max_tokens_per_step = 4;
        caps.max_prefill_tokens_per_step = 4;
        caps.max_decode_tokens_per_step = 2;
        let mut rig = Rig::new(cfg, caps, 256);
        rig.sampler.reverse_items = reverse;
        let mut r1 = short(3, 4);
        r1.client = 1;
        let mut r2 = short(7, 3);
        r2.client = 2;
        let id1 = rig.submit(r1).unwrap();
        let id2 = rig.submit(r2).unwrap();
        let mut events = Vec::new();
        let mut observations = Vec::new();
        for _ in 0..50 {
            if rig.now == 17 {
                assert_eq!(
                    rig.cancel(id2, CancelReason::Timeout),
                    CancelAck::CancelledNow
                );
            }
            let res = rig.tick().unwrap();
            events.extend(rig.sched.drain_events());
            observations.extend(rig.sched.drain_observations());
            if res.is_none() && !rig.sched.has_pending_work() {
                break;
            }
        }
        assert!(
            events
                .iter()
                .any(|e| e.request_id() == id1 && e.is_terminal())
        );
        (
            events,
            observations,
            rig.exec.plans.clone(),
            rig.sampler.batches.clone(),
        )
    }
    let run_a = run(false);
    let run_b = run(false);
    assert_eq!(run_a.0, run_b.0);
    assert_eq!(run_a.1, run_b.1);
    assert_eq!(run_a.2, run_b.2);
    let run_rev = run(true);
    // Andere Batch-Reihenfolge darf Token/Fertigstellung je Request nicht ändern.
    assert_eq!(run_a.0, run_rev.0);
    assert_eq!(run_a.1, run_rev.1);
}

#[test]
fn scheduler_has_no_external_inputs_and_starts_clean() {
    let rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 64);
    let snap = rig.sched.snapshot();
    assert_eq!(snap.queued_requests, 0);
    assert_eq!(snap.active_requests, 0);
    assert!(!snap.engine_faulted);
    assert!(!snap.shutting_down);
    assert_eq!(snap.in_flight_step, None);
    assert!(snap.requests.is_empty());
}

#[test]
fn decode_budget_batches_multiple_requests_in_one_step() {
    let mut cfg = SchedulerConfig::default();
    cfg.max_tokens_per_step = 3;
    cfg.max_decode_tokens_per_step = 3;
    cfg.max_prefill_tokens_per_step = 3;
    cfg.max_pending_events_per_request = 32;
    let mut caps = EngineCaps::default();
    caps.max_tokens_per_step = 3;
    caps.max_decode_tokens_per_step = 3;
    caps.max_prefill_tokens_per_step = 3;
    caps.max_items_per_step = 8;
    let mut rig = Rig::new(cfg, caps, 128);
    let mut ids = Vec::new();
    for client in 1..=3 {
        let mut req = short(1, 2);
        req.client = client;
        ids.push(rig.submit(req).unwrap());
    }
    rig.admit().unwrap();
    let p1 = rig.plan().unwrap().unwrap();
    assert_eq!(p1.items.len(), 3);
    let out = rig.exec.execute(&p1).unwrap();
    let batch = rig.sched.build_sample_batch(&out).unwrap().unwrap();
    let sampled = rig.sampler.sample(&batch).unwrap();
    rig.sched
        .commit_step(
            StepCompletion {
                step_id: p1.step_id,
                compute: Ok(out),
                sampling: Some(Ok(sampled)),
            },
            &mut rig.kv,
            rig.now + 1,
        )
        .unwrap();
    let p2 = rig.plan().unwrap().unwrap();
    assert_eq!(
        p2.items.len(),
        3,
        "all three decode items must fit in one step"
    );
    assert!(
        p2.items
            .iter()
            .all(|i| matches!(i.kind, StepKind::Decode { .. }))
    );
    rig.sched
        .abort_step(p2.step_id, &mut rig.kv, rig.now + 2)
        .unwrap();
    let (events, _) = rig.pump(20);
    for id in ids {
        assert_eq!(tokens_for(&events, id).len(), 2);
        assert!(matches!(
            terminal_event(&events, id),
            Some(RequestEvent::Finished { .. })
        ));
    }
    assert_kv_clean(&rig.kv, 128);
}

#[test]
fn step_request_can_be_inspected_after_many_small_requests() {
    // Viele kleine Requests dürfen die Request-Tabelle nach Terminal+Drain nicht wachsen lassen.
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 2048);
    for i in 0..20 {
        let mut req = short(2, 1);
        req.client = (i % 4) + 1;
        let id = rig.submit(req).unwrap();
        let (events, _) = rig.pump(10);
        assert!(terminal_event(&events, id).is_some());
    }
    let snap = rig.sched.snapshot();
    assert!(
        snap.requests.is_empty(),
        "terminal requests must be reaped after drain"
    );
    assert_eq!(snap.queued_requests, 0);
    assert_eq!(snap.active_requests, 0);
    assert_kv_clean(&rig.kv, 2048);
}

#[test]
fn kv_pressure_preempts_through_offload_and_restores_at_saved_position() {
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 8);
    let id = rig.submit(short(2, 3)).unwrap();
    rig.admit().unwrap();
    let p1 = rig.plan().unwrap().unwrap();
    let out = rig.exec.execute(&p1).unwrap();
    let batch = rig.sched.build_sample_batch(&out).unwrap().unwrap();
    let sampled = rig.sampler.sample(&batch).unwrap();
    rig.sched
        .commit_step(
            StepCompletion {
                step_id: p1.step_id,
                compute: Ok(out),
                sampling: Some(Ok(sampled)),
            },
            &mut rig.kv,
            rig.now + 1,
        )
        .unwrap();
    let events = rig.sched.drain_events();
    assert_eq!(tokens_for(&events, id), vec![1000]);
    let lease = rig.kv.lease_of(id).unwrap();

    // Reservierung für den Decode-Schritt blockiert -> Präemption/Suspend.
    rig.kv.push_reserve_error(KvError::WouldBlock);
    assert!(rig.plan().unwrap().is_none());
    let snap = rig.sched.snapshot();
    let req = snap.requests.iter().find(|r| r.request_id == id).unwrap();
    assert_eq!(
        req.phase,
        RequestPhase::WaitingKv {
            reason: WaitReason::OffloadInProgress
        }
    );
    assert_eq!(snap.waiting_kv, 1);
    assert_eq!(snap.active_requests, 1);
    assert_eq!(rig.kv.suspend_calls(), 1);
    assert_eq!(rig.kv.restore_calls(), 0);
    assert_eq!(rig.kv.lease_of(id), Some(lease));
    assert_eq!(rig.kv.released_leases(), 0);
    assert!(rig.kv.is_suspended(id));
    assert_eq!(rig.kv.free_tokens(), 8);

    // WaitingKv wird nicht geplant und nicht erneut suspendiert.
    assert!(rig.plan().unwrap().is_none());
    assert_eq!(rig.kv.suspend_calls(), 1);

    let kv_events = rig.poll_kv_events();
    assert_eq!(kv_events, vec![KvEvent::Offloaded { request: id }]);
    let snap = rig.sched.snapshot();
    let req = snap.requests.iter().find(|r| r.request_id == id).unwrap();
    assert_eq!(
        req.phase,
        RequestPhase::WaitingKv {
            reason: WaitReason::Suspended
        }
    );
    assert_eq!(rig.kv.suspend_calls(), 1);

    assert_eq!(rig.restore_waiting(), 1);
    assert_eq!(rig.kv.restore_calls(), 1);
    let snap = rig.sched.snapshot();
    let req = snap.requests.iter().find(|r| r.request_id == id).unwrap();
    assert_eq!(
        req.phase,
        RequestPhase::WaitingKv {
            reason: WaitReason::RestoreInProgress
        }
    );

    let kv_events = rig.poll_kv_events();
    assert!(matches!(
        kv_events.as_slice(),
        [KvEvent::RestoreReady { request, lease: event_lease }]
            if *request == id && *event_lease == lease
    ));
    let snap = rig.sched.snapshot();
    let req = snap.requests.iter().find(|r| r.request_id == id).unwrap();
    assert_eq!(req.phase, RequestPhase::Decode { generated: 1 });
    assert_eq!(req.generated_tokens, 1);
    assert_eq!(snap.waiting_kv, 0);
    assert_eq!(rig.kv.lease_of(id), Some(lease));

    let (events, _) = rig.pump(20);
    assert_eq!(tokens_for(&events, id), vec![1001, 1002]);
    assert!(matches!(
        terminal_event(&events, id),
        Some(RequestEvent::Finished {
            reason: FinishReason::Length,
            ..
        })
    ));
    assert_eq!(rig.kv.suspend_calls(), 1);
    assert_eq!(rig.kv.restore_calls(), 1);
    assert_eq!(rig.kv.released_leases(), 1);
    assert_eq!(rig.kv.double_release_attempts(), 0);
    assert_kv_clean(&rig.kv, 8);
}

#[test]
fn real_kv_capacity_pressure_triggers_preemption_and_cancel_waiting_kv() {
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 4);
    let id = rig.submit(short(4, 2)).unwrap();
    rig.admit().unwrap();
    // Prefill füllt die gesamte KV-Kapazität (4 Tokens), erstes Token entsteht.
    let _ = rig.tick().unwrap();
    assert_eq!(rig.kv.free_tokens(), 0);
    assert_eq!(rig.kv.committed_tokens(), 4);

    // Der nächste Decode-Schritt braucht ein weiteres Token -> WouldBlock -> Suspend.
    assert!(rig.tick().unwrap().is_none());
    let snap = rig.sched.snapshot();
    let req = snap.requests.iter().find(|r| r.request_id == id).unwrap();
    assert_eq!(
        req.phase,
        RequestPhase::WaitingKv {
            reason: WaitReason::OffloadInProgress
        }
    );
    assert_eq!(rig.kv.suspend_calls(), 1);
    assert_eq!(rig.kv.free_tokens(), 4);
    assert_eq!(rig.kv.committed_tokens(), 4);
    assert!(rig.kv.is_suspended(id));

    let _ = rig.poll_kv_events();
    let snap = rig.sched.snapshot();
    let req = snap.requests.iter().find(|r| r.request_id == id).unwrap();
    assert_eq!(
        req.phase,
        RequestPhase::WaitingKv {
            reason: WaitReason::Suspended
        }
    );
    assert_eq!(
        rig.cancel(id, CancelReason::Preempted),
        CancelAck::CancelledNow
    );
    assert_eq!(rig.kv.released_leases(), 1);
    assert_eq!(rig.kv.double_release_attempts(), 0);
    assert_eq!(rig.sched.snapshot().active_requests, 0);
    assert_kv_clean(&rig.kv, 4);
}

#[test]
fn offload_failed_event_rolls_back_to_saved_phase() {
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 8);
    let id = rig.submit(short(2, 3)).unwrap();
    rig.admit().unwrap();
    let _ = rig.tick().unwrap();
    assert_eq!(
        rig.sched
            .snapshot()
            .requests
            .iter()
            .find(|r| r.request_id == id)
            .unwrap()
            .phase,
        RequestPhase::Decode { generated: 1 }
    );
    rig.kv.push_reserve_error(KvError::WouldBlock);
    rig.kv.queue_offload_failure(KvError::Backend);
    assert!(rig.plan().unwrap().is_none());
    let snap = rig.sched.snapshot();
    let req = snap.requests.iter().find(|r| r.request_id == id).unwrap();
    assert_eq!(
        req.phase,
        RequestPhase::WaitingKv {
            reason: WaitReason::OffloadInProgress
        }
    );
    assert_eq!(rig.kv.suspend_calls(), 1);
    assert_eq!(rig.kv.free_tokens(), 6);
    assert!(!rig.kv.is_suspended(id));

    let events = rig.poll_kv_events();
    assert_eq!(
        events,
        vec![KvEvent::OffloadFailed {
            request: id,
            error: KvError::Backend
        }]
    );
    let snap = rig.sched.snapshot();
    let req = snap.requests.iter().find(|r| r.request_id == id).unwrap();
    assert_eq!(req.phase, RequestPhase::Decode { generated: 1 });
    assert_eq!(snap.waiting_kv, 0);
    assert_eq!(snap.active_requests, 1);
    assert_eq!(rig.kv.lease_of(id).is_some(), true);
    assert_eq!(rig.kv.released_leases(), 0);

    // Request ist nicht verloren und läuft an der gespeicherten Position weiter.
    let (events, _) = rig.pump(20);
    assert_eq!(tokens_for(&events, id), vec![1000, 1001, 1002]);
    assert!(matches!(
        terminal_event(&events, id),
        Some(RequestEvent::Finished {
            reason: FinishReason::Length,
            ..
        })
    ));
    assert_eq!(rig.kv.suspend_calls(), 1);
    assert_eq!(rig.kv.double_release_attempts(), 0);
    assert_kv_clean(&rig.kv, 8);
}

#[test]
fn synchronous_suspend_error_falls_back_without_waiting_state() {
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 8);
    let id = rig.submit(short(2, 3)).unwrap();
    rig.admit().unwrap();
    let _ = rig.tick().unwrap();
    rig.kv.push_reserve_error(KvError::WouldBlock);
    rig.kv.push_suspend_error(KvError::Backend);
    assert!(rig.plan().unwrap().is_none());
    let snap = rig.sched.snapshot();
    let req = snap.requests.iter().find(|r| r.request_id == id).unwrap();
    assert_eq!(req.phase, RequestPhase::Decode { generated: 1 });
    assert_eq!(snap.waiting_kv, 0);
    assert_eq!(snap.active_requests, 1);
    assert_eq!(rig.kv.lease_of(id).is_some(), true);
    assert_eq!(rig.kv.released_leases(), 0);

    let (events, _) = rig.pump(20);
    assert_eq!(tokens_for(&events, id), vec![1000, 1001, 1002]);
    assert!(matches!(
        terminal_event(&events, id),
        Some(RequestEvent::Finished {
            reason: FinishReason::Length,
            ..
        })
    ));
    assert_kv_clean(&rig.kv, 8);
}

#[test]
fn restore_failed_fails_request_cleanly_and_duplicate_is_ignored() {
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 8);
    let id = rig.submit(short(2, 3)).unwrap();
    rig.admit().unwrap();
    let _ = rig.tick().unwrap();
    rig.kv.push_reserve_error(KvError::WouldBlock);
    assert!(rig.plan().unwrap().is_none());
    let _ = rig.poll_kv_events(); // Offloaded -> Suspended

    rig.kv.queue_restore_failure(KvError::Corrupt);
    assert_eq!(rig.restore_waiting(), 1);
    assert_eq!(rig.kv.restore_calls(), 1);
    let snap = rig.sched.snapshot();
    let req = snap.requests.iter().find(|r| r.request_id == id).unwrap();
    assert_eq!(
        req.phase,
        RequestPhase::WaitingKv {
            reason: WaitReason::RestoreInProgress
        }
    );
    let kv_events = rig.poll_kv_events();
    assert_eq!(
        kv_events,
        vec![KvEvent::RestoreFailed {
            request: id,
            error: KvError::Corrupt
        }]
    );
    let events = rig.sched.drain_events();
    match terminal_event(&events, id).unwrap() {
        RequestEvent::Failed { error, .. } => assert_eq!(
            *error,
            RequestError::KvRestoreFailed {
                error: KvError::Corrupt
            }
        ),
        other => panic!("unexpected terminal {other:?}"),
    }
    let snap = rig.sched.snapshot();
    assert_eq!(snap.waiting_kv, 0);
    assert_eq!(snap.active_requests, 0);
    assert_eq!(snap.errors, 1);
    assert_eq!(rig.kv.lease_of(id), None);
    assert_eq!(rig.kv.released_leases(), 1);
    assert_eq!(rig.kv.double_release_attempts(), 0);
    assert_kv_clean(&rig.kv, 8);

    // Doppeltes RestoreFailed für einen bereits terminalen Request wird ignoriert.
    rig.kv.push_event(KvEvent::RestoreFailed {
        request: id,
        error: KvError::Corrupt,
    });
    let kv_events = rig.poll_kv_events();
    assert_eq!(kv_events.len(), 1);
    assert_eq!(rig.sched.snapshot().errors, 1);
    assert_eq!(rig.kv.released_leases(), 1);
    assert_eq!(rig.kv.double_release_attempts(), 0);
}

#[test]
fn restore_failure_keep_suspended_policy_allows_retry() {
    let mut cfg = SchedulerConfig::default();
    cfg.kv_restore_failure_policy = RestoreFailurePolicy::KeepSuspended;
    let mut rig = Rig::new(cfg, EngineCaps::default(), 8);
    let id = rig.submit(short(2, 3)).unwrap();
    rig.admit().unwrap();
    let _ = rig.tick().unwrap();
    rig.kv.push_reserve_error(KvError::WouldBlock);
    assert!(rig.plan().unwrap().is_none());
    let _ = rig.poll_kv_events();
    let lease = rig.kv.lease_of(id).unwrap();

    rig.kv.queue_restore_failure(KvError::Corrupt);
    assert_eq!(rig.restore_waiting(), 1);
    let _ = rig.poll_kv_events();
    let snap = rig.sched.snapshot();
    let req = snap.requests.iter().find(|r| r.request_id == id).unwrap();
    assert_eq!(
        req.phase,
        RequestPhase::WaitingKv {
            reason: WaitReason::Suspended
        }
    );
    assert_eq!(snap.active_requests, 1);
    assert_eq!(rig.kv.lease_of(id), Some(lease));
    assert_eq!(rig.kv.released_leases(), 0);
    assert!(rig.sched.drain_events().iter().all(|e| !e.is_terminal()));

    // Zweiter Versuch gelingt; Request kehrt an gespeicherter Position zurück.
    assert_eq!(rig.restore_waiting(), 1);
    let kv_events = rig.poll_kv_events();
    assert!(matches!(
        kv_events.as_slice(),
        [KvEvent::RestoreReady { request, lease: event_lease }]
            if *request == id && *event_lease == lease
    ));
    assert_eq!(rig.kv.restore_calls(), 2);
    let (events, _) = rig.pump(20);
    // Token 1000 wurde vor dem Retry-Test bereits per drain_events abgeholt.
    assert_eq!(tokens_for(&events, id), vec![1001, 1002]);
    assert!(matches!(
        terminal_event(&events, id),
        Some(RequestEvent::Finished {
            reason: FinishReason::Length,
            ..
        })
    ));
    assert_eq!(rig.kv.released_leases(), 1);
    assert_eq!(rig.kv.double_release_attempts(), 0);
    assert_kv_clean(&rig.kv, 8);
}

#[test]
fn cancel_in_every_waiting_kv_stage_releases_lease_once() {
    for stage in 0..3 {
        let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 8);
        let id = rig.submit(short(2, 3)).unwrap();
        rig.admit().unwrap();
        let _ = rig.tick().unwrap();
        rig.kv.push_reserve_error(KvError::WouldBlock);
        assert!(rig.plan().unwrap().is_none());
        let lease = rig.kv.lease_of(id).unwrap();

        if stage >= 1 {
            let _ = rig.poll_kv_events();
        }
        if stage >= 2 {
            assert_eq!(rig.restore_waiting(), 1);
        }
        let expected_phase = match stage {
            0 => RequestPhase::WaitingKv {
                reason: WaitReason::OffloadInProgress,
            },
            1 => RequestPhase::WaitingKv {
                reason: WaitReason::Suspended,
            },
            _ => RequestPhase::WaitingKv {
                reason: WaitReason::RestoreInProgress,
            },
        };
        assert_eq!(
            rig.sched
                .snapshot()
                .requests
                .iter()
                .find(|r| r.request_id == id)
                .unwrap()
                .phase,
            expected_phase
        );
        assert!(rig.plan().unwrap().is_none());
        assert_eq!(rig.kv.suspend_calls(), 1);

        assert_eq!(
            rig.cancel(id, CancelReason::Timeout),
            CancelAck::CancelledNow
        );
        let events = rig.sched.drain_events();
        assert!(matches!(
            terminal_event(&events, id),
            Some(RequestEvent::Cancelled {
                reason: CancelReason::Timeout,
                ..
            })
        ));
        assert_eq!(rig.kv.released_leases(), 1);
        assert_eq!(rig.kv.double_release_attempts(), 0);
        assert_eq!(rig.kv.lease_of(id), None);
        assert_eq!(rig.kv.active_leases(), 0);
        assert_kv_clean(&rig.kv, 8);

        // Verspätete/doppelte Ereignisse nach dem Abbruch sind wirkungslos.
        rig.kv.push_event(KvEvent::Offloaded { request: id });
        rig.kv
            .push_event(KvEvent::RestoreReady { request: id, lease });
        rig.kv.push_event(KvEvent::RestoreFailed {
            request: id,
            error: KvError::Corrupt,
        });
        rig.kv.push_event(KvEvent::OffloadFailed {
            request: id,
            error: KvError::Backend,
        });
        let _ = rig.poll_kv_events();
        assert_eq!(rig.kv.released_leases(), 1);
        assert_eq!(rig.kv.double_release_attempts(), 0);
        assert_eq!(rig.kv.active_leases(), 0);
        assert_kv_clean(&rig.kv, 8);
    }
}

#[test]
fn unknown_duplicate_and_wrong_lease_kv_events_are_ignored() {
    let mut rig = Rig::new(SchedulerConfig::default(), EngineCaps::default(), 8);
    let id = rig.submit(short(2, 5)).unwrap();
    rig.admit().unwrap();
    let _ = rig.tick().unwrap(); // Prefill -> Decode{generated: 1}
    let lease = rig.kv.lease_of(id).unwrap();
    let wrong_lease = KvLease {
        token: lease.token.wrapping_add(99),
        request: id,
    };

    // Events für unbekannte Requests und für einen aktiven Request in falscher Phase.
    rig.kv.push_event(KvEvent::Offloaded { request: 999 });
    rig.kv.push_event(KvEvent::OffloadFailed {
        request: 999,
        error: KvError::Backend,
    });
    rig.kv.push_event(KvEvent::RestoreReady {
        request: 999,
        lease: KvLease {
            token: 1,
            request: 999,
        },
    });
    rig.kv.push_event(KvEvent::RestoreFailed {
        request: 999,
        error: KvError::Corrupt,
    });
    rig.kv.push_event(KvEvent::Offloaded { request: id });
    rig.kv.push_event(KvEvent::OffloadFailed {
        request: id,
        error: KvError::Backend,
    });
    rig.kv
        .push_event(KvEvent::RestoreReady { request: id, lease });
    rig.kv.push_event(KvEvent::RestoreFailed {
        request: id,
        error: KvError::Corrupt,
    });
    let kv_events = rig.poll_kv_events();
    assert_eq!(kv_events.len(), 8);
    let snap = rig.sched.snapshot();
    let req = snap.requests.iter().find(|r| r.request_id == id).unwrap();
    assert_eq!(req.phase, RequestPhase::Decode { generated: 1 });
    assert_eq!(snap.active_requests, 1);
    assert_eq!(snap.errors, 0);
    assert_eq!(rig.kv.lease_of(id), Some(lease));
    assert_eq!(rig.kv.released_leases(), 0);

    // Präemption, dann doppeltes Offloaded und RestoreReady mit falschem Lease.
    rig.kv.push_reserve_error(KvError::WouldBlock);
    assert!(rig.plan().unwrap().is_none());
    let _ = rig.poll_kv_events(); // reguläres Offloaded -> Suspended
    assert_eq!(
        rig.sched
            .snapshot()
            .requests
            .iter()
            .find(|r| r.request_id == id)
            .unwrap()
            .phase,
        RequestPhase::WaitingKv {
            reason: WaitReason::Suspended
        }
    );
    rig.kv.push_event(KvEvent::Offloaded { request: id });
    rig.kv.push_event(KvEvent::RestoreReady {
        request: id,
        lease: wrong_lease,
    });
    rig.kv.push_event(KvEvent::OffloadFailed {
        request: id,
        error: KvError::Backend,
    });
    let _ = rig.poll_kv_events();
    assert_eq!(
        rig.sched
            .snapshot()
            .requests
            .iter()
            .find(|r| r.request_id == id)
            .unwrap()
            .phase,
        RequestPhase::WaitingKv {
            reason: WaitReason::Suspended
        }
    );
    assert_eq!(rig.kv.released_leases(), 0);

    // Korrektes RestoreReady setzt fort; nachfolgende Duplikate werden ignoriert.
    assert_eq!(rig.restore_waiting(), 1);
    let kv_events = rig.poll_kv_events();
    assert!(matches!(
        kv_events.as_slice(),
        [KvEvent::RestoreReady { request, lease: event_lease }]
            if *request == id && *event_lease == lease
    ));
    assert_eq!(
        rig.sched
            .snapshot()
            .requests
            .iter()
            .find(|r| r.request_id == id)
            .unwrap()
            .phase,
        RequestPhase::Decode { generated: 1 }
    );
    rig.kv
        .push_event(KvEvent::RestoreReady { request: id, lease });
    rig.kv.push_event(KvEvent::Offloaded { request: id });
    rig.kv.push_event(KvEvent::OffloadFailed {
        request: id,
        error: KvError::Backend,
    });
    let _ = rig.poll_kv_events();
    assert_eq!(
        rig.sched
            .snapshot()
            .requests
            .iter()
            .find(|r| r.request_id == id)
            .unwrap()
            .phase,
        RequestPhase::Decode { generated: 1 }
    );
    assert_eq!(rig.kv.suspend_calls(), 1);

    let (events, _) = rig.pump(20);
    assert_eq!(tokens_for(&events, id).len(), 5);
    assert!(matches!(
        terminal_event(&events, id),
        Some(RequestEvent::Finished {
            reason: FinishReason::Length,
            ..
        })
    ));
    assert_eq!(rig.kv.released_leases(), 1);
    assert_eq!(rig.kv.double_release_attempts(), 0);
    assert_kv_clean(&rig.kv, 8);
}

#[test]
fn admission_kv_pressure_preempts_low_priority_victim_and_waiting_is_never_planned() {
    let mut cfg = SchedulerConfig::default();
    cfg.max_pending_events_per_request = 32;
    let mut rig = Rig::new(cfg, EngineCaps::default(), 8);
    let mut a_req = short(1, 5);
    a_req.client = 1;
    a_req.priority = Priority::LOW;
    let a = rig.submit(a_req).unwrap();
    let mut c_req = short(1, 5);
    c_req.client = 2;
    c_req.priority = Priority::HIGH;
    let c = rig.submit(c_req).unwrap();
    rig.admit().unwrap();
    let _ = rig.tick().unwrap(); // beide Prefills -> beide Decode{1}
    for id in [a, c] {
        assert_eq!(
            rig.sched
                .snapshot()
                .requests
                .iter()
                .find(|r| r.request_id == id)
                .unwrap()
                .phase,
            RequestPhase::Decode { generated: 1 }
        );
    }

    let mut b_req = short(1, 2);
    b_req.client = 3;
    b_req.priority = Priority::NORMAL;
    let b = rig.submit(b_req).unwrap();
    rig.kv.push_admit_error(KvError::WouldBlock);
    assert_eq!(rig.admit().unwrap(), 1);

    let snap = rig.sched.snapshot();
    assert_eq!(
        snap.requests
            .iter()
            .find(|r| r.request_id == a)
            .unwrap()
            .phase,
        RequestPhase::WaitingKv {
            reason: WaitReason::OffloadInProgress
        }
    );
    assert_eq!(
        snap.requests
            .iter()
            .find(|r| r.request_id == c)
            .unwrap()
            .phase,
        RequestPhase::Decode { generated: 1 }
    );
    assert_eq!(
        snap.requests
            .iter()
            .find(|r| r.request_id == b)
            .unwrap()
            .phase,
        RequestPhase::Prefill { processed: 0 }
    );
    assert_eq!(rig.kv.suspend_calls(), 1);
    assert_eq!(rig.kv.lease_of(a).is_some(), true);

    let plan = rig.plan().unwrap().unwrap();
    assert!(
        plan.items.iter().all(|item| item.request_id != a),
        "WaitingKv request must not be planned"
    );
    rig.sched
        .abort_step(plan.step_id, &mut rig.kv, rig.now + 1)
        .unwrap();

    assert_eq!(
        rig.cancel(a, CancelReason::Preempted),
        CancelAck::CancelledNow
    );
    assert_eq!(rig.kv.released_leases(), 1);
    let (events, _) = rig.pump(50);
    for id in [b, c] {
        assert!(matches!(
            terminal_event(&events, id),
            Some(RequestEvent::Finished { .. })
        ));
    }
    assert_eq!(tokens_for(&events, b).len(), 2);
    assert_eq!(tokens_for(&events, c).len(), 5);
    assert!(matches!(
        terminal_event(&events, a),
        Some(RequestEvent::Cancelled {
            reason: CancelReason::Preempted,
            ..
        })
    ));
    assert_eq!(rig.kv.double_release_attempts(), 0);
    assert_kv_clean(&rig.kv, 8);
}

#[test]
fn prefill_preemption_resumes_at_saved_processed_position() {
    let mut cfg = SchedulerConfig::default();
    cfg.max_tokens_per_step = 2;
    cfg.max_prefill_tokens_per_step = 2;
    let mut caps = EngineCaps::default();
    caps.max_tokens_per_step = 2;
    caps.max_prefill_tokens_per_step = 2;
    let mut rig = Rig::new(cfg, caps, 16);
    let id = rig.submit(short(5, 2)).unwrap();
    rig.admit().unwrap();

    // Erster Prefill-Chunk: Positionen 0..2, noch keine Logits.
    let p1 = rig.plan().unwrap().unwrap();
    match &p1.items[0].kind {
        StepKind::Prefill {
            start,
            count,
            emit_logits,
            ..
        } => {
            assert_eq!((*start, *count, *emit_logits), (0, 2, false));
        }
        other => panic!("unexpected {other:?}"),
    }
    let out = rig.exec.execute(&p1).unwrap();
    rig.sched
        .commit_step(
            StepCompletion {
                step_id: p1.step_id,
                compute: Ok(out),
                sampling: None,
            },
            &mut rig.kv,
            rig.now + 1,
        )
        .unwrap();
    assert_eq!(
        rig.sched
            .snapshot()
            .requests
            .iter()
            .find(|r| r.request_id == id)
            .unwrap()
            .phase,
        RequestPhase::Prefill { processed: 2 }
    );

    // Nächster Chunk blockiert -> Suspend mit gespeicherter Prefill-Position.
    rig.kv.push_reserve_error(KvError::WouldBlock);
    assert!(rig.plan().unwrap().is_none());
    let snap = rig.sched.snapshot();
    let req = snap.requests.iter().find(|r| r.request_id == id).unwrap();
    assert_eq!(
        req.phase,
        RequestPhase::WaitingKv {
            reason: WaitReason::OffloadInProgress
        }
    );
    assert_eq!(rig.kv.suspend_calls(), 1);
    let _ = rig.poll_kv_events(); // Offloaded -> Suspended
    assert_eq!(rig.restore_waiting(), 1);
    let _ = rig.poll_kv_events(); // RestoreReady -> Prefill { processed: 2 }
    let snap = rig.sched.snapshot();
    let req = snap.requests.iter().find(|r| r.request_id == id).unwrap();
    assert_eq!(req.phase, RequestPhase::Prefill { processed: 2 });
    assert_eq!(req.generated_tokens, 0);

    // Nächster Plan setzt bei Position 2 fort.
    let p2 = rig.plan().unwrap().unwrap();
    match &p2.items[0].kind {
        StepKind::Prefill {
            start,
            count,
            emit_logits,
            ..
        } => {
            assert_eq!((*start, *count, *emit_logits), (2, 2, false));
        }
        other => panic!("unexpected {other:?}"),
    }
    rig.sched
        .abort_step(p2.step_id, &mut rig.kv, rig.now + 2)
        .unwrap();

    let (events, _) = rig.pump(30);
    assert_eq!(tokens_for(&events, id), vec![1000, 1001]);
    assert!(matches!(
        terminal_event(&events, id),
        Some(RequestEvent::Finished {
            reason: FinishReason::Length,
            ..
        })
    ));
    assert_eq!(rig.kv.suspend_calls(), 1);
    assert_eq!(rig.kv.restore_calls(), 1);
    assert_eq!(rig.kv.released_leases(), 1);
    assert_eq!(rig.kv.double_release_attempts(), 0);
    assert_kv_clean(&rig.kv, 16);
}

#[test]
fn reserve_pressure_preempts_low_priority_victim_not_high_priority_requester() {
    let mut cfg = SchedulerConfig::default();
    cfg.max_pending_events_per_request = 32;
    let mut rig = Rig::new(cfg, EngineCaps::default(), 4);
    let mut c_req = short(2, 2);
    c_req.client = 1;
    c_req.priority = Priority::HIGH;
    let c = rig.submit(c_req).unwrap();
    let mut a_req = short(2, 2);
    a_req.client = 2;
    a_req.priority = Priority::LOW;
    let a = rig.submit(a_req).unwrap();
    rig.admit().unwrap();
    // Beide Prefills in einem Schritt; danach ist die KV-Kapazität voll.
    assert!(rig.tick().unwrap().is_some());
    assert_eq!(rig.kv.free_tokens(), 0);
    for id in [a, c] {
        let req = rig
            .sched
            .snapshot()
            .requests
            .into_iter()
            .find(|r| r.request_id == id)
            .unwrap();
        assert_eq!(req.phase, RequestPhase::Decode { generated: 1 });
    }

    // C (HIGH) wird zuerst geplant und stößt auf WouldBlock. Das Opfer muss A (LOW)
    // sein, nicht der anfragende High-Priority-Request.
    assert!(rig.plan().unwrap().is_none());
    let snap = rig.sched.snapshot();
    let req_c = snap.requests.iter().find(|r| r.request_id == c).unwrap();
    let req_a = snap.requests.iter().find(|r| r.request_id == a).unwrap();
    assert_eq!(req_c.phase, RequestPhase::Decode { generated: 1 });
    assert_eq!(
        req_a.phase,
        RequestPhase::WaitingKv {
            reason: WaitReason::OffloadInProgress
        }
    );
    assert_eq!(rig.kv.suspend_calls(), 1);

    assert_eq!(rig.cancel(a, CancelReason::Preempted), CancelAck::CancelledNow);
    assert_eq!(rig.cancel(c, CancelReason::ClientCancelled), CancelAck::CancelledNow);
    assert_eq!(rig.kv.double_release_attempts(), 0);
    assert_kv_clean(&rig.kv, 4);
}

#[test]
fn restore_pressure_preempts_low_priority_victim_and_resumes_high_priority_request() {
    let mut cfg = SchedulerConfig::default();
    cfg.max_pending_events_per_request = 32;
    let mut rig = Rig::new(cfg, EngineCaps::default(), 8);
    let mut a_req = short(2, 2);
    a_req.client = 1;
    a_req.priority = Priority::HIGH;
    let a = rig.submit(a_req).unwrap();
    assert!(rig.tick().unwrap().is_some());
    let req_a = rig
        .sched
        .snapshot()
        .requests
        .into_iter()
        .find(|r| r.request_id == a)
        .unwrap();
    assert_eq!(req_a.phase, RequestPhase::Decode { generated: 1 });

    // A auslagern.
    rig.kv.push_reserve_error(KvError::WouldBlock);
    assert!(rig.plan().unwrap().is_none());
    let _ = rig.poll_kv_events();
    assert_eq!(rig.kv.free_tokens(), 8);
    assert!(rig.kv.is_suspended(a));

    // C (LOW) belegt die gesamte Gerätekapazität.
    let mut c_req = short(8, 2);
    c_req.client = 2;
    c_req.priority = Priority::LOW;
    let c = rig.submit(c_req).unwrap();
    assert!(rig.tick().unwrap().is_some());
    assert_eq!(rig.kv.free_tokens(), 0);
    let req_c = rig
        .sched
        .snapshot()
        .requests
        .into_iter()
        .find(|r| r.request_id == c)
        .unwrap();
    assert_eq!(req_c.phase, RequestPhase::Decode { generated: 1 });

    // Restore von A braucht Platz. Statt A hängen zu lassen, wird C (LOW) suspendiert.
    assert_eq!(rig.restore_waiting(), 0);
    let snap = rig.sched.snapshot();
    let req_a = snap.requests.iter().find(|r| r.request_id == a).unwrap();
    let req_c = snap.requests.iter().find(|r| r.request_id == c).unwrap();
    assert_eq!(
        req_a.phase,
        RequestPhase::WaitingKv {
            reason: WaitReason::Suspended
        }
    );
    assert_eq!(
        req_c.phase,
        RequestPhase::WaitingKv {
            reason: WaitReason::OffloadInProgress
        }
    );
    assert_eq!(rig.kv.suspend_calls(), 2);

    let _ = rig.poll_kv_events();
    assert_eq!(rig.restore_waiting(), 1);
    let snap = rig.sched.snapshot();
    let req_a = snap.requests.iter().find(|r| r.request_id == a).unwrap();
    assert_eq!(
        req_a.phase,
        RequestPhase::WaitingKv {
            reason: WaitReason::RestoreInProgress
        }
    );
    let _ = rig.poll_kv_events();
    let req_a = rig
        .sched
        .snapshot()
        .requests
        .into_iter()
        .find(|r| r.request_id == a)
        .unwrap();
    assert_eq!(req_a.phase, RequestPhase::Decode { generated: 1 });

    assert_eq!(rig.cancel(a, CancelReason::ClientCancelled), CancelAck::CancelledNow);
    assert_eq!(rig.cancel(c, CancelReason::ClientCancelled), CancelAck::CancelledNow);
    assert_eq!(rig.kv.double_release_attempts(), 0);
    assert_kv_clean(&rig.kv, 8);
}

/// Row counts per request of one plan.
fn parts(plan: &StepPlan) -> Vec<(RequestId, u32)> {
    plan.items.iter().map(|i| match i.kind {
        StepKind::Prefill { count, .. } => (i.request_id, count),
        StepKind::Decode { .. } => (i.request_id, 0),
    }).collect()
}

fn lanes(chunk: usize) -> Rig {
    let cfg = SchedulerConfig { max_tokens_per_step: chunk + 8, max_prefill_tokens_per_step: chunk, max_decode_tokens_per_step: 8, ..Default::default() };
    let caps = EngineCaps { max_tokens_per_step: chunk + 8, max_prefill_tokens_per_step: chunk, max_decode_tokens_per_step: 8, max_items_per_step: 8,
        prefill_constraints: PrefillConstraints { max_tokens: chunk, alignment: 64, ..Default::default() }, ..Default::default() };
    Rig::new(cfg, caps, 1 << 16)
}

#[test]
fn a_pass_gives_the_oldest_half_and_the_shortest_the_rest() {
    let mut rig = lanes(1024);
    let ids: Vec<_> = [5000, 700, 30, 100].map(|n| rig.submit(short(n, 5)).unwrap()).into();
    rig.admit().unwrap();
    let mut seen = vec![];
    while let Some(plan) = rig.sched.plan_lane(Lane::Long, &mut rig.kv, 1).unwrap() {
        seen.push(parts(&plan));
        rig.complete(&plan);
    }
    // 64 + 128 rows for the two short ones, the third gets what is left, on a multiple of 64.
    assert_eq!(seen[0], [(ids[0], 512), (ids[2], 30), (ids[3], 100), (ids[1], 320)]);
    // 380 rows left take 384. The oldest gets everything else.
    assert_eq!(seen[1], [(ids[0], 640), (ids[1], 380)]);
    assert!(seen[2..].iter().all(|p| p.len() == 1));
    assert_eq!(seen.iter().flatten().filter(|p| p.0 == ids[0]).map(|p| p.1).sum::<u32>(), 5000);
}

#[test]
fn no_part_leaves_a_rest_below_the_alignment() {
    let mut rig = lanes(1024);
    rig.submit(short(1030, 1)).unwrap();
    rig.admit().unwrap();
    let mut seen = vec![];
    while let Some(plan) = rig.sched.plan_lane(Lane::Long, &mut rig.kv, 1).unwrap() {
        seen.push(parts(&plan)[0].1);
        rig.complete(&plan);
    }
    assert_eq!(seen, [960, 70]);
}

#[test]
fn both_lanes_fly_together_without_sharing_a_request() {
    let mut rig = lanes(1024);
    let a = rig.submit(short(10, 9)).unwrap();
    rig.admit().unwrap();
    let first = rig.sched.plan_lane(Lane::Long, &mut rig.kv, 1).unwrap().unwrap();
    rig.complete(&first);
    let b = rig.submit(short(3000, 2)).unwrap();
    rig.admit().unwrap();
    let pass = rig.sched.plan_lane(Lane::Long, &mut rig.kv, 2).unwrap().unwrap();
    assert_eq!(parts(&pass), [(b, 1024)]);
    assert!(matches!(rig.sched.plan_lane(Lane::Long, &mut rig.kv, 2), Err(SchedulerError::StepInFlight)));
    assert!(matches!(rig.sched.plan_step(&mut rig.kv, 2), Err(SchedulerError::StepInFlight)));
    for _ in 0..3 {
        let step = rig.sched.plan_lane(Lane::Decode, &mut rig.kv, 3).unwrap().unwrap();
        assert_eq!(parts(&step), [(a, 0)]);
        rig.complete(&step);
    }
    // Leaving during the pass takes effect at its end.
    assert_eq!(rig.cancel(b, CancelReason::ClientCancelled), CancelAck::DeferredInStep);
    rig.complete(&pass);
    assert!(rig.sched.plan_lane(Lane::Long, &mut rig.kv, 4).unwrap().is_none());
    assert_eq!(rig.cancel(a, CancelReason::ClientCancelled), CancelAck::CancelledNow);
    assert_kv_clean(&rig.kv, 1 << 16);
}

#[test]
fn a_fatal_decode_releases_the_open_pass() {
    let mut rig = lanes(1024);
    rig.submit(short(10, 9)).unwrap();
    rig.admit().unwrap();
    let first = rig.sched.plan_lane(Lane::Long, &mut rig.kv, 1).unwrap().unwrap();
    rig.complete(&first);
    rig.submit(short(3000, 2)).unwrap();
    rig.admit().unwrap();
    rig.sched.plan_lane(Lane::Long, &mut rig.kv, 2).unwrap().unwrap();
    let step = rig.sched.plan_lane(Lane::Decode, &mut rig.kv, 3).unwrap().unwrap();
    let done = StepCompletion { step_id: step.step_id, compute: Err(ExecuteError::fatal("x")), sampling: None };
    assert!(rig.sched.commit_step(done, &mut rig.kv, 3).is_err());
    assert!(!rig.sched.has_pending_work());
    assert_kv_clean(&rig.kv, 1 << 16);
}

#[test]
fn short_prompts_overtake_an_open_long_pass() {
    let mut rig = lanes(1024);
    let caps = EngineCaps { max_short_tokens: 256, ..rig.sched.caps().clone() };
    rig.sched = Scheduler::new(rig.sched.config().clone(), ModelLimits::default(), caps).unwrap();
    let long = rig.submit(short(1100, 5)).unwrap();
    rig.admit().unwrap();
    let pass = rig.sched.plan_lane(Lane::Long, &mut rig.kv, 1).unwrap().unwrap();
    let ids: Vec<_> = [30, 100, 120, 256].map(|n| rig.submit(short(n, 5)).unwrap()).into();
    rig.admit().unwrap();
    // 64 + 128 rows leave 64. The third one waits as a whole and the fourth keeps its place behind it.
    let quick = rig.sched.plan_lane(Lane::Short, &mut rig.kv, 2).unwrap().unwrap();
    assert_eq!(parts(&quick), [(ids[0], 30), (ids[1], 100)]);
    rig.complete(&quick);
    let quick = rig.sched.plan_lane(Lane::Short, &mut rig.kv, 2).unwrap().unwrap();
    assert_eq!(parts(&quick), [(ids[2], 120)]);
    rig.complete(&quick);
    rig.complete(&pass);
    // The rest of the long prompt is short now, and it is the oldest.
    let (rest, last) = (rig.sched.plan_lane(Lane::Long, &mut rig.kv, 3).unwrap(), rig.sched.plan_lane(Lane::Short, &mut rig.kv, 3).unwrap());
    assert!(rest.is_none());
    assert_eq!(parts(&last.unwrap()), [(long, 76)]);
}
