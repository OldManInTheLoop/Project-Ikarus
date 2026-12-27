//! Random core schedules: open steps, delayed KV events, injected faults, cancel at every point.
use ikarus_scheduler::*;
use std::collections::BTreeMap;
struct R(u64);
impl R {
    fn n(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
    fn p(&mut self, x: usize) -> bool { self.n(100) < x }
}
#[derive(Default)]
struct Seen { n: usize, max: usize, end: Option<RequestEvent> }

fn round(seed: u64) {
    let mut r = R(seed);
    let total = [40, 120, 100_000][r.n(3)];
    let mut kv = FakeKv::new(total);
    let caps = EngineCaps { max_short_tokens: [0, 3, 8][r.n(3)], supports_mixed_batch: r.p(70), max_items_per_step: 1 + r.n(8),
        prefill_constraints: PrefillConstraints { alignment: 1, min_tokens: 1, max_tokens: 1 + r.n(16) }, ..Default::default() };
    let cfg = SchedulerConfig { max_active_requests: 1 + r.n(8), max_tokens_per_step: 4 + r.n(30),
        max_decode_tokens_per_step: 1 + r.n(8), prefill_share_when_decoding: [0, 25, 100][r.n(3)],
        max_pending_events_per_request: 3 + r.n(6), // Without preemption a KV pool below the total demand cannot make progress (documented limit).
        kv_preemption_enabled: r.p(60) || total < 100_000,
        kv_restore_failure_policy: if r.p(50) { RestoreFailurePolicy::FailRequest } else { RestoreFailurePolicy::KeepSuspended },
        ..Default::default() };
    let desc = format!("seed={seed} total={total} {cfg:?} mixed={} items={}", caps.supports_mixed_batch, caps.max_items_per_step);
    let mut s = Scheduler::new(cfg.clone(), ModelLimits { max_context_tokens: 39 }, caps.clone()).unwrap();
    let mut ex = FakeExecutor::new(caps);
    let mut sm = FakeSampler::new();
    let mut seen: BTreeMap<u64, Seen> = BTreeMap::new();
    let (goal, mut idle) = (r.n(30), 0);
    let faults = r.p(50);
    // Half of the rounds fly two lanes: decode steps go on while a prefill pass stays open.
    let lanes = r.p(50);
    let mut passes = [None, None];
    for t in 0..6000u64 {
        while seen.len() < goal && r.p(40) {
            let max = 1 + r.n(9);
            let mut q = NewRequest::new(r.n(3) as u64, vec![1; 1 + r.n(30)], max);
            q.priority = Priority(r.n(3) as u8);
            match s.submit(q, t) { Ok(id) => { seen.insert(id, Seen { max, ..Default::default() }); } Err(SubmitError::ClientQuotaExceeded) => break, e => panic!("{e:?}") }
        }
        if faults && r.p(5) { match r.n(6) {
            0 => kv.push_reserve_error(KvError::WouldBlock), 1 => kv.push_suspend_error(KvError::Backend),
            2 => kv.queue_offload_failure(KvError::Backend), 3 => kv.queue_restore_failure(KvError::Backend),
            4 => kv.push_admit_error(KvError::Backend), _ => kv.push_reserve_error(KvError::Backend) } }
        if r.p(70) { s.poll_kv_events(&mut kv, t); }
        if r.p(70) { s.restore_waiting(&mut kv, t); }
        s.admit_ready(&mut kv, t).unwrap();
        let cancel = |r: &mut R, s: &mut Scheduler, kv: &mut FakeKv| if r.p(4) && !seen.is_empty() {
            let id = 1 + r.n(seen.len()) as u64; s.cancel(id, CancelReason::Timeout, kv, t); };
        cancel(&mut r, &mut s, &mut kv);
        let mut plans = vec![];
        if lanes {
            plans.extend(s.plan_lane(Lane::Decode, &mut kv, t).unwrap());
            for (pass, lane) in passes.iter_mut().zip([Lane::Short, Lane::Long]) {
                if pass.is_none() { *pass = s.plan_lane(lane, &mut kv, t).unwrap(); }
            }
            let mut ids: Vec<_> = plans.iter().chain(passes.iter().flatten()).flat_map(|p: &StepPlan| &p.items).map(|i| i.request_id).collect();
            ids.sort_unstable();
            assert!(ids.windows(2).all(|w| w[0] != w[1]), "request in two lanes {desc}");
        } else {
            plans.extend(s.plan_step(&mut kv, t).unwrap());
        }
        let empty = plans.is_empty() && passes.iter().all(Option::is_none);
        for pass in &mut passes { if r.p(40) { plans.extend(pass.take()); } }
        for plan in plans {
            cancel(&mut r, &mut s, &mut kv);
            if r.p(2) { s.abort_step(plan.step_id, &mut kv, t).unwrap(); }
            else if faults && r.p(2) { let id = plan.items[0].request_id; s.reject_capacity(plan.step_id, id, &mut kv, t).unwrap(); }
            else {
                if faults && r.p(3) { ex.push_behavior(if r.p(50) { StepBehavior::FailBatch(ExecuteError::backend("x")) }
                    else { StepBehavior::FailItem { request: plan.items[0].request_id, error: ItemError::Other("x"), kv_state: KvState::Poisoned } }); }
                let out = ex.execute(&plan);
                if let Ok(o) = &out { assert_eq!(o.items.len(), plan.items.len()); }
                let sampling = out.as_ref().ok().and_then(|o| s.build_sample_batch(o).unwrap()).map(|b| {
                    sm.fail_items.clear(); if faults && r.p(3) { sm.fail_items.insert(b.items[0].request_id); } sm.sample(&b) });
                s.commit_step(StepCompletion { step_id: plan.step_id, compute: out, sampling }, &mut kv, t).unwrap();
            }
        }
        if r.p(80) { for e in s.drain_events() {
            let w = seen.get_mut(&e.request_id()).unwrap();
            assert!(w.end.is_none(), "{desc}");
            if let RequestEvent::Token { generated_index, .. } = e { assert_eq!(generated_index as usize, w.n, "{desc} lost token"); w.n += 1; }
            if e.is_terminal() { w.end = Some(e); }
        } }
        idle = if empty { idle + 1 } else { 0 };
        assert!(idle < 400, "livelock {desc}\n{:?}", s.snapshot());
        if seen.len() == goal && seen.values().all(|w| w.end.is_some()) { break; }
    }
    for (id, w) in &seen { match &w.end { None => panic!("no end {id} {desc}"),
        Some(RequestEvent::Finished { .. }) => assert_eq!(w.n, w.max), _ => {} } }
    assert_eq!((kv.active_leases(), kv.outstanding_reservations(), kv.leaked_reservations(), kv.double_release_attempts(), kv.free_tokens()),
        (0, 0, 0, 0, total), "{desc}");
    let q = s.snapshot(); assert_eq!((q.active_requests, q.queued_requests, q.queued_prompt_tokens), (0, 0, 0));
}
#[test]
fn random_core_schedules() {
    let n: u64 = std::env::var("FUZZ_N").ok().and_then(|x| x.parse().ok()).unwrap_or(500);
    let bad = (0..n).filter(|&i| std::panic::catch_unwind(|| round(i)).is_err()).count();
    println!("rounds {n} bad {bad}");
    assert_eq!(bad, 0);
}
