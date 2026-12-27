use super::*;
use crate::sample::Pick;
// Inject pressure without device allocations or changing the numerical model.
enum Deny {
    Above(usize),
    All,
    Slot(usize),
    Drafts,
}
const BAD: u32 = 1 << 31;
/// Two passes that pause `wait` times each. Nobody may touch their slots meanwhile.
#[derive(Default)]
pub(super) struct Held { open: [Option<(Vec<usize>, usize)>; 2], pub wait: usize, pub short: usize, pub passes: Vec<usize> }
impl Held {
    fn pause(&mut self, lane: Lane, jobs: &[Job]) -> bool {
        let slots: Vec<_> = jobs.iter().map(|j| j.slot).collect();
        let n = usize::from(lane == Lane::Long);
        assert!(n == 1 || jobs.iter().map(|j| j.ids.len()).sum::<usize>() <= self.short);
        let left = match self.open[n].take() {
            Some((open, left)) => { assert_eq!(open, slots, "another pass began inside an open one"); left }
            None => { self.passes.push(jobs.len()); self.wait }
        };
        if left > 0 { self.open[n] = Some((slots, left - 1)); }
        left > 0
    }
    fn free(&self, i: usize) { assert!(!self.holds(i), "slot {i} belongs to an open pass"); }
    pub fn holds(&self, i: usize) -> bool { self.open.iter().flatten().any(|o| o.0.contains(&i)) }
}
pub(super) struct Cpu {
    held: Held,
    open: Option<(usize, usize)>,
    bad_top: Option<usize>,
    states: Vec<Vec<u32>>,
    deny: Option<Deny>,
    fail: bool,
    top_calls: usize,
    chunk: usize,
}
impl Graph for Cpu {
    // Stands for an image that cannot be encoded.
    fn encode_images(&mut self, ids: &[u32]) -> Result<bool, String> { Ok(!ids.contains(&BAD)) }
    fn trim_idle(&mut self, slot: usize) -> Result<bool, String> {
        self.held.free(slot);
        let freed = self.states[slot].len() > 4096;
        if freed { self.states[slot].clear(); }
        Ok(freed)
    }
    fn ensure_room(&mut self, slot: usize, end: usize) -> Result<bool, String> {
        Ok(match self.deny {
            None => true,
            Some(Deny::All) => false,
            Some(Deny::Above(max)) => end <= max,
            Some(Deny::Slot(i)) => i != slot,
            Some(Deny::Drafts) => end <= self.states[slot].len() + 1,
        })
    }
    fn verifier(&mut self) -> Option<&mut dyn VerifyGraph> {
        Some(self)
    }
    fn short_rows(&self) -> usize { self.held.short }
    type Snapshot = Vec<u32>;
    fn park_bytes(&self, pos: usize) -> Option<usize> { pos.checked_mul(4) }
    fn save(&mut self, i: usize, pos: usize, budget: usize) -> Result<(Vec<u32>, usize), String> {
        self.held.free(i);
        assert_eq!(pos, self.states[i].len());
        if budget < pos * 4 {
            return Err("budget".into());
        }
        Ok((self.states[i].clone(), pos * 4))
    }
    fn mark(&mut self, i: usize, pos: usize, _reuse: Option<Vec<u32>>) -> Result<Option<Vec<u32>>, String> {
        assert_eq!(pos, self.states[i].len());
        Ok(Some(self.states[i].clone()))
    }
    fn rewind(&mut self, i: usize, mark: &Vec<u32>) -> Result<(), String> {
        self.held.free(i);
        assert!(self.states[i].starts_with(mark), "rewind past changed KV");
        self.states[i].clone_from(mark);
        Ok(())
    }
    fn load(&mut self, i: usize, state: &Vec<u32>) -> Result<(), String> {
        if self.fail {
            self.states[i][0] = state[0];
            return Err("partial restore".into());
        }
        self.states[i].clone_from(state);
        Ok(())
    }
    // Exercise compact results without requiring a Level Zero device.
    fn greedy_decode(&mut self, jobs: &[(usize, usize, u32)]) -> Result<Option<Vec<u32>>, String> {
        self.top_calls += 1;
        Ok(Some(
            self.decode(jobs)?
                .into_iter()
                .map(|r| r.logits.iter().position(|x| *x == 10.).unwrap() as u32)
                .collect(),
        ))
    }
    fn prefill(&mut self, lane: Lane, jobs: &[Job], _: Instant) -> Result<Option<Vec<Option<Row>>>, String> {
        if self.held.pause(lane, jobs) { return Ok(None); }
        jobs.iter().map(|j| self.step(j.slot, j.start, j.ids, j.last)).collect::<Result<_, _>>().map(Some)
    }
    fn shape(&self) -> (usize, usize, usize) {
        (self.states.len(), self.chunk.max(512), self.chunk)
    }
    fn step(
        &mut self,
        i: usize,
        start: usize,
        ids: &[u32],
        last: bool,
    ) -> Result<Option<Row>, String> {
        self.held.free(i);
        let state = &mut self.states[i];
        if start == 0 {
            state.clear()
        }
        assert_eq!(state.len(), start);
        state.extend_from_slice(ids);
        if self.fail {
            return Err("injected".into());
        }
        Ok(last.then(|| {
            let mut logits = vec![0.; 16];
            logits[state.iter().sum::<u32>() as usize % 16] = 10.;
            Row {
                logits,
                hidden: vec![],
            }
        }))
    }
}
fn setup(n: usize) -> (Adapter<Cpu>, Scheduler) {
    let a = Adapter::new(Cpu {
        held: Held::default(), open: None,
        bad_top: None,
        states: vec![vec![]; n],
        deny: None,
        fail: false,
        top_calls: 0,
        chunk: 4,
    })
    .unwrap();
    let s = a.scheduler().unwrap();
    (a, s)
}
fn run(a: &mut Adapter<Cpu>, s: &mut Scheduler) -> Vec<RequestEvent> {
    let mut events = vec![];
    for n in 1..200 {
        let done = a.tick(s, &VirtualClock::new(n)).unwrap().is_none();
        events.extend(s.drain_events());
        assert!(a.exec.rows.is_empty());
        if done {
            assert!(!s.has_pending_work());
            assert!(
                !events
                    .iter()
                    .any(|e| matches!(e, RequestEvent::Failed { .. })),
                "{events:?}"
            );
            return events;
        }
    }
    panic!("stalled");
}
fn request(a: &mut Adapter<Cpu>, s: &mut Scheduler, ids: Vec<u32>, salt: u64) -> usize {
    let mut req = NewRequest::new(1, ids, 1);
    req.cache_salt = Some(CacheSalt(salt));
    s.submit(req, 0).unwrap();
    run(a, s)
        .iter()
        .find_map(|e| {
            if let RequestEvent::Admitted {
                cached_prefix_tokens,
                ..
            } = e
            {
                Some(*cached_prefix_tokens)
            } else {
                None
            }
        })
        .unwrap()
}
#[test]
fn prefix_is_exact_strict_and_salted() {
    let (mut a, mut s) = setup(1);
    assert_eq!(request(&mut a, &mut s, vec![1; 128], 1), 0);
    assert_eq!(request(&mut a, &mut s, vec![1; 128], 1), 0);
    assert_eq!(request(&mut a, &mut s, vec![1; 129], 1), 128);
    assert_eq!(request(&mut a, &mut s, vec![1; 130], 2), 0);
    assert_eq!(request(&mut a, &mut s, vec![2; 131], 2), 0);
}
#[test]
fn mixed_prefill_and_decode() {
    for slots in [1, 4, 8] {
        let (mut a, mut s) = setup(slots);
        let mut expected = vec![];
        for i in 1..=slots {
            let ids = vec![i as u32; i];
            let id = s.submit(NewRequest::new(i as u64, ids, 3), 0).unwrap();
            let x = (i * i % 16) as u32;
            expected.push((id, vec![x, 2 * x % 16, 4 * x % 16]));
        }
        let events = run(&mut a, &mut s);
        for (id, tokens) in expected {
            let got: Vec<_> = events
                .iter()
                .filter_map(|e| match e {
                    RequestEvent::Token {
                        request_id, token, ..
                    } if *request_id == id => Some(*token),
                    _ => None,
                })
                .collect();
            assert_eq!(got, tokens);
        }
        assert_eq!(a.kv.capacity().free_tokens, slots * 512);
    }
}
#[test]
fn abort_after_compute_never_publishes() {
    let (mut a, mut s) = setup(1);
    s.submit(NewRequest::new(1, vec![1, 2], 2), 0).unwrap();
    a.tick(&mut s, &VirtualClock::new(1)).unwrap();
    let p = s.plan_step(&mut a.kv, 2).unwrap().unwrap();
    let out = a.exec.decode(&mut a.kv, &p).unwrap();
    let mut b = s.build_sample_batch(&out).unwrap().unwrap();
    b.items[0].request_id += 1;
    assert!(Pick(&a.exec).sample(&b).unwrap().items[0].result.is_err());
    s.abort_step(p.step_id, &mut a.kv, 3).unwrap();
    assert_eq!(
        a.kv.lookup_prefix(&[1, 2, 3], None).unwrap().cached_tokens,
        0
    );
}
/// Eight long prompts that arrive while a tick runs must queue, not fail.
#[test]
fn burst_of_long_prompts_fits_the_queue() {
    let (mut a, _) = setup(8);
    a.kv.context = 262_144;
    let mut s = a.scheduler().unwrap();
    for i in 0..8 {
        let r = s.submit(NewRequest::new(i, vec![1; 40_000], 8), 0);
        assert!(r.is_ok(), "client {i}: {r:?}");
    }
    assert_eq!(s.admit_ready(&mut a.kv, 1).unwrap(), 8);
}
#[test]
fn rejects_stale_lease() {
    let (mut a, _) = setup(1);
    let k = &mut a.kv;
    let h = k.lookup_prefix(&[1], None).unwrap();
    let l = k.admit(1, 1, &h).unwrap();
    let r = k.reserve(&l, 0..1).unwrap();
    assert!(k.commit(r).is_err());
    k.release(l);
    let h = k.lookup_prefix(&[2], None).unwrap();
    let new = k.admit(2, 1, &h).unwrap();
    assert!(k.abort(r).is_err());
    k.release(l);
    assert!(k.reserve(&new, 0..1).is_ok());
}
/// Seven clients decode while a long and several short cold prompts arrive. Pausing the pass between the layers
/// keeps every client moving and changes no token.
#[test]
fn decode_goes_on_while_one_pass_carries_several_prompts() {
    let simulate = |wait: usize, short: usize| {
        let (a, _) = setup(8);
        let mut g = a.into_graph();
        (g.chunk, g.held.wait, g.held.short) = (512, wait, short);
        let mut a = Adapter::new(g).unwrap().with_batching(true);
        a.kv.context = 65_536;
        let mut s = a.scheduler().unwrap();
        for i in 0..5 {
            s.submit(NewRequest::new(i, vec![i as u32 + 1; 3], 200), 0).unwrap();
        }
        let (mut tokens, mut during, mut long) = (vec![], 0, 0);
        for t in 1..3000 {
            if t == 20 {
                long = s.submit(NewRequest::new(8, vec![5; 5000], 4), t).unwrap();
                for i in 0..2 { s.submit(NewRequest::new(9 + i, vec![7 + i as u32; 40], 4), t).unwrap(); }
            }
            a.tick(&mut s, &VirtualClock::new(t)).unwrap();
            for e in s.drain_events() {
                if let RequestEvent::Token { request_id, token, .. } = e {
                    if request_id == long { long = 0; }
                    tokens.push((request_id, token));
                    during += usize::from(t > 20 && long != 0);
                }
            }
            if t > 20 && !s.has_pending_work() { break; }
        }
        assert!(!s.has_pending_work());
        // Five first prompts together, then the long one with both short ones, then the long one alone.
        // The short lane takes the long prompt out of the way, except for its rest of 392 rows.
        assert_eq!(a.exec.graph.held.passes[..3], if short > 0 { [5, 2, 1] } else { [5, 3, 1] });
        assert_eq!(a.exec.graph.held.passes.len(), if short > 0 { 12 } else { 11 });
        tokens.sort_by_key(|x| x.0);
        (tokens, during)
    };
    let (base, before) = simulate(0, 0);
    for short in [0, 100] {
        let (tokens, after) = simulate(9, short);
        assert_eq!(tokens, base);
        assert!(after > 5 * before, "{before} -> {after}");
    }
}
#[test]
fn bad_image_fails_only_its_own_request() {
    for slots in [1, 4] {
        let (mut a, mut s) = setup(slots);
        // The image lies in the second chunk, so the slot already holds a prefix.
        let bad = s.submit(NewRequest::new(1, vec![1, 1, 1, 1, BAD], 2), 0).unwrap();
        let good = s.submit(NewRequest::new(2, vec![2, 2], 2), 0).unwrap();
        let mut events = vec![];
        for n in 1..50 {
            let done = a.tick(&mut s, &VirtualClock::new(n)).unwrap().is_none();
            events.extend(s.drain_events());
            if done { break; }
        }
        assert!(!s.has_pending_work() && a.failure().is_none() && a.exec.rows.is_empty());
        let of = |id, f: fn(&RequestEvent) -> bool| events.iter().filter(|e| e.request_id() == id && f(e)).count();
        assert_eq!(of(bad, |e| matches!(e, RequestEvent::Failed { error: RequestError::ComputeItem { .. }, .. })), 1, "{events:?}");
        assert_eq!(of(bad, |e| matches!(e, RequestEvent::Token { .. })), 0);
        assert_eq!(of(good, |e| matches!(e, RequestEvent::Token { .. })), 2, "{events:?}");
        assert_eq!(a.kv.capacity().free_tokens, slots * 512);
        // The slot works on, and nothing of the failed prompt is reused.
        assert_eq!(request(&mut a, &mut s, vec![1; 6], 0), 0);
    }
}
#[test]
fn graph_error_quarantines() {
    let (mut a, mut s) = setup(1);
    a.exec.graph.fail = true;
    s.submit(NewRequest::new(1, vec![1], 1), 0).unwrap();
    let _ = a.tick(&mut s, &VirtualClock::new(1));
    assert_eq!(a.failure(), Some("injected"));
    assert!(a.exec.rows.is_empty());
    assert!(a.kv.slots[0].ids.is_empty());
    assert!(matches!(
        a.tick(&mut s, &VirtualClock::new(2)),
        Err(SchedulerError::EngineFaulted)
    ));
}
#[test]
fn eos_stops() {
    let (mut a, mut s) = setup(1);
    let mut r = NewRequest::new(1, vec![2, 3], 4);
    r.stop.eos_tokens.push(5);
    s.submit(r, 0).unwrap();
    let events = run(&mut a, &mut s);
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, RequestEvent::Token { .. }))
    );
}
#[test]
fn cancel_at_boundary_retains_only_confirmed_prefix() {
    let (mut a, mut s) = setup(1);
    let mut r = NewRequest::new(1, vec![2; 10], 1);
    r.cache_salt = Some(CacheSalt(9));
    let id = s.submit(r, 0).unwrap();
    a.tick(&mut s, &VirtualClock::new(1)).unwrap();
    a.cancel(
        &mut s,
        id,
        CancelReason::ClientCancelled,
        &VirtualClock::new(2),
    );
    s.drain_events();
    assert_eq!(request(&mut a, &mut s, vec![2; 11], 9), 4);
}
#[test]
fn only_unleased_slots_can_match() {
    let (mut a, mut s) = setup(1);
    let mut r = NewRequest::new(1, vec![2; 10], 1);
    r.cache_salt = Some(CacheSalt(9));
    s.submit(r, 0).unwrap();
    a.tick(&mut s, &VirtualClock::new(1)).unwrap();
    assert_eq!(
        a.kv.lookup_prefix(&[2; 11], Some(CacheSalt(9))),
        Err(KvError::WouldBlock)
    );
}
#[test]
fn pressure_swaps_and_recovers() {
    for budget in [1, 1024] {
        let (a, _) = setup(1);
        let mut a = a.with_offload(1, budget).unwrap();
        let mut s = a.scheduler().unwrap();
        let id = s.submit(NewRequest::new(1, vec![1, 2, 3], 4), 0).unwrap();
        a.tick(&mut s, &VirtualClock::new(1)).unwrap();
        s.submit(NewRequest::new(2, vec![9], 1), 2).unwrap();
        let events = run(&mut a, &mut s);
        let got: Vec<_> = events
            .iter()
            .filter_map(|ev| match ev {
                RequestEvent::Token {
                    request_id, token, ..
                } if *request_id == id => Some(*token),
                _ => None,
            })
            .collect();
        assert_eq!(got, vec![6, 12, 8, 0]);
        let t = a.transfers();
        if budget == 1 {
            assert!(t.failures > 0);
            assert_eq!(t.saves, 0)
        } else {
            assert_eq!(
                (t.saves, t.restores, t.bytes_in, t.bytes_out),
                (1, 1, 12, 12)
            )
        }
        assert_eq!(a.kv.ram.used, 0);
    }
}
#[test]
fn cancel_while_offloaded_releases_ram() {
    let (a, _) = setup(1);
    let mut a = a.with_offload(1, 4096).unwrap();
    let mut s = a.scheduler().unwrap();
    let old = s.submit(NewRequest::new(1, vec![1, 2, 3], 5), 0).unwrap();
    a.tick(&mut s, &VirtualClock::new(1)).unwrap();
    s.submit(NewRequest::new(2, vec![5], 2), 2).unwrap();
    a.tick(&mut s, &VirtualClock::new(3)).unwrap();
    assert_eq!(a.kv.ram.used, 12);
    a.cancel(
        &mut s,
        old,
        CancelReason::ClientCancelled,
        &VirtualClock::new(4),
    );
    assert_eq!(a.kv.ram.used, 0);
    run(&mut a, &mut s);
    assert_eq!(a.transfers().restores, 0);
}
#[test]
fn restore_pressure_progresses_with_extra_ram() {
    let (a, _) = setup(1);
    let mut a = a.with_offload(3, 8192).unwrap();
    let mut s = a.scheduler().unwrap();
    for t in 0..3 {
        s.submit(NewRequest::new(t + 1, vec![t as u32 + 2], 5), t)
            .unwrap();
        a.tick(&mut s, &VirtualClock::new(t + 1)).unwrap();
    }
    let events = run(&mut a, &mut s);
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, RequestEvent::Finished { .. }))
            .count(),
        3
    );
    assert_eq!(a.transfers().saves, a.transfers().restores);
    assert!(a.kv.ram.saved.is_empty());
}

#[test]
fn raw_top_respects_stops_and_sampling() {
    for case in 0..5 {
        let (a, mut s) = setup(1);
        let mut a = a.with_batching(true);
        let mut req = NewRequest::new(1, vec![2, 3], 4);
        req.stop.eos_tokens.push(10);
        match case {
            1 => req.sampling.temperature = 0.7,
            2 => req.sampling.repetition_penalty = 1.1,
            3 => req.sampling.logprobs = true,
            4 => req.sampling.frequency_penalty = 0.3,
            _ => {}
        }
        s.submit(req, 0).unwrap();
        let events = run(&mut a, &mut s);
        if case == 0 {
            assert_eq!(
                events
                    .iter()
                    .filter(|e| matches!(e, RequestEvent::Token { .. }))
                    .count(),
                1
            );
            assert_eq!(a.exec.graph.top_calls, 1);
        } else {
            assert_eq!(a.exec.graph.top_calls, 0);
        }
    }
}

#[test]
fn mixed_sampling_requires_full_group() {
    let (a, mut s) = setup(2);
    let mut a = a.with_batching(true);
    // Both prompts fit the same step. The second request needs the whole row.
    for i in 0..2 {
        let mut req = NewRequest::new(i, vec![1 + i as u32], 3);
        if i == 1 {
            req.sampling.presence_penalty = 0.1;
        }
        s.submit(req, 0).unwrap();
    }
    let events = run(&mut a, &mut s);
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, RequestEvent::Token { .. }))
            .count(),
        6
    );
    assert_eq!(a.exec.graph.top_calls, 0);
}

#[test]
fn step_trace_counts_cold_chunks_and_reused_suffixes_for_b1_b8() {
    for slots in [1, 8] {
        let (mut a, mut s) = setup(slots);
        for len in [8, 13] {
            let mut ids = Vec::new();
            for i in 1..=slots {
                let outputs = if len == 8 { 1 } else { 2 };
                let mut req = NewRequest::new(i as u64, vec![i as u32; len], outputs);
                req.cache_salt = Some(CacheSalt(i as u64));
                ids.push(s.submit(req, 0).unwrap());
            }
            let _ = run(&mut a, &mut s);
            let mut counts = (0, 0, 0, 0);
            for event in s.take_observations() {
                match event {
                    Observation::Step(step) => {
                        assert_eq!(step.request_ids.len(), step.item_count);
                        assert!(step.request_ids.iter().all(|id| ids.contains(id)));
                        counts.0 += step.prefill_tokens - step.resumed_prefill_tokens;
                        counts.1 += step.resumed_prefill_tokens;
                        counts.2 += step.decode_tokens;
                    }
                    Observation::Request(_) => counts.3 += 1,
                }
            }
            let expected = if len == 8 {
                (8 * slots, 0)
            } else {
                (0, 5 * slots)
            };
            let decode = if len == 8 { 0 } else { slots };
            assert_eq!(counts, (expected.0, expected.1, decode, slots));
            assert_eq!(s.take_observations().count(), 0);
        }
    }
}

// The test model predicts sum(history) modulo 16. The draft source is
// deliberately wrong on alternating slots, including a partial match.
impl VerifyGraph for Cpu {
    fn draft_ids(
        &mut self,
        i: usize,
        pos: usize,
        anchor: u32,
        n: usize,
    ) -> Result<Vec<u32>, String> {
        assert_eq!(pos, self.states[i].len());
        let mut x = (self.states[i].iter().sum::<u32>() + anchor) % 16;
        Ok((0..n)
            .map(|k| {
                let answer = if k == i % 4 { (x + 1) % 16 } else { x };
                x = 2 * x % 16;
                answer
            })
            .collect())
    }
    fn winners(&mut self, i: usize, pos: usize, ids: &[u32]) -> Result<Vec<u32>, String> {
        let state = &mut self.states[i];
        assert_eq!(state.len(), pos);
        assert!(self.open.replace((i, pos)).is_none());
        let mut x = state.iter().sum::<u32>();
        state.extend_from_slice(ids);
        if self.bad_top == Some(i) {
            return Ok(Vec::new());
        }
        Ok(ids
            .iter()
            .map(|id| {
                x += id;
                x % 16
            })
            .collect())
    }
    fn logits(&mut self, rows: usize) -> Result<std::borrow::Cow<'_, [f32]>, String> {
        let (i, pos) = self.open.unwrap();
        let state = &self.states[i];
        assert_eq!(state.len(), pos + rows);
        let mut out = vec![0.; rows * 16];
        for r in 0..rows { out[r * 16 + state[..=pos + r].iter().sum::<u32>() as usize % 16] = 10.; }
        Ok(out.into())
    }
    fn keep_rows(&mut self, i: usize, n: usize) -> Result<(), String> {
        let (slot, pos) = self.open.take().unwrap();
        assert_eq!(slot, i);
        assert!(pos + n <= self.states[i].len());
        self.states[i].truncate(pos + n);
        Ok(())
    }
    fn discard_rows(&mut self, i: usize) -> Result<(), String> {
        self.keep_rows(i, 0)
    }
}

#[test]
fn verify_fault_discards_open_rows_and_publishes_nothing() {
    let (a, mut s) = setup(2);
    let mut a = a
        .with_batching(true)
        .with_verification(DraftSource::Mtp, 1)
        .unwrap();
    for i in 1..=2 {
        s.submit(NewRequest::new(i, vec![i as u32], 10), 0).unwrap();
    }
    a.tick(&mut s, &VirtualClock::new(1)).unwrap();
    let _ = s.drain_events();
    // Every slot must be valid before the first event becomes visible.
    a.exec.graph.bad_top = Some(1);
    assert!(a.tick(&mut s, &VirtualClock::new(2)).is_err());
    assert!(a.exec.graph.open.is_none());
    assert_eq!(a.exec.graph.states[1].len(), 1);
    assert!(a.failure().is_some());
    assert!(
        !s.drain_events()
            .iter()
            .any(|e| matches!(e, RequestEvent::Token { .. }))
    );
}

#[test]
fn verify_matches_ordinary_outputs_and_resident_history() {
    for slots in [1, 8] {
        for mode in [None, Some(DraftSource::Lookup), Some(DraftSource::Mtp)] {
            let (mut a, _) = setup(slots);
            a.exec.caps.prefill_constraints.max_tokens = 64;
            a.exec.graph.chunk = 64;
            a = a.with_batching(true);
            if let Some(src) = mode {
                a = a.with_verification(src, 3).unwrap();
            }
            let mut s = a.scheduler().unwrap();
            let mut ids = vec![];
            for i in 0..slots {
                let mut req = NewRequest::new(i as u64 + 1, vec![1 + i as u32], 15);
                if i == 1 {
                    req.stop.eos_tokens.push(8);
                }
                if i == 2 {
                    req.stop.stop_sequences.push(vec![3, 6, 12]);
                }
                ids.push(s.submit(req, 0).unwrap());
            }
            let events = run(&mut a, &mut s);
            let mut verified = 0;
            for event in s.take_observations() {
                if let Observation::Step(step) = event
                    && step.verify_rows > 0
                {
                    assert!(step.verify_rows >= step.decode_tokens);
                    verified += step.verify_rows;
                }
            }
            assert_eq!(verified > 0, mode.is_some());
            for (i, id) in ids.into_iter().enumerate() {
                let got: Vec<_> = events
                    .iter()
                    .filter_map(|ev| match ev {
                        RequestEvent::Token {
                            request_id, token, ..
                        } if *request_id == id => Some(*token),
                        _ => None,
                    })
                    .collect();
                let mut expected = vec![];
                let mut state = vec![i as u32 + 1];
                loop {
                    let token = state.iter().sum::<u32>() % 16;
                    if (i == 1 && token == 8) || (i == 2 && token == 12) {
                        break;
                    }
                    expected.push(token);
                    if expected.len() == 15 {
                        break;
                    }
                    state.push(token);
                }
                assert_eq!(got, expected);
                let slot =
                    a.kv.slots
                        .iter()
                        .position(|slot| slot.ids.first() == state.first())
                        .unwrap();
                assert_eq!(a.kv.slots[slot].ids, state);
                assert_eq!(a.exec.graph.states[slot], state);
                assert!(a.kv.slots[slot].lookup.is_none());
            }
        }
    }
}

#[test]
fn verify_cancel_then_reuse_and_sampling_fallback() {
    let (a, mut s) = setup(1);
    let mut a = a
        .with_batching(true)
        .with_verification(DraftSource::Lookup, 3)
        .unwrap();
    let id = s.submit(NewRequest::new(1, vec![0; 8], 20), 0).unwrap();
    for n in 1..=3 {
        a.tick(&mut s, &VirtualClock::new(n)).unwrap();
    }
    assert!(
        s.take_observations()
            .any(|o| matches!(o,Observation::Step(x) if x.verify_rows>1))
    );
    a.cancel(
        &mut s,
        id,
        CancelReason::ClientCancelled,
        &VirtualClock::new(4),
    );
    assert!(a.kv.slots[0].lookup.is_none());
    let mut prompt = a.kv.slots[0].ids.clone();
    let cached = prompt.len();
    prompt.push(3);
    let mut req = NewRequest::new(2, prompt, 10);
    req.sampling.logprobs = true;
    s.submit(req, 5).unwrap();
    let events = run(&mut a, &mut s);
    assert!(events.iter().any(|ev|matches!(ev, RequestEvent::Admitted{cached_prefix_tokens,..} if *cached_prefix_tokens==cached)));
    assert!(
        !s.take_observations()
            .any(|o| matches!(o,Observation::Step(x) if x.verify_rows>0))
    );
    assert_eq!(a.exec.graph.states[0], a.kv.slots[0].ids);
}

#[test]
fn lookup_verify_fault_releases_staged_indexes() {
    for width in [1, 2, 8] {
        for bad in 0..width {
            let (mut a, _) = setup(width);
            a.exec.graph.chunk = 64;
            let a = Adapter::new(a.exec.graph).unwrap();
            let mut a = a
                .with_batching(true)
                .with_verification(DraftSource::Lookup, 3)
                .unwrap();
            let mut s = a.scheduler().unwrap();
            for id in 1..=width as u64 {
                s.submit(NewRequest::new(id, vec![0; 8], 20), 0).unwrap();
            }
            for n in 1..=8 {
                if a.kv.slots.iter().all(|slot| slot.ids.len() == 8) {
                    break;
                }
                a.tick(&mut s, &VirtualClock::new(n)).unwrap();
            }
            let _ = s.drain_events();
            assert!(a.kv.slots.iter().all(|slot| slot.ids.len() == 8));
            a.exec.graph.bad_top = Some(bad);
            assert!(a.tick(&mut s, &VirtualClock::new(9)).is_err());
            assert!(
                !s.drain_events()
                    .iter()
                    .any(|e| matches!(e, RequestEvent::Token { .. }))
            );
            assert!(s.is_engine_faulted());
            assert_eq!(a.failure(), Some("invalid target result"));
            for (i, slot) in a.kv.slots.iter().enumerate() {
                assert!(slot.lease.is_none());
                assert!(
                    slot.lookup.is_none(),
                    "B{width} failed slot={bad}, retained slot={i} len={:?}",
                    slot.lookup.as_ref().map(|v| v.confirmed_len())
                );
            }
        }
    }
}

#[test]
fn restore_drops_both_old_prefixes_before_reuse() {
    for width in [1, 8] {
        for target in 0..width {
            for fail in [true, false] {
                let (a, _) = setup(width);
                let mut a = a.with_offload(1, 1024).unwrap();
                let k = &mut a.kv;
                let hit = k.lookup_prefix(&[7, 8], None).unwrap();
                let l = k.admit(1, 2, &hit).unwrap();
                let source = k.index(l).unwrap();
                k.slots[source].ids = vec![7, 8];
                a.exec.graph.states[source] = vec![7, 8];
                k.suspend(l).unwrap();
                a.exec.transfer_for_test(k);
                assert!(matches!(
                    k.poll_events().as_slice(),
                    [KvEvent::Offloaded { .. }]
                ));
                // All physical slots have another owner. Free only the desired destination.
                for j in 0..width {
                    let hit = k.lookup_prefix(&[1, 2], None).unwrap();
                    let owner = k.admit(j as u64 + 2, 2, &hit).unwrap();
                    let idx = k.index(owner).unwrap();
                    k.slots[idx].ids = vec![1, 2];
                    a.exec.graph.states[idx] = vec![1, 2];
                }
                k.release(k.slots[target].lease.unwrap());
                let stale = k.lookup_prefix(&[1, 2, 3], None).unwrap();
                assert_eq!(stale.cached_tokens, 2);
                k.restore(l).unwrap();
                a.exec.graph.fail = fail;
                a.exec.transfer_for_test(k);
                assert_eq!(k.ram.used, 0);
                assert!(k.ram.saved.is_empty());
                assert!(k.admit(100, 3, &stale).is_err());
                for i in (0..width).filter(|i| *i != target) {
                    assert_eq!(a.exec.graph.states[i], [1, 2]);
                    assert!(k.slots[i].lease.is_some());
                }
                if !fail {
                    assert!(
                        matches!(k.poll_events().as_slice(),[KvEvent::RestoreReady{lease,..}] if *lease==l)
                    );
                    assert_eq!(k.index(l), Ok(target));
                    assert_eq!(k.slots[target].ids, [7, 8]);
                    a.exec.graph.step(target, 2, &[3], false).unwrap();
                    assert_eq!(a.exec.graph.states[target], [7, 8, 3]);
                    continue;
                }
                assert!(matches!(
                    k.poll_events().as_slice(),
                    [KvEvent::RestoreFailed { .. }]
                ));
                assert_eq!(a.exec.graph.states[target], [7, 2]);
                assert!(k.index(l).is_err());
                assert!(k.slots[target].lookup.is_none());
                for prompt in [[1, 2, 3], [7, 8, 3], [7, 2, 3]] {
                    assert_eq!(k.lookup_prefix(&prompt, None).unwrap().cached_tokens, 0);
                }
                a.exec.graph.fail = false;
                let h = k.lookup_prefix(&[5, 6], None).unwrap();
                let new = k.admit(101, 2, &h).unwrap();
                assert_eq!(k.index(new), Ok(target));
                a.exec.graph.step(target, 0, &[5, 6], false).unwrap();
                assert_eq!(a.exec.graph.states[target], [5, 6]);
            }
        }
    }
}


#[test]
fn adaptive_mtp_climbs_on_high_acceptance_and_throttles_on_low() {
    let mut pol = verify::AdaptiveMtp::new(3);
    for _ in 0..30 {
        pol.observe(3, 3, 13.4);
    }
    assert_eq!(pol.depth(), 3, "high acceptance should pick K=3");

    let mut pol_med = verify::AdaptiveMtp::new(3);
    for _ in 0..40 {
        pol_med.observe(1, 1, 9.7);
        pol_med.observe(1, 0, 9.7);
    }
    assert_eq!(pol_med.depth(), 1, "50% acceptance should settle on K=1");

    let mut pol_low = verify::AdaptiveMtp::new(3);
    for _ in 0..40 {
        pol_low.observe(1, 0, 9.7);
    }
    assert_eq!(pol_low.depth(), 0, "0% acceptance should throttle to K=0");
}

#[test]
fn two_requests_draft_only_when_it_clearly_wins() {
    let rounds = |accepted: usize| {
        let mut pol = verify::AdaptiveMtp::new(3);
        for _ in 0..40 { pol.observe(3, accepted, 13.4); }
        pol.best()
    };
    let (good, bad) = (rounds(3), rounds(0));
    let mut pair = verify::Pair::new();
    assert!(pair.drafts([good, good], false), "full acceptance beats the batch");
    assert!(!pair.drafts([bad, bad], false), "no acceptance: batch");
    assert!(pair.drafts([bad, bad], true), "the first rounds measure acceptance");
    let tries = (0..64).filter(|_| pair.drafts([bad, bad], false)).count();
    assert_eq!(tries, 2, "drafting is retried now and then");
    for _ in 0..60 { pair.observe(4.0); }
    assert!(!pair.drafts([good, good], false), "a faster batch wins");
}

#[test]
fn rows_go_to_the_slots_whose_drafts_hold() {
    let mut j = verify::Joint::new();
    let (good, bad) = (vec![0.95, 0.9, 0.85], vec![0.3, 0.1, 0.03]);
    assert_eq!(j.depths(&[good.clone(), good.clone()]), [3, 3]);
    let d = j.depths(&[bad.clone(), good.clone()]);
    assert!(d[0] == 0 && d[1] >= 2, "{d:?}");
    // Never more than eight rows, however good the drafts are.
    let d = j.depths(&vec![good.clone(); 4]);
    assert_eq!(d.iter().sum::<usize>(), 4, "{d:?}");
    // With more slots fewer drafts fit. One draft beside seven rows costs more time than it saves, unless the card proves faster.
    for (n, drafts) in [(5, 3), (6, 2), (7, 0)] { assert_eq!(verify::Joint::new().depths(&vec![good.clone(); n]).iter().sum::<usize>(), drafts); }
    let mut fast = verify::Joint::new();
    for _ in 0..60 { fast.observe(7, 8, 19.0); }
    assert_eq!(fast.depths(&vec![good.clone(); 7]).iter().sum::<usize>(), 1);
    // A window at the output limit has no room for drafts.
    assert_eq!(j.depths(&[vec![], good.clone()])[0], 0);
    let tries = (0..64).filter(|_| j.depths(&[bad.clone(), bad.clone()]) == [1, 1]).count();
    assert_eq!(tries, 4, "drafting is retried now and then");
    // Drafting that turns out slow gives way to the plain batch.
    for _ in 0..60 { for r in 3..=8 { j.observe(2, r, 60.0); } j.observe(2, 2, 11.0); }
    assert_eq!(j.depths(&[good.clone(), good.clone()]), [0, 0]);
    // The plain batch is timed again while drafting wins.
    let mut j = verify::Joint::new();
    let plain = (0..200).filter(|_| {
        let d: usize = j.depths(&[good.clone(), good.clone()]).iter().sum();
        j.observe(2, 2 + d, if d == 0 { 11.0 } else { 23.0 });
        d == 0
    }).count();
    assert!((2..=4).contains(&plain), "{plain}");
}

#[test]
fn mtp_batch_fallback_uses_batch_for_multi_slot_and_preserves_outputs() {
    let exec = |fallback: bool, adaptive: bool| -> Vec<RequestEvent> {
        let (mut a, _) = setup(4);
        a.exec.caps.prefill_constraints.max_tokens = 64;
        a.exec.graph.chunk = 64;
        a = a
            .with_batching(true)
            .with_mtp_batch_fallback(fallback)
            .with_mtp_adaptive(adaptive)
            .with_verification(DraftSource::Mtp, 3)
            .unwrap();
        let mut s = a.scheduler().unwrap();
        for i in 1..=4u64 {
            s.submit(NewRequest::new(i, vec![i as u32, (i + 10) as u32], 8), 0)
                .unwrap();
        }
        run(&mut a, &mut s)
    };
    let baseline: Vec<(u64, u32)> = exec(false, false)
        .into_iter()
        .filter_map(|e| match e {
            RequestEvent::Token { request_id, token, .. } => Some((request_id, token)),
            _ => None,
        })
        .collect();
    let batched: Vec<(u64, u32)> = exec(true, true)
        .into_iter()
        .filter_map(|e| match e {
            RequestEvent::Token { request_id, token, .. } => Some((request_id, token)),
            _ => None,
        })
        .collect();
    // Group by request_id since tick ordering across requests can differ between verify and batch.
    let by_req = |v: &[(u64, u32)]| -> Vec<Vec<u32>> {
        let mut g = vec![Vec::new(); 4];
        for &(rid, tok) in v {
            g[(rid - 1) as usize].push(tok);
        }
        g
    };
    assert_eq!(
        by_req(&baseline),
        by_req(&batched),
        "MTP batch fallback + adaptive must match outputs exactly"
    );
}

#[path = "park_tests.rs"]
mod park_tests;
#[path = "mark_tests.rs"]
mod mark_tests;

pub(super) fn head_setup(n: usize) -> (Adapter<Cpu>, Scheduler) {
    let a = Adapter::new(Cpu {
        held: Held::default(), open: None, deny: None, bad_top: None, states: vec![vec![]; n], fail: false, top_calls: 0, chunk: 4096
    }).unwrap();
    let s = a.scheduler().unwrap();
    (a,s)
}

fn prompt(id: u32) -> Vec<u32> {
    let mut v=vec![1;746];
    v[629]=7;
    v[740]=id;
    v
}

#[test]
fn head_keeps_wy_groups() {
    // Scans of 16 and 32 rows, packed kernels of 64.
    for len in [738,740,743,745,746,764,774,777,779,4096] {
        for g in [16,32,64] {
            let groups=|start:usize,end:usize| (start..end).step_by(g).map(|i|i..(i+g).min(end)).collect::<Vec<_>>();
            let split=|n|[groups(0,n),groups(n,len)].concat();
            assert_ne!(split(630),groups(0,len));
            assert_eq!(split(624)==groups(0,len),g==16);
            assert_eq!(split(608)==groups(0,len),g!=64);
            assert_eq!(split(576),groups(0,len));
        }
    }
}

#[test]
fn shared_head_is_exact_salted_and_reusable() {
    let (a, mut s) = head_setup(1);
    let mut a = a.with_parking(1, 4096).unwrap().with_shared_head(7).unwrap();
    assert_eq!(request(&mut a, &mut s, prompt(4), 1), 0);
    assert_eq!(request(&mut a, &mut s, prompt(5), 1), 512);
    assert_eq!(request(&mut a, &mut s, [prompt(5),vec![6]].concat(), 1), 746);
    assert_eq!(request(&mut a, &mut s, prompt(4)[..570].to_vec(), 1), 0);
    assert_eq!(request(&mut a, &mut s, prompt(3), 2), 0);
    assert_eq!(request(&mut a, &mut s, {let mut v=prompt(3);v[0]=2;v}, 1), 0);
    assert_eq!(request(&mut a, &mut s, prompt(2), 1), 512);
}

#[test]
fn shared_head_replay_matches_full() {
    for clients in [1, 8] {
        let replay = |enabled| {
            let (a, mut s) = head_setup(4);
            let mut a = a.with_parking(2, 4096).unwrap();
            if enabled { a = a.with_shared_head(7).unwrap(); }
            request(&mut a, &mut s, prompt(0), 1);
            for i in 0..clients {
                let mut req = NewRequest::new(i+1, prompt(i as u32+1), 3);
                req.cache_salt = Some(CacheSalt(1));
                s.submit(req, 0).unwrap();
            }
            let events = run(&mut a, &mut s);
            let hits = events.iter().filter(|e| matches!(e, RequestEvent::Admitted { cached_prefix_tokens: 512, .. })).count();
            assert_eq!(hits, if enabled {clients as usize} else {0});
            let tokens: Vec<_> = events.into_iter().filter_map(|e| match e {
                RequestEvent::Token { request_id, token, .. } => Some((request_id, token)),
                _ => None
            }).collect();
            assert_eq!(tokens.len(), clients as usize * 3);
            tokens
        };
        assert_eq!(replay(false), replay(true));
    }
}

#[test]
fn a_head_hit_moves_the_long_passes_behind_it() {
    for enabled in [false, true] {
        let (a, _) = head_setup(4);
        let mut a = a.with_parking(2, 4096).unwrap();
        if enabled { a = a.with_shared_head(7).unwrap(); }
        a.kv.context = 16384;
        let mut s = a.scheduler().unwrap();
        request(&mut a, &mut s, prompt(0), 1);
        let mut ids = prompt(1);
        ids.resize(8709, 2);
        let mut req = NewRequest::new(1, ids, 1);
        req.cache_salt = Some(CacheSalt(1));
        s.submit(req, 0).unwrap();
        for (step, end) in (if enabled { [4608, 8704, 8709] } else { [4096, 8192, 8709] }).into_iter().enumerate() {
            a.tick(&mut s, &VirtualClock::new(step as u64 + 1)).unwrap();
            assert_eq!(a.exec.graph.states.iter().map(Vec::len).max(), Some(end));
        }
        run(&mut a, &mut s);
    }
}

#[test]
fn tool_switch_replay_keeps_both_branches() {
    for clients in [1, 8] {
        let replay = |count| {
            let (a, _) = head_setup(4);
            let mut a = if count <= 2 {
                let mut a = if count == 0 { a.with_dynamic_parking(4096).unwrap() }
                    else { a.with_budgeted_parking(16, 4096).unwrap() };
                a.kv.park.auto.as_mut().unwrap().mock_free = Some(if count == 2 { 0 } else { 1 << 30 });
                a
            } else { a.with_parking(count,4096).unwrap() };
            let mut s = a.scheduler().unwrap();
            let mut hits = 0;
            let mut out = vec![];
            for phase in 0..3 {
                for client in 0..clients {
                    let mut ids = vec![client as u32 + 1, if phase==1 { 2 } else { 1 }, 4];
                    if phase == 2 { ids.push(5); }
                    s.submit(NewRequest::new(client+1, ids, 1), 0).unwrap();
                }
                for event in run(&mut a, &mut s) {
                    match event {
                        RequestEvent::Admitted { cached_prefix_tokens, .. } => {
                            if phase == 2 && cached_prefix_tokens == 3 { hits+=1; }
                            else { assert_eq!(cached_prefix_tokens,0); }
                        }
                        RequestEvent::Token { request_id,token,.. } => out.push((request_id,token)),
                        _ => {}
                    }
                }
            }
            out.sort();
            (hits,out)
        };
        let (old,x) = replay(8);
        let (new,y) = replay(16);
        let (dynamic,z) = replay(0);
        let (budgeted, normal) = replay(1);
        let (limited, pressure) = replay(2);
        assert_eq!(budgeted, new);
        assert_eq!(normal, y);
        assert_eq!(pressure, y);
        assert!(limited <= budgeted);
        assert_eq!(dynamic,new);
        assert_eq!(z,y);
        assert_eq!(x,y);
        assert_eq!(x.len(),clients as usize * 3);
        assert_eq!(new,clients);
        if clients==8 { assert!(old < new); } else { assert_eq!(old,new); }
        eprintln!("REPLAY {clients} {old} {new}");
    }
}

#[test]
fn kv_pressure_rejects_only_one_before_submission() {
    for n in [1, 8] {
        let (mut a, mut s) = setup(n);
        a.exec.graph.deny = Some(Deny::All);
        for i in 0..n {
            s.submit(NewRequest::new(i as u64 + 1, vec![1 + i as u32], 1), 0).unwrap();
        }
        a.tick(&mut s, &VirtualClock::new(1)).unwrap();
        assert!(a.exec.graph.states.iter().all(Vec::is_empty));
        assert_eq!(s.drain_events().into_iter().filter(|e| matches!(e, RequestEvent::Failed { .. })).count(), 1);
        assert!(a.failure().is_none());
        a.exec.graph.deny = None;
        let events = run(&mut a, &mut s);
        assert_eq!(events.iter().filter(|e| matches!(e, RequestEvent::Finished { .. })).count(), n-1);
        request(&mut a, &mut s, vec![1, 2], 99);
    }
}

#[test]
fn optional_kv_pressure_matches_raw_and_never_opens_verify() {
    for n in [1, 8] {
        let simulate = |pressure| {
            let (mut a, _) = setup(n);
            a.exec.graph.chunk = 64;
            a.exec.caps.prefill_constraints.max_tokens = 64;
            a = a.with_batching(true);
            if pressure {
                a = a.with_verification(DraftSource::Mtp, 3).unwrap();
                a.exec.graph.deny = Some(Deny::Drafts);
            }
            let mut s = a.scheduler().unwrap();
            for i in 1..=n {
                s.submit(NewRequest::new(i as u64, vec![i as u32], 12), 0).unwrap();
            }
            let events = run(&mut a, &mut s);
            assert!(!s.take_observations().into_iter().any(|e|
                matches!(e, Observation::Step(ref st) if st.verify_rows > 0)));
            let tokens: Vec<_> = events.into_iter().filter_map(|e| match e {
                RequestEvent::Token { request_id, token, .. } => Some((request_id, token)),
                _ => None,
            }).collect();
            assert_eq!(tokens.len(), n * 12);
            (tokens, a.exec.graph.states)
        };
        assert_eq!(simulate(true), simulate(false));
    }
}

#[test]
fn one_full_slot_keeps_seven_decoding_peers_intact() {
    let (mut a, _) = setup(8);
    a.exec.graph.chunk = 64;
    a.exec.caps.prefill_constraints.max_tokens = 64;
    a = a.with_batching(true);
    let mut s = a.scheduler().unwrap();
    for i in 1..=8 {
        s.submit(NewRequest::new(i, vec![i as u32], 24), 0).unwrap();
    }
    // Cold prompts enter serially. Wait for all eight live decode states.
    for tick in 1..=16 {
        a.tick(&mut s, &VirtualClock::new(tick)).unwrap();
        let _ = s.drain_events();
        if a.exec.graph.states.iter().all(|v| !v.is_empty()) { break; }
    }
    let before = a.exec.graph.states.clone();
    assert!(before.iter().all(|v| !v.is_empty()));
    let denied = a.kv.slots[4].lease.unwrap().request;
    a.exec.graph.deny = Some(Deny::Slot(4));
    a.tick(&mut s, &VirtualClock::new(17)).unwrap();
    let events = s.drain_events();
    assert!(events.iter().any(|e| matches!(e, RequestEvent::Failed {
        request_id, error: RequestError::KvCapacity { retryable: true }, ..
    } if *request_id == denied)));
    assert_eq!(before, a.exec.graph.states);
    let events = run(&mut a, &mut s);
    assert_eq!(events.iter().filter(|e| matches!(e, RequestEvent::Finished { .. })).count(), 7);
    for (i, mut expected) in before.into_iter().enumerate() {
        if i != 4 {
            while expected.len() < 24 {
                expected.push(expected.iter().sum::<u32>() % 16);
            }
        }
        assert_eq!(a.exec.graph.states[i], expected);
    }
}

pub(super) fn pressure_fixture(n: usize) -> (Adapter<Cpu>, Scheduler) {
    let (mut a, _) = head_setup(n);
    a.kv.context = 16384;
    a = a.with_pressure_spill().with_batching(true)
        .with_verification(DraftSource::Mtp, 3).unwrap();
    let mut s = a.scheduler().unwrap();
    for i in 0..n {
        s.submit(NewRequest::new(i as u64 + 1, vec![i as u32 + 1; 9201], 8), 0).unwrap();
    }
    (a, s)
}

#[test]
fn active_spill_preserves_b1_b8_outputs_and_history() {
    for n in [1, 8] {
        let simulate = |pressure| {
            let (mut a, mut s) = pressure_fixture(n);
            if pressure { a.exec.graph.deny = Some(Deny::Above(8192)); }
            let mut tokens = vec![];
            let mut spilled = false;
            for t in 1..=250 {
                a.tick(&mut s, &VirtualClock::new(t)).unwrap();
                if a.kv.pressure.queue.len() == n && !spilled {
                    assert_eq!(a.exec.graph.states.iter().all(Vec::is_empty), n > 1);
                    a.exec.graph.deny = None;
                    spilled = true;
                }
                for e in s.drain_events() {
                    match e {
                        RequestEvent::Token {request_id, token, ..} => tokens.push((request_id, token)),
                        RequestEvent::Failed {..} => panic!("{e:?}"),
                        _ => {}
                    }
                }
                if !s.has_pending_work() {break}
            }
            assert_eq!(spilled, pressure);
            assert!(a.kv.pressure.queue.is_empty());
            assert_eq!(tokens.len(), n*8);
            tokens.sort_by_key(|x| x.0);
            (tokens, a.exec.graph.states)
        };
        assert_eq!(simulate(true), simulate(false));
    }
}

#[test]
fn spill_timeout_and_cancel_invalidate_trimmed_prefix() {
    for cancel in [false,true] {
        let (mut a, mut s) = pressure_fixture(1);
        a.exec.graph.deny = Some(Deny::Above(8192));
        for tick in 1..=3 {a.tick(&mut s,&VirtualClock::new(tick)).unwrap();}
        let id=a.kv.pressure.queue[0].lease.request;
        if cancel {
            a.cancel(&mut s,id,CancelReason::ClientDisconnect,&VirtualClock::new(5));
        } else {
            a.tick(&mut s,&VirtualClock::new(4)).unwrap();
            a.tick(&mut s,&VirtualClock::new(3_000_000_005)).unwrap();
        }
        assert!(a.kv.pressure.queue.is_empty());
        assert!(a.kv.slots[0].ids.is_empty());
        assert!(a.failure().is_none());
        let _=s.drain_events();
        a.exec.graph.deny=None;
        request(&mut a,&mut s,vec![1,2],9);
    }
}

impl Cpu {
    pub(super) fn threshold(&mut self, cap: usize) {
        self.deny = Some(Deny::Above(cap));
    }
}

#[path = "fuzz_tests.rs"]
mod fuzz_tests;
#[path = "fuzz_kv_tests.rs"]
mod fuzz_kv_tests;
#[path = "room_tests.rs"]
mod room_tests;
