//! Randomised schedules against an independent oracle. No GPU.
use super::*;
use ikarus_sampler::SamplingRng;
use std::collections::BTreeMap;

struct Rng(SamplingRng);
impl Rng {
    fn n(&mut self, n: usize) -> usize { (self.0.next_u64() % n as u64) as usize }
    fn p(&mut self, percent: usize) -> bool { self.n(100) < percent }
}
struct Want { prompt: Vec<u32>, max: usize, spec: SamplingSpec, seed: u64, stop: StopPolicy,
              got: Vec<u32>, admitted: bool, done: Option<RequestEvent>, cancelled: bool }

/// Same toy model as Cpu, evaluated on the full history.
fn oracle(w: &Want) -> (Vec<u32>, bool) {
    let mut h = w.prompt.clone();
    let mut out = vec![];
    while out.len() < w.max {
        let mut logits = vec![0.; 16];
        logits[h.iter().sum::<u32>() as usize % 16] = 10.;
        let t = ikarus_sampler::sample(&logits, &w.spec, &h, w.seed, out.len() as u32, None).unwrap().token;
        if w.stop.eos_tokens.contains(&t) { return (out, true); }
        if w.stop.stop_sequences.iter().any(|q| {
            let mut g = out.clone(); g.push(t); g.ends_with(q)
        }) { return (out, true); }
        out.push(t); h.push(t);
    }
    (out, false)
}

fn round(seed: u64) -> (usize, usize) {
    let mut r = Rng(SamplingRng::from_seed(seed));
    let slots = 1 + r.n(8);
    let chunk = [4, 16, 64, 256][r.n(4)];
    let big = r.p(10);
    let mut a = Adapter::new(Cpu { held: Held { wait: r.n(4), short: [0, 2, 70][r.n(3)], ..Default::default() }, open: None, bad_top: None, states: vec![vec![]; slots], deny: None,
        fail: false, top_calls: 0, chunk }).unwrap();
    a = a.with_batching(r.p(80));
    let mut mode = format!("slots={slots} chunk={chunk} batch={}", a.exec.batch);
    match r.n(5) {
        0 => { a = a.with_offload(1 + r.n(4), if big { 300 } else { 1 << 20 }).unwrap(); mode += " offload"; }
        1 | 2 => { a = a.with_parking(1 + r.n(4), 1 << 20).unwrap(); mode += " park";
            if r.p(50) { a = a.with_shared_head(7).unwrap(); mode += " head"; } }
        _ => {}
    }
    if r.p(50) { a = a.with_turn_marks(1 + r.n(20)); mode += " marks"; }
    if a.kv.ram.limit == 0 && r.p(60) {
        let src = if r.p(50) { DraftSource::Lookup } else { DraftSource::Mtp };
        a = a.with_verification(src, 1 + r.n(7)).unwrap()
            .with_mtp_batch_fallback(r.p(50)).with_mtp_adaptive(r.p(50));
        mode += &format!(" verify={src:?}");
    }
    let pressure = r.p(40);
    if pressure && a.kv.ram.limit == 0 && r.p(50) { a = a.with_pressure_spill(); mode += " spill"; }
    mode += &format!(" wait={} short={}", a.exec.graph.held.wait, a.exec.graph.held.short);
    let mut s = a.scheduler().unwrap();
    let mut want: BTreeMap<RequestId, Want> = BTreeMap::new();
    let mut histories: Vec<Vec<u32>> = vec![];
    let total = 5 + r.n(40);
    let mut made = 0;
    let mut idle = 0;
    for t in 1..20_000u64 {
        while made < total && r.p(40) {
            made += 1;
            let mut prompt = if !histories.is_empty() && r.p(60) {
                histories[r.n(histories.len())].clone()
            } else {
                let root = r.n(3) as u32;
                let mut v = vec![root; [1, 2, 63, 64, 65, 130][r.n(6)]];
                if v.len() > 100 { v[99] = 7; }
                v
            };
            let extra = if r.p(30) { 80 } else { 4 };
            for _ in 0..r.n(extra) { prompt.push(r.n(16) as u32); }
            if prompt.is_empty() { prompt.push(1); }
            prompt.truncate(480);
            let room = 512 - prompt.len();
            let mut q = NewRequest::new(made as u64, prompt.clone(), if r.p(5) { room } else { 1 + r.n(20) });
            q.max_new_tokens = q.max_new_tokens.min(60.min(room));
            if r.p(5) { q.max_new_tokens = room; }
            q.seed = r.n(1000) as u64;
            if r.p(30) { q.sampling.temperature = 2.5; q.sampling.logprobs = r.p(50); }
            if r.p(20) { q.sampling.repetition_penalty = 1.3; q.sampling.penalty_last_n = r.n(70); }
            if r.p(30) { q.stop.eos_tokens.push(r.n(16) as u32); }
            if r.p(30) { q.stop.stop_sequences.push((0..1 + r.n(3)).map(|_| r.n(16) as u32).collect()); }
            if r.p(20) { q.priority = Priority(r.n(256) as u8); }
            let w = Want { prompt, max: q.max_new_tokens, spec: q.sampling.clone(), seed: q.seed, stop: q.stop.clone(),
                got: vec![], admitted: false, done: None, cancelled: false };
            let id = s.submit(q, t).unwrap_or_else(|e| panic!("{seed} {mode} {e:?}"));
            want.insert(id, w);
        }
        if pressure {
            a.exec.graph.deny = if r.p(10) {
                Some(match r.n(3) { 0 => Deny::Above(r.n(400)), 1 => Deny::Slot(r.n(slots)), _ => Deny::Drafts })
            } else { None };
        }
        if r.p(4) && !want.is_empty() {
            let ids: Vec<_> = want.keys().copied().collect();
            let id = ids[r.n(ids.len())];
            let ack = a.cancel(&mut s, id, CancelReason::ClientDisconnect, &VirtualClock::new(t));
            if !matches!(ack, CancelAck::AlreadyTerminal) { want.get_mut(&id).unwrap().cancelled = true; }
        }
        let step = a.tick(&mut s, &VirtualClock::new(t)).unwrap_or_else(|e| panic!("{seed} {mode} t={t} {e:?} {:?}", a.failure()));
        assert!(a.exec.rows.is_empty() && a.exec.graph.open.is_none());
        for e in s.drain_events() {
            let w = want.get_mut(&e.request_id()).unwrap();
            assert!(w.done.is_none(), "{seed} {mode} event after terminal {e:?}");
            match &e {
                RequestEvent::Token { token, generated_index, .. } => {
                    assert_eq!(*generated_index as usize, w.got.len(), "{seed} {mode}");
                    w.got.push(*token);
                }
                RequestEvent::Admitted { .. } => { assert!(!w.admitted); w.admitted = true; }
                RequestEvent::Queued { .. } => {}
                _ => {
                    if matches!(e, RequestEvent::Finished { .. }) { histories.push([&w.prompt[..], &w.got].concat()); }
                    w.done = Some(e);
                }
            }
        }
        for (i, slot) in a.kv.slots.iter().enumerate() {
            assert!(a.exec.graph.states[i].starts_with(&slot.ids), "{seed} {mode} t={t} slot {i} ids ahead of device");
            if a.exec.graph.held.holds(i) { continue; }
            assert!(slot.reservation.is_none() && slot.staged.is_none(), "{seed} {mode} leaked reservation");
        }
        if made == total && !s.has_pending_work() { break; }
        idle = if step.is_none() && s.has_pending_work() { idle + 1 } else { 0 };
        assert!(idle < 50, "{seed} {mode} t={t} livelock {:?}", s.snapshot());
    }
    assert!(!s.has_pending_work(), "{seed} {mode} starved");
    assert!(a.kv.slots.iter().all(|x| x.lease.is_none()), "{seed} {mode} slot leak");
    assert_eq!((a.kv.ram.used, a.kv.ram.saved.len()), (0, 0), "{seed} {mode}");
    let (mut full, mut failed) = (0, 0);
    for (id, w) in &want {
        let (exp, stopped) = oracle(w);
        match w.done.as_ref().unwrap_or_else(|| panic!("{seed} {mode} {id} no terminal")) {
            RequestEvent::Finished { reason, usage, .. } => {
                assert_eq!(w.got, exp, "{seed} {mode} request {id} differs");
                assert_eq!(*reason == FinishReason::Stop, stopped, "{seed} {mode} {id}");
                assert_eq!((usage.generated_tokens, usage.prompt_tokens), (exp.len(), w.prompt.len()));
                full += 1;
            }
            e => {
                assert!(exp.starts_with(&w.got), "{seed} {mode} {id} partial differs");
                if !matches!(e, RequestEvent::Cancelled { .. }) {
                    assert!(pressure, "{seed} {mode} unexpected {e:?}");
                    failed += 1;
                } else { assert!(w.cancelled); }
            }
        }
    }
    (full, failed)
}

#[test]
fn random_schedules_match_oracle() {
    let n: u64 = std::env::var("FUZZ_N").ok().and_then(|x| x.parse().ok()).unwrap_or(300);
    let base: u64 = std::env::var("FUZZ_BASE").ok().and_then(|x| x.parse().ok()).unwrap_or(0);
    let (mut full, mut failed, mut bad) = (0, 0, 0);
    for seed in base..base + n {
        match std::panic::catch_unwind(|| round(seed)) {
            Ok((x, y)) => { full += x; failed += y; }
            Err(_) => { bad += 1; if bad > 8 { break; } }
        }
    }
    eprintln!("rounds {n}, finished {full}, capacity failures {failed}, bad {bad}");
    assert_eq!(bad, 0);
}
