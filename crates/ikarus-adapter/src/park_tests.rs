use super::*;
#[test]
fn complete_prefix_after_eviction() {
    for wait in [0, 2] {
        for reverse in [false, true] {
            for run in 0..2 {
                let suffix = [
                    [977, 879, 803, 790, 881, 788, 820, 812],
                    [977, 863, 803, 790, 881, 788, 820, 803],
                ][run];
                let lengths = [
                    [28, 81, 117, 71, 41, 47, 25, 35],
                    [28, 81, 117, 71, 41, 47, 25, 6],
                ][run];
                for (slots, delay, agents) in [(4, 0, 1), (4, 0, 8), (4, 1, 8), (8, 1, 8)] {
                    let mut baseline = None;
                    for park in [false, true] {
                        let mut output = Vec::new();
                        let mut reused = 0;
                        let mut a = Adapter::new(Cpu {
                            held: Held { wait, ..Default::default() }, open: None,
                            deny: None, bad_top: None,
                            states: vec![vec![]; slots],
                            fail: false,
                            top_calls: 0,
                            chunk: 4096,
                        })
                        .unwrap()
                        .with_batching(true);
                        if park {
                            a = a.with_parking(8, 128 << 20).unwrap();
                        }
                        let mut s = a.scheduler().unwrap();
                        let mut first = vec![];
                        let mut ready = vec![];
                        let mut hits = 0;
                        let mut returns = 0;

                        let dims = [
                            (774, 32),
                            (777, [59, 43][run]),
                            (745, 25),
                            (740, 27),
                            (779, 59),
                            (738, 27),
                            (764, 41),
                            (743, [35, 26][run]),
                        ];
                        for j in 0..agents {
                            let i = if reverse { 7 - j } else { j };
                            let (n, t) = dims[i];
                            let r = NewRequest::new(i as u64 + 1, vec![i as u32 + 1; n], t);
                            first.push((s.submit(r, 0).unwrap(), i + 1));
                        }
                        for tick in 1..500 {
                            a.tick(&mut s, &VirtualClock::new(tick)).unwrap();
                            for ev in s.drain_events() {
                                match ev {
                                    RequestEvent::Token {
                                        request_id, token, ..
                                    } => output.push((request_id, token)),
                                    RequestEvent::Finished { request_id, .. }
                                        if first.iter().any(|x| x.0 == request_id) =>
                                    {
                                        let i = first.iter().find(|x| x.0 == request_id).unwrap().1;
                                        let slot =
                                            a.kv.slots
                                                .iter()
                                                .find(|x| x.ids.first() == Some(&(i as u32)))
                                                .unwrap();
                                        assert!(slot.lease.is_none());
                                        let mut ids = slot.ids.clone();
                                        assert!(ids.len() < suffix[i - 1]);
                                        ids.resize(suffix[i - 1], 11);
                                        ready.push((tick + delay, i, ids));
                                    }
                                    RequestEvent::Admitted {
                                        request_id,
                                        cached_prefix_tokens,
                                        ..
                                    } if !first.iter().any(|x| x.0 == request_id) => {
                                        returns += 1;
                                        reused += cached_prefix_tokens;
                                        hits += usize::from(cached_prefix_tokens > 0);
                                    }
                                    RequestEvent::Failed { .. } => panic!("failure"),
                                    _ => {}
                                }
                            }
                            while ready.first().is_some_and(|x| x.0 <= tick) {
                                let (_, i, ids) = ready.remove(0);
                                let req = NewRequest::new(i as u64, ids, lengths[i - 1]);
                                s.submit(req, tick).unwrap();
                            }
                            if !s.has_pending_work() && ready.is_empty() {
                                break;
                            }
                        }
                        assert_eq!(returns, agents);
                        assert!(!s.has_pending_work());
                        let pool = &a.kv.park;
                        println!("wait={wait} reverse={reverse} run={run} slots={slots} delay={delay} agents={agents} park={park} hits={hits} reused={reused} saves={} loads={} output={}",pool.saves,pool.loads,output.len());
                        if agents <= slots {
                            assert_eq!((pool.saves, pool.loads), (0, 0));
                        }
                        if park || agents <= slots {
                            assert_eq!(hits, agents)
                        } else {
                            assert_eq!(hits, 0)
                        }
                        // Independent requests can interleave differently. Stable sort retains token order.
                        output.sort_by_key(|x| x.0);
                        if let Some(ref expected) = baseline {
                            assert_eq!(expected, &output)
                        } else {
                            baseline = Some(output)
                        }
                    }
                }
            }
        }
    }
}
// Seed a single host image using real scheduler admission on a single slot.
fn displaced(bytes: usize) -> (Adapter<Cpu>, Scheduler) {
    let (a, mut s) = setup(1);
    let mut a = a.with_parking(1, bytes).unwrap();
    for i in 1..=2 {
        let mut req = NewRequest::new(i, vec![i as u32; 4], 1);
        req.cache_salt = Some(CacheSalt(42));
        s.submit(req, 0).unwrap();
    }
    // The second request displaces the first under load. The third one comes after a quiet
    // period and finds the only image taken.
    run(&mut a, &mut s);
    a.kv.park.busy = None;
    s.submit(NewRequest::new(3, vec![3; 4], 1), 2).unwrap();
    run(&mut a, &mut s);
    (a, s)
}
#[test]
fn isolated_salt_budget_and_strict_prefix() {
    let (mut a, mut s) = displaced(16);
    assert_eq!(a.kv.park.saves, 1);
    assert_eq!(request(&mut a, &mut s, vec![1; 5], 41), 0);
    assert_eq!(request(&mut a, &mut s, vec![1; 4], 42), 0);
    assert_eq!(request(&mut a, &mut s, vec![1, 1, 1, 2, 1], 42), 0);
    assert_eq!(request(&mut a, &mut s, vec![1; 5], 42), 4);
    assert_eq!(a.kv.park.loads, 1);
    let (mut a, mut s) = displaced(15);
    assert_eq!(request(&mut a, &mut s, vec![1; 5], 42), 0);
    assert_eq!(a.kv.park.saves, 0);
}
#[test]
fn partial_restore_quarantines_before_execution() {
    let (mut a, mut s) = displaced(16);
    let mut r = NewRequest::new(1, vec![1; 5], 1);
    r.cache_salt = Some(CacheSalt(42));
    s.submit(r, 0).unwrap();
    a.exec.graph.fail = true;
    for n in 1..=2 {
        assert!(matches!(
            a.tick(&mut s, &VirtualClock::new(n)),
            Err(SchedulerError::EngineFaulted)
        ));
        assert!(!s
            .drain_events()
            .iter()
            .any(|e| matches!(e, RequestEvent::Token { .. })));
    }
}

#[test]
fn denied_restore_never_publishes_stale_ids() {
    let (mut a, mut s) = displaced(16);
    let mut r = NewRequest::new(1, vec![1; 5], 1);
    r.cache_salt = Some(CacheSalt(42));
    s.submit(r, 0).unwrap();
    a.exec.graph.deny = Some(Deny::Slot(0));
    a.tick(&mut s, &VirtualClock::new(1)).unwrap();
    assert!(s.drain_events().iter().any(|e| matches!(e, RequestEvent::Failed {
        error: RequestError::KvCapacity { retryable: true }, .. })));
    assert!(a.kv.slots[0].ids.is_empty());
    a.exec.graph.deny = None;
    assert_eq!(request(&mut a, &mut s, vec![1; 5], 42), 4);
}

// Finish one conversation per slot, then return the prompts of their next turns.
fn conversations(slots: usize, images: usize, bytes: usize) -> (Adapter<Cpu>, Scheduler, Vec<Vec<u32>>) {
    let (a, _) = setup(slots);
    let mut a = a.with_batching(true).with_parking(images, bytes).unwrap();
    let mut s = a.scheduler().unwrap();
    for i in 1..=slots {
        s.submit(NewRequest::new(i as u64, vec![i as u32; 4], 6), 0).unwrap();
    }
    run(&mut a, &mut s);
    let next = (1..=slots as u32)
        .map(|i| {
            let slot = a.kv.slots.iter().find(|x| x.ids.first() == Some(&i)).unwrap();
            [&slot.ids[..], &[i, 0]].concat()
        })
        .collect();
    (a, s, next)
}
pub(super) fn cached(events: &[RequestEvent], id: RequestId) -> usize {
    events
        .iter()
        .find_map(|e| match e {
            RequestEvent::Admitted { request_id, cached_prefix_tokens, .. } if *request_id == id => {
                Some(*cached_prefix_tokens)
            }
            _ => None,
        })
        .unwrap()
}

// A cold request displaces the oldest conversation while that one is waiting right behind it.
#[test]
fn displaced_state_is_found_in_the_same_admission() {
    for slots in [2, 4, 8] {
        for cold in 1..slots {
            let (mut a, mut s, next) = conversations(slots, 16, 1 << 20);
            for i in 0..cold {
                s.submit(NewRequest::new(50, vec![20 + i as u32; 5], 6), 1).unwrap();
            }
            let ids: Vec<_> = next[..slots - cold]
                .iter()
                .map(|p| s.submit(NewRequest::new(60, p.clone(), 6), 1).unwrap())
                .collect();
            let events = run(&mut a, &mut s);
            for (id, p) in ids.into_iter().zip(&next) {
                assert_eq!(cached(&events, id), p.len() - 2, "slots {slots} cold {cold}");
            }
            for slot in 0..slots {
                assert_eq!(a.kv.slots[slot].ids, a.exec.graph.states[slot]);
            }
        }
    }
}

// Alone, a cold request may use a free image but must not push out a parked conversation.
#[test]
fn lone_request_parks_only_into_free_room() {
    let (mut a, mut s, next) = conversations(2, 1, 1 << 20);
    a.kv.park.busy = None; // quiet period
    assert_eq!(request_plain(&mut a, &mut s, vec![9; 5]), 0);
    assert_eq!(a.kv.park.saves, 1);
    assert_eq!(request_plain(&mut a, &mut s, vec![10; 5]), 0);
    assert_eq!(a.kv.park.saves, 1);
    assert_eq!(request_plain(&mut a, &mut s, next[0].clone()), next[0].len() - 2);
}
fn request_plain(a: &mut Adapter<Cpu>, s: &mut Scheduler, ids: Vec<u32>) -> usize {
    let id = s.submit(NewRequest::new(1, ids, 1), 0).unwrap();
    cached(&run(a, s), id)
}

// Without room for the image the waiting request must still run, from the start.
#[test]
fn unsaved_displaced_state_falls_back_to_a_cold_start() {
    let (mut a, mut s, next) = conversations(2, 16, 8);
    s.submit(NewRequest::new(50, vec![20; 5], 6), 1).unwrap();
    let id = s.submit(NewRequest::new(60, next[0].clone(), 6), 1).unwrap();
    assert_eq!(cached(&run(&mut a, &mut s), id), 0);
    assert_eq!(a.kv.park.saves, 0);
}

// The first request of a new round comes alone, the only image holds an outdated state.
#[test]
fn lone_first_request_of_a_round_keeps_the_newer_state() {
    let (mut a, mut s, next) = conversations(2, 1, 1 << 20);
    for i in 0..2 {
        assert_eq!(request_plain(&mut a, &mut s, vec![9 + i; 5]), 0);
    }
    assert_eq!(a.kv.park.saves, 2);
    assert_eq!(request_plain(&mut a, &mut s, next[1].clone()), next[1].len() - 2);
}

// A free image slot is insufficient if the byte budget only fits one snapshot.
#[test]
fn quiet_parking_respects_remaining_bytes() {
    for slots in [1, 8] {
        for budget in [16, 31, 32] {
            for recent in [false, true] {
                let (a, mut s) = setup(slots);
                let mut a = a.with_dynamic_parking(64).unwrap();
                let cap = a.kv.park.auto.as_mut().unwrap();
                cap.fixed_count = Some(16);
                cap.mock_free = Some((512 << 20) + 8 * budget);
                // Fill all slots, then park the oldest four-token (16-byte) state.
                for i in 1..=slots + 1 {
                    assert_eq!(request(&mut a, &mut s, vec![i as u32; 4], 42), 0);
                }
                assert_eq!(a.kv.park.saves, 1);
                let now = std::time::Instant::now();
                a.kv.park.busy = Some(if recent { now } else { now - capacity::MEMORY });
                assert_eq!(request(&mut a, &mut s, vec![99; 4], 42), 0);
                let saves = a.kv.park.saves;
                let hit = request(&mut a, &mut s, vec![1; 5], 42);
                let expected = match (recent, budget >= 32) {
                    (_, true) => (2, 4),
                    (true, false) => (2, 0),
                    (false, false) => (1, 4),
                };
                assert_eq!((saves, hit), expected, "B{slots} budget={budget} recent={recent}");
            }
        }
    }
}
