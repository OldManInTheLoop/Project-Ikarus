//! Idle pages, failed host allocations and heads longer than one chunk.
use super::fuzz_kv_tests::{device, Dev};
use super::*;

/// (cached tokens, output) or None after a retryable capacity error.
fn ask(a: &mut Adapter<Dev>, s: &mut Scheduler, ids: Vec<u32>, now: &mut u64) -> Option<(usize, Vec<u32>)> {
    let id = s.submit(NewRequest::new(1, ids, 4), *now).unwrap();
    let (mut cached, mut out) = (0, vec![]);
    for _ in 0..100 {
        *now += 1_000_000;
        a.tick(s, &VirtualClock::new(*now)).unwrap_or_else(|e| panic!("{e:?} {:?}", a.failure()));
        for e in s.drain_events() {
            match e {
                RequestEvent::Admitted { request_id, cached_prefix_tokens, .. } if request_id == id => cached = cached_prefix_tokens,
                RequestEvent::Token { request_id, token, .. } if request_id == id => out.push(token),
                RequestEvent::Failed { .. } => return None,
                RequestEvent::Finished { .. } => return Some((cached, out)),
                _ => {}
            }
        }
    }
    panic!("stalled")
}

// The image needs pages that only an idle conversation holds. A cold start may take them.
#[test]
fn parked_restore_reclaims_idle_pages() {
    let mut a = Adapter::new(device(2, 5, 16384)).unwrap().with_batching(true)
        .with_parking(16, 20000).unwrap().with_pressure_spill();
    let mut s = a.scheduler().unwrap();
    let mut t = 0;
    let (x, y) = (vec![1; 9000], vec![2; 9000]);
    for p in [x.clone(), vec![3; 50], y] {
        assert_eq!(ask(&mut a, &mut s, p, &mut t).unwrap().0, 0);
    }
    assert_eq!(a.kv.park.saves, 1);
    // Continue X from its image: prompt, reply and a new turn.
    let slot = a.kv.slots.iter().find(|s| s.ids[0] == 2).unwrap().ids.len();
    assert_eq!(slot, 9003);
    let mut full = x.clone();
    let mut g = device(1, 5, 16384);
    g.step(0, 0, &x[..4096], false).unwrap();
    assert!(g.ensure_room(0, 12288).unwrap());
    g.step(0, 4096, &x[4096..8192], false).unwrap();
    let mut row = g.step(0, 8192, &x[8192..], true).unwrap().unwrap();
    for _ in 0..3 {
        let id = row.logits.iter().position(|v| *v == 1.).unwrap() as u32;
        row = g.step(0, full.len(), &[id], true).unwrap().unwrap();
        full.push(id);
    }
    full.extend([5; 10]);
    let got = ask(&mut a, &mut s, full, &mut t).expect("rejected although idle pages suffice");
    assert_eq!(got.0, 9003);
}

fn failing(mark: bool) -> (Adapter<Dev>, Scheduler) {
    let a = Adapter::new(device(1, 9, 16384)).unwrap().with_batching(true);
    let mut a = if mark { a.with_turn_marks(1) } else { a.with_parking(16, 20000).unwrap() };
    let s = a.scheduler().unwrap();
    a.exec.graph.fail_save = true;
    (a, s)
}

// Saving is optional. Without host memory the server must go on, only without the copy.
#[test]
fn failed_optional_save_keeps_the_engine() {
    for mark in [false, true] {
        let (mut a, mut s) = failing(mark);
        let mut t = 0;
        for id in 1..4 {
            assert_eq!(ask(&mut a, &mut s, vec![id; 100], &mut t).unwrap().0, 0);
        }
        assert_eq!((a.kv.park.saves, a.turn_marks().0), (0, 0));
        a.exec.graph.fail_save = false;
        ask(&mut a, &mut s, vec![9; 100], &mut t).unwrap();
        assert_eq!(a.kv.park.saves + a.turn_marks().0, 1);
    }
}

// The system prompt with tool definitions of real agents is longer than one chunk.
#[test]
fn head_longer_than_one_chunk_is_shared() {
    for head in [500, 4100, 4500, 8192, 9000] {
        let mut a = Adapter::new(device(2, 16, 16384)).unwrap().with_batching(true)
            .with_parking(16, 20000).unwrap().with_shared_head(60).unwrap();
        let mut s = a.scheduler().unwrap();
        let mut t = 0;
        let prompt = |user: u32| {
            let mut v = vec![1; 9500];
            v[head - 1] = 60;
            v[head..].fill(user);
            v
        };
        let mut hits = vec![];
        for user in 2..5 {
            hits.push(ask(&mut a, &mut s, prompt(user), &mut t).unwrap().0);
        }
        assert_eq!(hits[0], 0);
        assert!(hits[1] == hits[2] && hits[1] + 128 > head && hits[1].is_multiple_of(32), "head {head}: {hits:?}");
    }
}

// Agents alternate between system prompts. A one-off never displaces a useful one.
#[test]
fn several_heads_are_shared_and_one_offs_cost_nothing() {
    let mut a = Adapter::new(device(2, 16, 16384)).unwrap().with_batching(true)
        .with_parking(16, 20000).unwrap().with_shared_head(60).unwrap();
    let mut s = a.scheduler().unwrap();
    let (mut t, mut user) = (0, 1000);
    // Only four tokens follow the marker: a very short question.
    let mut go = |head: u32| {
        user += 1;
        let mut v = vec![head; 404];
        v[399] = 60;
        v[400..].fill(user);
        ask(&mut a, &mut s, v, &mut t).unwrap().0
    };
    assert_eq!((go(1), go(1)), (0, 320));
    for h in 2..9 {
        assert_eq!((go(h), go(h), go(h)), (0, 0, 320), "head {h}");
    }
    for h in 100..200 {
        assert_eq!(go(h), 0);
    }
    for h in 1..9 {
        assert_eq!(go(h), 320, "head {h} lost");
    }
    // One more displaces the least recently used.
    assert_eq!((go(9), go(9), go(9)), (0, 0, 320));
    assert_eq!((go(1), go(2), go(3), go(4)), (0, 320, 320, 320));
}

// Tools stand in the first system block, the client's prompt in the second. Share both.
#[test]
fn client_system_prompt_is_shared_after_the_tools() {
    for (tools, system) in [(400, 900), (400, 4000), (400, 5200), (4096, 4400), (4090, 9000)] {
        let tokens = |heads: bool| {
            let mut a = Adapter::new(device(2, 16, 16384)).unwrap().with_batching(true).with_parking(16, 20000).unwrap();
            if heads {
                a = a.with_shared_head(60).unwrap().with_head_block(vec![61, 62, 63]);
            }
            let mut s = a.scheduler().unwrap();
            let (mut t, mut user) = (0, 1000);
            let mut go = |sys: u32| {
                user += 1;
                let mut v = vec![1; tools];
                v[tools - 1] = 60;
                v.extend([61, 62, 63]);
                v.resize(system, sys);
                v[system - 1] = 60;
                v.extend([61, 62, 64, user, user, 60]);
                ask(&mut a, &mut s, v, &mut t).unwrap()
            };
            [2, 3, 2, 2, 3, 3, 4].map(&mut go)
        };
        let (cold, hot) = (tokens(false), tokens(true));
        let cached = hot.each_ref().map(|r| r.0);
        // The tools are shared at once, each system prompt from its third use on.
        let near = |n: usize, end: usize| n + 160 > end && n + 64 <= end && n.is_multiple_of(32);
        assert_eq!(cached[0], 0);
        assert!(near(cached[1], tools) && near(cached[6], tools), "{tools} {system} {cached:?}");
        assert!(near(cached[3], system) && near(cached[5], system), "{tools} {system} {cached:?}");
        assert!(cold.iter().zip(&hot).all(|(a, b)| a.1 == b.1));
    }
}

// Sub agents start together with the same tools and system prompt. One computes them, the others wait for that state.
#[test]
fn agents_that_start_together_share_one_head() {
    for (tools, system, first) in [(9000, 9000, true), (3000, 9000, true), (9000, 9000, false), (1000, 1000, true)] {
        let mut a = Adapter::new(device(4, 16, 16384)).unwrap().with_batching(true)
            .with_parking(16, 20000).unwrap().with_shared_head(60).unwrap().with_head_block(vec![61, 62, 63]);
        let mut s = a.scheduler().unwrap();
        let mut t = 0;
        // Another head came before: nothing is kept on the mere chance any more.
        if !first { ask(&mut a, &mut s, [vec![7; 499], vec![60], vec![8; 200]].concat(), &mut t).unwrap(); }
        let prompt = |user: u32| {
            let mut v = vec![1; tools];
            v[tools - 1] = 60;
            if system > tools {
                v.extend([61, 62, 63]);
                v.resize(system, 2);
                v[system - 1] = 60;
            }
            v.extend([user; 100]);
            v
        };
        let ids: Vec<_> = (100..103).map(|u| s.submit(NewRequest::new(1, prompt(u), 4), t).unwrap()).collect();
        let (mut cached, mut out) = (vec![0; 3], vec![vec![]; 3]);
        for _ in 0..200 {
            t += 1_000_000;
            a.tick(&mut s, &VirtualClock::new(t)).unwrap_or_else(|e| panic!("{e:?} {:?}", a.failure()));
            for e in s.drain_events() {
                match e {
                    RequestEvent::Admitted { request_id, cached_prefix_tokens, .. } => cached[ids.iter().position(|i| *i == request_id).unwrap()] = cached_prefix_tokens,
                    RequestEvent::Token { request_id, token, .. } => out[ids.iter().position(|i| *i == request_id).unwrap()].push(token),
                    RequestEvent::Failed { error, .. } => panic!("{error:?}"),
                    _ => {}
                }
            }
        }
        assert_eq!(cached[0], 0);
        let near = |n: usize| n + 128 > system && n + 64 <= system && n.is_multiple_of(64);
        if system < 2048 { assert_eq!(cached, [0; 3]); } else { assert!(near(cached[1]) && near(cached[2]), "{tools} {system} {first}: {cached:?}"); }
        for (i, u) in (100..103).enumerate() {
            let mut b = Adapter::new(device(1, 16, 16384)).unwrap();
            let mut s = b.scheduler().unwrap();
            assert_eq!(out[i], ask(&mut b, &mut s, prompt(u), &mut 0).unwrap().1);
        }
    }
}

// The one that computes the head goes away: the next one takes over.
#[test]
fn a_cancelled_head_does_not_block_its_followers() {
    let mut a = Adapter::new(device(4, 16, 16384)).unwrap().with_batching(true)
        .with_parking(16, 20000).unwrap().with_shared_head(60).unwrap();
    let mut s = a.scheduler().unwrap();
    let prompt = |user: u32| [vec![1; 8999], vec![60], vec![user; 100]].concat();
    let ids: Vec<_> = (100..103).map(|u| s.submit(NewRequest::new(1, prompt(u), 4), 0).unwrap()).collect();
    let (mut done, mut cached) = (0, vec![]);
    for i in 1..200 {
        a.tick(&mut s, &VirtualClock::new(i * 1_000_000)).unwrap();
        if i == 1 { a.cancel(&mut s, ids[0], CancelReason::ClientCancelled, &VirtualClock::new(i * 1_000_000)); }
        for e in s.drain_events() {
            match e {
                RequestEvent::Admitted { cached_prefix_tokens, .. } => cached.push(cached_prefix_tokens),
                RequestEvent::Finished { request_id, .. } if request_id != ids[0] => done += 1,
                _ => {}
            }
        }
    }
    assert_eq!(done, 2, "{cached:?}");
}

// The peers arrive while the first one is already computing. Its head is long enough to keep it unasked.
#[test]
fn a_long_head_is_kept_at_first_sight_until_bets_fail() {
    let mut a = Adapter::new(device(4, 16, 16384)).unwrap().with_batching(true)
        .with_parking(16, 20000).unwrap().with_shared_head(60).unwrap();
    let mut s = a.scheduler().unwrap();
    let (mut t, mut user) = (0, 1000);
    let mut go = |head: u32| {
        user += 1;
        ask(&mut a, &mut s, [vec![head; 4999], vec![60], vec![user; 100]].concat(), &mut t).unwrap().0
    };
    for h in 100..110 { assert_eq!((go(h), go(h)), (0, 4928), "head {h}"); }
    // Never the same head twice: after the last bet nothing is kept any more, and no proven head is lost.
    for h in 200..230 { assert_eq!(go(h), 0); }
    for h in 106..110 { assert_eq!(go(h), 4928, "head {h} lost"); }
    assert_eq!((go(300), go(300)), (0, 4928));
}

// An idle conversation leaves the VRAM and comes back whole, at its end or at its turn mark, with the same tokens.
#[test]
fn idle_conversations_rest_in_ram_and_come_back() {
    let run = |after: Option<std::time::Duration>, pool: usize, marks: bool| {
        let mut a = Adapter::new(device(2, 12, 16384)).unwrap().with_batching(true).with_pressure_spill();
        if after.is_some() || pool > 0 { a = a.with_rest(after); }
        if marks { a = a.with_turn_marks(1); }
        a.exec.graph.pool = pool;
        let mut s = a.scheduler().unwrap();
        let mut t = 0;
        let x = vec![1; 9000];
        let first = ask(&mut a, &mut s, x.clone(), &mut t).unwrap();
        t += 60_000_000_000;
        let wait = a.rest_idle(&VirtualClock::new(t)).unwrap();
        let wait = wait.and_then(|_| { t += 60_000_000_000; a.rest_idle(&VirtualClock::new(t)).unwrap() });
        assert_eq!(wait, None);
        // Timer: gone without any request. Demand: the second conversation needs what the pool would have to give.
        assert_eq!(a.kv.rest.away.iter().any(Option::is_some), after.is_some());
        let second = ask(&mut a, &mut s, vec![2; 9000], &mut t).unwrap();
        let out = a.kv.rest.out;
        let pages = a.exec.graph.pages();
        let next = if marks { [x, vec![5; 10]].concat() } else { [x, first.1.clone()[..3].to_vec(), vec![5; 10]].concat() };
        let third = ask(&mut a, &mut s, next, &mut t).unwrap();
        assert_eq!(third.0, if marks { 9000 } else { 9003 });
        assert_eq!(a.kv.rest.back > 0, out > 0);
        (first, second, third, out, pages)
    };
    for marks in [false, true] {
        let plain = run(None, 0, marks);
        assert_eq!(plain.3, 0);
        for (after, pool) in [(Some(std::time::Duration::from_secs(30)), 0), (None, 7)] {
            let rest = run(after, pool, marks);
            assert_eq!((&rest.0, &rest.1, &rest.2), (&plain.0, &plain.1, &plain.2));
            assert_eq!(rest.3, 1);
            assert!(rest.4 < plain.4, "{} {}", rest.4, plain.4);
        }
    }
}

/// Written while idle or at the end, found again by the next process, both by its full text and by its mark.
#[test]
fn conversations_survive_a_restart_on_disk() {
    use super::fuzz_kv_tests::Folder;
    use std::time::Duration;
    for at_end in [false, true] {
        let folder = Folder::new(&format!("restart-{at_end}"));
        let build = |tag: &str| {
            let mut o = folder.options((!at_end).then_some(1000), 1 << 30);
            o.tag = tag.into();
            Adapter::new(device(2, 12, 16384)).unwrap().with_batching(true).with_pressure_spill().with_rest(Some(Duration::from_secs(1))).with_turn_marks(1).with_disk(o).unwrap()
        };
        let (x, y) = (vec![1; 9000], vec![2; 6000]);
        let mut t = 0;
        let mut a = build("model");
        let mut s = a.scheduler().unwrap();
        let first = ask(&mut a, &mut s, x.clone(), &mut t).unwrap();
        ask(&mut a, &mut s, y.clone(), &mut t).unwrap();
        if at_end { a.store_all(Duration::from_secs(60)); } else {
            for _ in 0..4 { t += 2_000_000_000; a.rest_idle(&VirtualClock::new(t)).unwrap(); }
            assert!(a.storing() && a.kv_view().talks.iter().all(|t| t.place == Place::Ram));
            while a.storing() { a.store_some(); }
            assert_eq!(a.rest_idle(&VirtualClock::new(t)).unwrap(), None);
        }
        assert!(a.kv.slots.iter().all(|s| s.ids.is_empty()));
        let v = a.kv_view();
        assert_eq!((v.talks.len(), v.ram, v.talks.iter().all(|t| t.place == Place::Ssd)), (2, 0, true));
        assert_eq!(folder.files().len(), 2);
        #[cfg(unix)]
        for (p, mode) in folder.files().into_iter().map(|p| (p, 0o600)).chain([(folder.0.clone(), 0o700)]) {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(p).unwrap().permissions().mode() & 0o777, mode);
        }
        drop(a);
        // Another model leaves the files alone.
        assert!(build("other").kv_view().talks.is_empty());
        let mut a = build("model");
        let mut s = a.scheduler().unwrap();
        // Without the reply it resumes at the mark, with it at the end.
        let next = ask(&mut a, &mut s, [x.clone(), vec![5; 10]].concat(), &mut t).unwrap();
        assert_eq!(next.0, 9000);
        let fresh = |ids: Vec<u32>| { let mut a = Adapter::new(device(2, 12, 16384)).unwrap(); let mut s = a.scheduler().unwrap(); ask(&mut a, &mut s, ids, &mut 0).unwrap().1 };
        assert_eq!(next.1, fresh([x.clone(), vec![5; 10]].concat()));
        // The file stays as the last version, but the monitor shows the conversation once.
        assert_eq!(folder.files().len(), 2);
        assert_eq!(a.kv_view().talks.len(), 2);
        // The other, shorter file is damaged: the request starts cold, and the file goes away.
        let f = folder.files().into_iter().min_by_key(|f| std::fs::metadata(f).unwrap().len()).unwrap();
        let mut b = std::fs::read(&f).unwrap();
        let n = b.len();
        b[n - 100] ^= 4;
        std::fs::write(&f, b).unwrap();
        let cold = ask(&mut a, &mut s, [y.clone(), vec![7; 10]].concat(), &mut t).unwrap();
        assert_eq!((cold.0, cold.1), (0, fresh([y, vec![7; 10]].concat())));
        assert_eq!(folder.files().len(), 1);
        // A crash after the recall: the old version is still there.
        drop(a);
        let mut a = build("model");
        let mut s = a.scheduler().unwrap();
        let again = ask(&mut a, &mut s, [x.clone(), vec![5; 10]].concat(), &mut t).unwrap();
        assert_eq!((again.0, &again.1), (9000, &next.1));
        // The new version replaces it. Unchanged since then, it is not written twice.
        a.store_all(Duration::from_secs(60));
        let new = folder.files();
        assert_eq!(new.len(), 1);
        drop(a);
        let mut a = build("model");
        let mut s = a.scheduler().unwrap();
        assert_eq!(ask(&mut a, &mut s, [x.clone(), vec![5; 10], vec![6; 10]].concat(), &mut t).unwrap().0, 9010);
        assert_eq!(folder.files(), new);
        let _ = first;
    }
}

/// A second process keeps its hands off the folder, and a file that cannot be read right now stays.
#[test]
fn one_process_owns_the_folder() {
    use super::fuzz_kv_tests::Folder;
    use std::time::Duration;
    let folder = Folder::new("two");
    let build = || Adapter::new(device(2, 12, 16384)).unwrap().with_batching(true).with_pressure_spill().with_rest(Some(Duration::from_secs(1))).with_turn_marks(1).with_disk(folder.options(Some(1000), 1 << 30)).unwrap();
    let mut t = 0;
    let mut a = build();
    let mut s = a.scheduler().unwrap();
    ask(&mut a, &mut s, vec![1; 9000], &mut t).unwrap();
    for _ in 0..4 { t += 2_000_000_000; a.rest_idle(&VirtualClock::new(t)).unwrap(); }
    a.store_some();
    let ends = |e: &str| folder.files().iter().filter(|f| f.extension().is_some_and(|x| x == e)).count();
    assert_eq!((a.storing(), ends("tmp"), ends("kv")), (true, 1, 0));
    let mut b = build();
    let mut sb = b.scheduler().unwrap();
    ask(&mut b, &mut sb, vec![3; 9000], &mut 0).unwrap();
    b.store_all(Duration::from_secs(60));
    assert_eq!((ends("tmp"), ends("kv")), (1, 0));
    while a.storing() { a.store_some(); }
    assert_eq!((ends("tmp"), ends("kv")), (0, 1));
    drop((a, b));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let file = folder.files().remove(0);
        let mode = |m| std::fs::set_permissions(&file, std::fs::Permissions::from_mode(m)).unwrap();
        mode(0);
        // Root reads it anyway.
        if std::fs::File::open(&file).is_err() { assert!(build().kv_view().talks.is_empty()); }
        mode(0o600);
    }
    assert_eq!(build().kv_view().talks.len(), 1);
}

/// The folder stays below its limit, and foreign files in it are safe.
#[test]
fn oldest_conversations_leave_a_full_disk() {
    use super::fuzz_kv_tests::Folder;
    let folder = Folder::new("limit");
    let mut a = Adapter::new(device(2, 12, 16384)).unwrap().with_batching(true).with_pressure_spill().with_rest(None).with_turn_marks(1).with_disk(folder.options(None, 160_000)).unwrap();
    std::fs::write(folder.0.join("notes.kv"), vec![0; 200_000]).unwrap();
    let mut s = a.scheduler().unwrap();
    let mut t = 0;
    for k in 1..5u32 {
        ask(&mut a, &mut s, vec![k; 9000], &mut t).unwrap();
        a.store_all(std::time::Duration::from_secs(60));
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!((a.kv_view().talks.len(), folder.files().len()), (2, 3));
    assert_eq!(ask(&mut a, &mut s, vec![1; 9100], &mut t).unwrap().0, 0);
    assert!(ask(&mut a, &mut s, [vec![4; 9000], vec![3; 50]].concat(), &mut t).unwrap().0 >= 9000);
}

/// Aus dem Slot verdrängt, danach lange Ruhe: bis 4K weg, bis zur SSD-Grenze im RAM, darüber auf der SSD.
#[test]
fn displaced_conversations_below_the_disk_floor_stay_in_ram() {
    use super::fuzz_kv_tests::Folder;
    use std::time::Duration;
    for (total, place) in [(4096, None), (4097, Some(Place::Ram)), (6003, Some(Place::Ram)), (16_384, Some(Place::Ram)), (16_385, Some(Place::Ssd))] {
        let folder = Folder::new(&format!("below-floor-{total}"));
        let mut o = folder.options(Some(600_000), 1 << 30);
        o.min_tokens = 16_384;
        let mut a = Adapter::new(device(1, 24, 32_768)).unwrap().with_batching(true).with_parking(2, 1 << 30).unwrap()
            .with_rest(Some(Duration::from_secs(60))).with_disk(o).unwrap();
        let mut s = a.scheduler().unwrap();
        let mut t = 0;
        // Drei der vier Antwort-Token liegen im Zustand, das letzte ist erst der nächste Anker.
        let x = vec![1; total - 3];
        let (_, out) = ask(&mut a, &mut s, x.clone(), &mut t).unwrap();
        assert_eq!(out.len(), 4);
        ask(&mut a, &mut s, vec![2; 5000], &mut t).unwrap();
        assert!(a.kv.park.has_parked());
        for _ in 0..4 { t += 700_000_000_000; a.rest_idle(&VirtualClock::new(t)).unwrap(); while a.storing() { a.store_some(); } }
        assert_eq!(a.kv_view().talks.iter().find(|v| v.tokens == total).map(|v| v.place), place, "{total}");
        assert_eq!(folder.files().len(), usize::from(place == Some(Place::Ssd)), "{total}");
        let next = [x, out[..3].to_vec(), vec![5; 10]].concat();
        let (cached, got) = ask(&mut a, &mut s, next.clone(), &mut t).unwrap();
        assert_eq!(cached, if place.is_some() { total } else { 0 }, "{total}");
        let mut fresh = Adapter::new(device(1, 24, 32_768)).unwrap();
        let mut fs = fresh.scheduler().unwrap();
        assert_eq!(got, ask(&mut fresh, &mut fs, next, &mut 0).unwrap().1, "{total}");
    }
}

/// Alte SSD-Snapshots mit `IKV4G401`-Layout (`resident 1 ... kv=528`) werden unter `IKV4VH02`
/// (`resident 2 fmt=IKV4VH02 ... kv=520`) sauber abgelehnt und unangetastet liegen gelassen,
/// während neue `IKV4VH02`-Snapshots normal geladen werden.
#[test]
fn ssd_rejects_old_ikv4g401_layout_and_accepts_ikv4vh02() {
    use super::fuzz_kv_tests::Folder;
    let folder = Folder::new("kv-format-reject");
    let mut old_opt = folder.options(None, 1 << 30);
    old_opt.tag = "qwen4\nresident 1 h=2048 kv=528 index=256".into();
    {
        let mut a = Adapter::new(device(2, 12, 16384))
            .unwrap()
            .with_batching(true)
            .with_pressure_spill()
            .with_rest(None)
            .with_disk(old_opt)
            .unwrap();
        let mut s = a.scheduler().unwrap();
        let mut t = 0;
        ask(&mut a, &mut s, vec![7; 9000], &mut t).unwrap();
        a.store_all(std::time::Duration::from_secs(60));
        assert_eq!((a.kv_view().talks.len(), folder.files().len()), (1, 1));
    }
    let make_new = || {
        let mut o = folder.options(None, 1 << 30);
        o.tag = "qwen4\nresident 2 fmt=IKV4VH02 h=2048 kv=520 index=256".into();
        o
    };
    {
        let mut b = Adapter::new(device(2, 12, 16384))
            .unwrap()
            .with_batching(true)
            .with_pressure_spill()
            .with_rest(None)
            .with_disk(make_new())
            .unwrap();
        // Altes Format wird nicht geladen, Datei bleibt für alten Bau erhalten.
        assert_eq!(b.kv_view().talks.len(), 0);
        assert_eq!(folder.files().len(), 1);
        let mut s = b.scheduler().unwrap();
        let mut t = 0;
        ask(&mut b, &mut s, vec![9; 9000], &mut t).unwrap();
        b.store_all(std::time::Duration::from_secs(60));
        assert_eq!((b.kv_view().talks.len(), folder.files().len()), (1, 2));
    }
    // Neustart mit neuem Format: genau der neue Snapshot wird geladen, der alte bleibt ignoriert.
    let c = Adapter::new(device(2, 12, 16384))
        .unwrap()
        .with_batching(true)
        .with_pressure_spill()
        .with_rest(None)
        .with_disk(make_new())
        .unwrap();
    assert_eq!(c.kv_view().talks.len(), 1);
    assert_eq!(folder.files().len(), 2);
}
