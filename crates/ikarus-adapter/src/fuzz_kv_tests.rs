//! Random admissions, displacement, turn marks, page pressure, cancellation and
//! verification against a history oracle. Positional KV and recurrent state are separate.
use super::*;
use crate::verify::VerifyGraph;

const V: u32 = 61;
const PAGE: usize = 4096;
struct Rng(u64);
impl Rng {
    fn next(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}
fn mix(h: u64, id: u32) -> u64 {
    (h ^ (id as u64 + 1)).wrapping_mul(0x0100_0000_01b3).rotate_left(23)
}
fn fold(ids: &[u32]) -> u64 { ids.iter().fold(7, |h, &i| mix(h, i)) }
fn pick(h: u64) -> u32 { (h >> 7) as u32 % V }

#[derive(Clone)]
pub(super) struct Image { kv: Vec<u32>, h: u64, pos: usize }
struct Seq { kv: Vec<u32>, h: u64, pos: usize, pages: usize }
pub(super) struct Dev {
    pub held: super::tests::Held,
    seq: Vec<Seq>,
    free: usize,
    chunk: usize,
    ctx: usize,
    open: Option<(usize, u64, usize, usize)>,
    group: Vec<(usize, u64, usize, usize)>,
    grouped: usize,
    drafted: usize,
    bias: u32,
    pub fail_save: bool,
    /// Pages the expert pool would like to keep.
    pub pool: usize,
}
impl Dev {
    pub fn pages(&self) -> usize { self.seq.iter().map(|s| s.pages).sum() }
    fn fit(&mut self, i: usize, n: usize, replace: bool) -> bool {
        let want = n.max(1).div_ceil(PAGE);
        let s = &mut self.seq[i];
        if want > s.pages {
            if want - s.pages > self.free { return false; }
            self.free -= want - s.pages;
            s.pages = want;
        } else if replace {
            self.free += s.pages - want;
            s.pages = want;
        }
        true
    }
    fn feed(&mut self, i: usize, ids: &[u32]) -> u64 {
        self.held.free(i);
        let s = &mut self.seq[i];
        assert!(s.pos + ids.len() <= s.pages * PAGE, "write beyond mapping");
        assert!(self.group.iter().all(|g| g.0 != i || g.2 + g.3 >= s.pos + ids.len()), "step inside an open group");
        // Attention reads every confirmed cell.
        assert_eq!(fold(&s.kv[..s.pos]), s.h, "KV and recurrent state differ in slot {i}");
        s.kv.resize(s.kv.len().max(s.pos + ids.len()), u32::MAX);
        s.kv[s.pos..s.pos + ids.len()].copy_from_slice(ids);
        s.pos += ids.len();
        s.h = ids.iter().fold(s.h, |h, &x| mix(h, x));
        s.h
    }
}
fn row(h: u64) -> Row {
    let mut logits = vec![0.; V as usize];
    logits[pick(h) as usize] = 1.;
    Row { logits, hidden: vec![] }
}
impl Graph for Dev {
    type Snapshot = Image;
    fn shape(&self) -> (usize, usize, usize) { (self.seq.len(), self.ctx, self.chunk) }
    fn verifier(&mut self) -> Option<&mut dyn VerifyGraph> { Some(self) }
    fn short_rows(&self) -> usize { self.held.short }
    fn intact(&self) -> bool { true }
    fn park_bytes(&self, pos: usize) -> Option<usize> { Some(1000 + pos) }
    fn layout(&self) -> Option<String> { Some("dev".into()) }
    fn export<'a>(&self, m: &'a Image) -> Option<(Vec<u8>, std::borrow::Cow<'a, [u8]>)> {
        let kv = m.kv.iter().flat_map(|k| k.to_le_bytes()).chain(m.h.to_le_bytes()).collect::<Vec<u8>>();
        Some((vec![m.kv.is_empty() as u8], kv.into()))
    }
    fn import(&mut self, ids: &[u32], full: bool, meta: &[u8], bytes: usize, fill: &mut dyn FnMut(&mut [u8]) -> Result<(), String>) -> Result<Image, String> {
        if meta != [!full as u8] || bytes != 8 + if full { 4 * ids.len() } else { 0 } { return Err("image".into()); }
        let mut b = vec![0; bytes];
        fill(&mut b)?;
        let (kv, h) = b.split_at(bytes - 8);
        Ok(Image { kv: kv.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect(), h: u64::from_le_bytes(h.try_into().unwrap()), pos: ids.len() })
    }
    fn ensure_room(&mut self, i: usize, end: usize) -> Result<bool, String> {
        assert!(end <= self.ctx, "end beyond context");
        Ok(self.fit(i, end, false))
    }
    fn needs_experts_room(&mut self, i: usize, end: usize) -> Result<bool, String> {
        Ok(end.div_ceil(PAGE).saturating_sub(self.seq[i].pages) > self.free.saturating_sub(self.pool))
    }
    fn trim_idle(&mut self, i: usize) -> Result<bool, String> {
        if self.seq[i].pages == 1 { return Ok(false); }
        self.fit(i, 0, true);
        let s = &mut self.seq[i];
        (s.pos, s.h) = (0, 7);
        s.kv.clear();
        Ok(true)
    }
    fn save(&mut self, i: usize, pos: usize, budget: usize) -> Result<(Image, usize), String> {
        let s = &self.seq[i];
        if s.pos != pos || pos == 0 || budget < 1000 + pos { return Err("save".into()); }
        if self.fail_save { return Err("host allocation".into()); }
        Ok((Image { kv: s.kv[..pos].to_vec(), h: s.h, pos }, 1000 + pos))
    }
    fn load(&mut self, i: usize, m: &Image) -> Result<(), String> { self.load_reserved(i, m, 0) }
    fn load_reserved(&mut self, i: usize, m: &Image, end: usize) -> Result<(), String> {
        if !self.fit(i, m.pos.max(end), true) { return Err("no room".into()); }
        let s = &mut self.seq[i];
        (s.kv, s.h, s.pos) = (m.kv.clone(), m.h, m.pos);
        Ok(())
    }
    fn mark(&mut self, i: usize, pos: usize, _: Option<Image>) -> Result<Option<Image>, String> {
        let s = &self.seq[i];
        if s.pos != pos { return Err("mark position".into()); }
        if self.fail_save { return Err("host allocation".into()); }
        Ok(Some(Image { kv: vec![], h: s.h, pos }))
    }
    fn rewind(&mut self, i: usize, m: &Image) -> Result<(), String> {
        let s = &mut self.seq[i];
        if m.pos > s.pos { return Err("mark".into()); }
        (s.h, s.pos) = (m.h, m.pos);
        Ok(())
    }
    fn prefill(&mut self, lane: Lane, jobs: &[Job], _: Instant) -> Result<Option<Vec<Option<Row>>>, String> {
        if self.held.pause(lane, jobs) { return Ok(None); }
        jobs.iter().map(|j| self.step(j.slot, j.start, j.ids, j.last)).collect::<Result<_, _>>().map(Some)
    }
    fn greedy_decode(&mut self, jobs: &[(usize, usize, u32)]) -> Result<Option<Vec<u32>>, String> {
        jobs.iter().map(|&(i, p, id)| {
            if self.seq[i].pos != p { return Err("decode position".into()); }
            Ok(pick(self.feed(i, &[id])))
        }).collect::<Result<_, _>>().map(Some)
    }
    fn step(&mut self, i: usize, start: usize, ids: &[u32], last: bool) -> Result<Option<Row>, String> {
        assert!(self.open.is_none() && !ids.is_empty() && ids.len() <= self.chunk);
        if start == 0 {
            if !self.fit(i, ids.len(), true) { return Err("no room".into()); }
            let s = &mut self.seq[i];
            s.kv.clear();
            (s.pos, s.h) = (0, 7);
        }
        if self.seq[i].pos != start { return Err("position".into()); }
        let h = self.feed(i, ids);
        Ok(last.then(|| row(h)))
    }
}
impl VerifyGraph for Dev {
    fn draft_ids(&mut self, i: usize, pos: usize, anchor: u32, n: usize) -> Result<Vec<u32>, String> {
        assert_eq!(self.seq[i].pos, pos);
        let mut h = mix(self.seq[i].h, anchor);
        self.bias += 1;
        Ok((0..n).map(|k| {
            let id = if (self.bias as usize + k).is_multiple_of(4) { 0 } else { pick(h) };
            h = mix(h, id);
            id
        }).collect())
    }
    fn winners(&mut self, i: usize, pos: usize, ids: &[u32]) -> Result<Vec<u32>, String> {
        assert!(self.open.is_none());
        assert_eq!(self.seq[i].pos, pos);
        self.open = Some((i, self.seq[i].h, pos, ids.len()));
        Ok(ids.iter().map(|&x| pick(self.feed(i, &[x]))).collect())
    }
    fn logits(&mut self, rows: usize) -> Result<std::borrow::Cow<'_, [f32]>, String> {
        let open: Vec<_> = self.open.iter().chain(&self.group).copied().collect();
        assert_eq!(open.iter().map(|o| o.3).sum::<usize>(), rows);
        Ok(open.iter().flat_map(|&(i, h, pos, n)| {
            let ids = &self.seq[i].kv[pos..pos + n];
            (1..=n).flat_map(move |k| row(ids[..k].iter().fold(h, |h, &x| mix(h, x))).logits)
        }).collect::<Vec<_>>().into())
    }
    fn keep_rows(&mut self, i: usize, n: usize) -> Result<(), String> {
        let (slot, h, pos, rows) = self.open.take().unwrap();
        assert!(slot == i && (1..=rows).contains(&n));
        let s = &mut self.seq[i];
        s.pos = pos + n;
        s.h = s.kv[pos..pos + n].iter().fold(h, |h, &x| mix(h, x));
        Ok(())
    }
    fn discard_rows(&mut self, i: usize) -> Result<(), String> {
        let (_, h, pos, _) = self.open.take().unwrap();
        (self.seq[i].h, self.seq[i].pos) = (h, pos);
        Ok(())
    }
    fn draft_group(&mut self, jobs: &[(usize, usize, u32, usize)]) -> Result<Option<Vec<Vec<u32>>>, String> {
        assert!((2..=7).contains(&jobs.len()) && jobs.iter().map(|j| j.3).sum::<usize>() <= 6 && jobs.iter().all(|j| j.3 > 0));
        self.bias += 1;
        if self.bias.is_multiple_of(5) { return Ok(None); }
        self.drafted += 1;
        jobs.iter().map(|&(i, pos, anchor, n)| self.draft_ids(i, pos, anchor, n)).collect::<Result<_, _>>().map(Some)
    }
    fn group_max(&self) -> usize { 7 }
    fn winners_group(&mut self, jobs: &[(usize, usize, &[u32])]) -> Result<Option<Vec<Vec<u32>>>, String> {
        assert!(self.group.is_empty() && self.open.is_none());
        assert!((2..=7).contains(&jobs.len()) && jobs.iter().map(|j| j.2.len()).sum::<usize>() <= 8);
        // Some windows go slot by slot, as next to a picture.
        if self.bias.is_multiple_of(7) { return Ok(None); }
        self.grouped += 1;
        Ok(Some(jobs.iter().map(|&(i, pos, ids)| {
            assert_eq!(self.seq[i].pos, pos);
            self.group.push((i, self.seq[i].h, pos, ids.len()));
            ids.iter().map(|&x| pick(self.feed(i, &[x]))).collect()
        }).collect()))
    }
    fn keep_group(&mut self, keep: &[usize]) -> Result<(), String> {
        let open = std::mem::take(&mut self.group);
        assert_eq!(open.len(), keep.len());
        for (g, &n) in open.into_iter().zip(keep) { self.open = Some(g); self.keep_rows(g.0, n)?; }
        Ok(())
    }
}
pub(super) fn device(slots: usize, pages: usize, ctx: usize) -> Dev {
    Dev {
        seq: (0..slots).map(|_| Seq { kv: vec![], h: 7, pos: 0, pages: 1 }).collect(),
        free: pages - slots, chunk: 4096, ctx, open: None, group: vec![], grouped: 0, drafted: 0, bias: 0, fail_save: false, pool: 0, held: Default::default(),
    }
}
struct Live { ids: Vec<u32>, h: u64, out: Vec<u32>, salt: u64, prompt: usize, spec: SamplingSpec, seed: u64 }

/// Folder for the conversations of one test, gone at the end.
pub(super) struct Folder(pub std::path::PathBuf);
impl Folder {
    pub fn new(name: &str) -> Self { Self(std::env::temp_dir().join(format!("ikarus-kv-{}-{name}", std::process::id()))) }
    pub fn options(&self, after: Option<u64>, limit: u64) -> DiskOptions {
        DiskOptions { dir: self.0.clone(), limit, age: std::time::Duration::from_secs(3600), after: after.map(std::time::Duration::from_millis), min_tokens: 4096, tag: "test".into() }
    }
    pub fn files(&self) -> Vec<std::path::PathBuf> { std::fs::read_dir(&self.0).into_iter().flatten().map(|f| f.unwrap().path()).collect() }
}
impl Drop for Folder { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }

fn simulate(seed: u64, trace: bool) -> (usize, usize, usize, usize, usize, usize, usize) {
    let mut r = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let slots = [1, 2, 4, 7, 8][r.next(5)];
    let pages = slots + [3, 6, 12, 64][r.next(4)];
    let folder = Folder::new(&seed.to_string());
    let disk = (r.next(2) == 0).then(|| ([None, Some(0), Some(20)][r.next(3)], [100_000, 1 << 30][r.next(2)]));
    // Every start draws the same configuration again.
    let config = r.0;
    let build = || {
    let r = &mut Rng(config);
    let mut dev = device(slots, pages, 16384);
    (dev.held.wait, dev.held.short) = (r.next(4), [0, 100, 600][r.next(3)]);
    let mut a = Adapter::new(dev).unwrap().with_batching(true);
    match r.next(3) {
        0 => {}
        1 => a = a.with_parking([1, 4, 16][r.next(3)], 20000).unwrap(),
        _ => {
            a = a.with_budgeted_parking(16, 20000).unwrap();
            a.kv.park.auto.as_mut().unwrap().mock_free = Some((512 << 20) + 8 * [0, 9000, 40000, 1 << 20][r.next(4)]);
        }
    }
    if a.kv.park.enabled() && r.next(2) == 0 { a = a.with_shared_head(60).unwrap(); }
    if r.next(3) > 0 { a = a.with_pressure_spill(); }
    // Rest in RAM on demand, or after a while as well.
    match r.next(4) {
        0 if disk.is_none() => {}
        n => {
            let n = n.max(1); a = a.with_rest([None, Some(0), Some(20)][n - 1].map(std::time::Duration::from_millis)); a.exec.graph.pool = r.next(6); }
    }
    if r.next(3) > 0 { a = a.with_turn_marks(1 + r.next(200)); }
    if r.next(2) == 0 {
        a = a.with_verification(DraftSource::Mtp, 3).unwrap().with_mtp_batch_fallback(r.next(2) == 0).with_mtp_adaptive(r.next(4) > 0);
    }
    if let Some((after, limit)) = disk { a = a.with_disk(folder.options(after, limit)).unwrap(); }
    a
    };
    let mut a = build();
    r.0 = r.0.wrapping_add(0x1234_5678_9abc) | 1;
    let (mut recalled, mut drain) = (0, false);
    let mut s = a.scheduler().unwrap();
    let head = |k: usize, n: usize| (0..n).map(|i| if i + 1 == n { 60 } else { ((i * 7 + k) % 59) as u32 }).collect::<Vec<_>>();
    let mut done: Vec<(Vec<u32>, usize, u64)> = vec![];
    let mut live: HashMap<RequestId, Live> = HashMap::new();
    let (mut fin, mut rejected, mut cached, mut now) = (0, 0, 0, 0u64);
    for tick in 0..900 {
        if disk.is_some() && tick < 300 && r.next(40) == 0 { drain = true; }
        if tick < 300 && !drain {
            for _ in 0..[0, 0, 0, 1, 1, 3][r.next(6)] {
                if live.len() > 2 * slots { break; }
                let (mut ids, salt) = if !done.is_empty() && r.next(4) > 0 {
                    let (ids, prompt, salt) = &done[done.len() - 1 - r.next(done.len().min(10))];
                    let keep = if r.next(2) == 0 { *prompt } else { ids.len() };
                    (ids[..keep].to_vec(), *salt)
                } else {
                    let n = [40, 130, 700, 5000][r.next(4)];
                    (head(r.next(2), n), r.next(2) as u64)
                };
                let extra = [1, 20, 40, 100, 3000, 4200][r.next(6)];
                ids.extend((0..extra).map(|_| r.next(59) as u32));
                if ids.len() > 15000 { continue; }
                let mut q = NewRequest::new(r.next(3) as u64, ids.clone(), 1 + r.next(12));
                q.cache_salt = Some(CacheSalt(salt));
                if r.next(3) == 0 {
                    // At 0.3 the likely token wins about every third time: drafts are kept and rejected.
                    (q.sampling.temperature, q.seed) = (0.3, r.next(1000) as u64);
                    if r.next(2) == 0 { (q.sampling.presence_penalty, q.sampling.penalty_last_n) = (0.2, r.next(64)); }
                }
                let (spec, seed) = (q.sampling.clone(), q.seed);
                if let Ok(id) = s.submit(q, now) {
                    live.insert(id, Live { h: fold(&ids), prompt: ids.len(), ids, out: vec![], salt, spec, seed });
                }
            }
        }
        if r.next(25) == 0 && !live.is_empty() {
            let mut ids: Vec<_> = live.keys().copied().collect();
            ids.sort();
            let id = ids[r.next(ids.len())];
            a.cancel(&mut s, id, CancelReason::ClientDisconnect, &VirtualClock::new(now));
        }
        if r.next(60) == 0 { a.kv.park.busy = None; }
        if r.next(5) == 0 { a.store_some(); }
        if drain && !s.has_pending_work() && live.is_empty() {
            drain = false;
            if r.next(4) > 0 {
                // An orderly end, or a crash in the middle of a file.
                if r.next(4) > 0 { a.store_all(std::time::Duration::from_secs(60)); }
                recalled += a.kv.disk.back;
                if r.next(4) == 0 && let Some(f) = folder.files().first() {
                    let mut b = std::fs::read(f).unwrap();
                    let n = b.len();
                    if r.next(2) == 0 { b[r.next(n)] ^= 1 << r.next(8); } else { b.truncate(r.next(n)); }
                    std::fs::write(f, b).unwrap();
                }
                // The folder belongs to one process at a time.
                drop(a);
                a = build();
                s = a.scheduler().unwrap();
            }
        }
        a.exec.graph.fail_save = r.next(8) == 0;
        now += if tick > 340 { 1_000_000_000 } else { 1_000_000 };
        a.tick(&mut s, &VirtualClock::new(now))
            .unwrap_or_else(|e| panic!("seed {seed} tick {tick}: {e:?} {:?}", a.failure()));
        assert!(a.failure().is_none(), "seed {seed} tick {tick}: {:?}", a.failure());
        for (i, x) in a.kv.slots.iter().enumerate() {
            if let Some((m, _, n)) = &a.kv.rest.away[i] {
                assert_eq!((m.pos, m.h, *n), (x.ids.len(), fold(&x.ids), x.ids.len()), "seed {seed} tick {tick} slot {i} at rest");
                assert!(x.lease.is_none() && a.exec.graph.seq[i].pages == 1);
                continue;
            }
            let d = &a.exec.graph.seq[i];
            assert!(x.lease.is_some() || a.kv.marks[i].as_ref().is_none_or(|m| m.used != x.used || !x.ids.starts_with(&m.ids) || m.image.h == fold(&m.ids)));
            let paused = a.kv.pressure.queue.iter().any(|p| Some(p.lease) == x.lease);
            if !paused && !x.ids.is_empty() {
                assert_eq!((d.pos, d.h), (x.ids.len(), fold(&x.ids)), "seed {seed} tick {tick} slot {i}");
            }
        }
        for e in s.drain_events() {
            match e {
                RequestEvent::Admitted { cached_prefix_tokens, .. } => cached += cached_prefix_tokens,
                RequestEvent::Token { request_id, token, .. } => {
                    let l = live.get_mut(&request_id).unwrap();
                    let past = &l.ids[l.ids.len().saturating_sub(l.spec.penalty_last_n)..];
                    let want = ikarus_sampler::sample(&row(l.h).logits, &l.spec, past, l.seed, l.out.len() as u32, None).unwrap().token;
                    assert_eq!(token, want, "seed {seed} tick {tick}: wrong token");
                    l.h = mix(l.h, token);
                    l.ids.push(token);
                    l.out.push(token);
                }
                RequestEvent::Finished { request_id, .. } => {
                    let l = live.remove(&request_id).unwrap();
                    done.push((l.ids, l.prompt, l.salt));
                    fin += 1;
                }
                RequestEvent::Cancelled { request_id, .. } => { live.remove(&request_id); }
                RequestEvent::Failed { request_id, error, .. } => {
                    assert!(matches!(error, RequestError::KvCapacity { retryable: true }), "seed {seed}: {error:?}");
                    live.remove(&request_id);
                    rejected += 1;
                }
                _ => {}
            }
        }
        let used: usize = a.exec.graph.seq.iter().map(|s| s.pages).sum();
        assert_eq!(used + a.exec.graph.free, pages, "page leak");
        if tick >= 300 && !s.has_pending_work() { break; }
    }
    assert!(!s.has_pending_work(), "seed {seed}: stalled with {} live", live.len());
    assert!(a.kv.slots.iter().all(|s| s.lease.is_none() && s.reservation.is_none()));
    assert!(a.kv.pressure.queue.is_empty() && a.kv.rewinds.is_empty());
    if trace { eprintln!("seed {seed} slots {slots} pages {pages} fin {fin} rejected {rejected} cached {cached} loads {} marks {:?}", a.kv.park.loads, a.turn_marks()); }
    (fin, rejected, cached, a.kv.park.loads, a.exec.graph.grouped.min(a.exec.graph.drafted), a.kv.rest.back, recalled + a.kv.disk.back)
}

#[test]
fn random_histories_match_the_oracle() {
    let from: u64 = std::env::var("FUZZ_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let count: u64 = std::env::var("FUZZ_N").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
    let mut sum = (0, 0, 0, 0, 0, 0, 0);
    for seed in from..from + count {
        let x = simulate(seed, count < 20);
        sum = (sum.0 + x.0, sum.1 + x.1, sum.2 + x.2, sum.3 + x.3, sum.4 + x.4, sum.5 + x.5, sum.6 + x.6);
    }
    println!("finished {} rejected {} cached {} loads {} group rounds and drafts at least {} back from rest {} from disk {}", sum.0, sum.1, sum.2, sum.3, sum.4, sum.5, sum.6);
    assert!(sum.0 > 0 && sum.3 > 0 && sum.4 > 0 && sum.5 > 0 && sum.6 > 0);
}
