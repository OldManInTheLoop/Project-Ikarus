//! Completed conversations only. Active request offload is mutually exclusive.
use super::*;
/// Heads end on whole tiles of the graph (`Graph::alignment`).
const TILE: usize = 64;
/// From this many shared rows on, a prompt waits for a peer that is computing them. A pass has a fixed price,
/// and the waiting prompt needs one more of them.
const WAIT_ROWS: usize = 2048;
/// Long heads kept at their first sight without a single hit on any head since. Then only heads that come back are kept.
const MAX_BETS: usize = 4;
/// Rows left behind a head. Fewer would leave the fast graph's packing threshold.
const HEAD_TAIL: usize = 64;
/// Agents mix a few system prompts: main loop, sub agents, titles.
const MAX_HEADS: usize = 8;
const MAX_SEEN: usize = 64;
struct Key {
    /// A head that served a request or came back. The others make room first.
    proven: bool,
    bytes: usize,
    ids: Vec<u32>,
    salt: Option<CacheSalt>,
}
#[derive(Clone, Copy)]
pub(super) enum Source {
    Parked(usize),
    Head(usize),
}
struct Move<I> {
    slot: usize,
    out: Option<Key>,
    /// The displaced state rests in RAM already.
    image: Option<(I, usize, usize)>,
    incoming: Option<Source>,
}
pub(super) struct Pool<I> {
    pub(super) auto: Option<capacity::Capacity>,
    marker: Option<u32>,
    /// Tokens between the marker and the text of a further system block.
    block: Vec<u32>,
    /// Least recently used first.
    heads: Vec<(Key, I)>,
    bets: usize,
    /// Digests of heads met once. The second meeting stores the state.
    seen: std::collections::VecDeque<u64>,
    parked: Vec<(Key, I)>,
    moves: Vec<Move<I>>,
    count: usize,
    trace: bool,
    bytes: usize,
    pub(super) pressure: bool,
    /// Last admission with several outstanding requests.
    pub(super) busy: Option<Instant>,
    /// A request waits for a state that this admission displaced but has not saved yet.
    pub(super) deferred: bool,
    pub(super) failed: bool,
    pub(super) saves: usize,
    pub(super) loads: usize,
}
fn digest(ids: &[u32], salt: Option<CacheSalt>) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::hash::DefaultHasher::new();
    (ids, salt).hash(&mut h);
    h.finish()
}
impl<I> Pool<I> {
    pub(super) fn new() -> Self {
        Self {
            auto: None,
            marker: None,
            block: vec![],
            heads: vec![],
            bets: 0,
            seen: Default::default(),
            parked: vec![],
            moves: vec![],
            count: 0,
            trace: false,
            bytes: 0,
            pressure: false,
            busy: None,
            deferred: false,
            failed: false,
            saves: 0,
            loads: 0,
        }
    }
    /// The first request of a round often arrives alone while its peers still run tools.
    /// Remember load as long as Capacity does.
    pub(super) fn observe(&mut self, outstanding: usize) {
        let now = Instant::now();
        if outstanding > 1 {
            self.busy = Some(now);
        }
        self.pressure = self.busy.is_some_and(|t| now.duration_since(t) < capacity::MEMORY);
    }
    fn held(&self) -> usize {
        self.parked
            .iter()
            .chain(self.heads.iter())
            .map(|(k, _)| k.bytes)
            .sum()
    }
    fn fits(&self, bytes: usize) -> bool {
        self.auto
            .as_ref()
            .is_none_or(|cap| self.held().saturating_add(bytes) <= cap.budget)
    }
    pub(super) fn adjust(&mut self, outstanding: usize) {
        if self.auto.is_none() {
            return;
        }
        let held = self.held();
        let cap = self.auto.as_mut().unwrap();
        let old = self.count;
        let initial = cap.budget == 0;
        self.count = cap.update(outstanding, held);
        let limit = cap.budget;
        // Reclaim before admission only. Never invalidate an incoming index.
        let before = self.parked.len();
        let mut remaining = held;
        while !self.parked.is_empty() && (self.parked.len() > self.count || remaining > limit) {
            remaining -= self.parked.remove(0).0.bytes;
        }
        if self.trace
            && ((initial && limit > 0) || old != self.count || self.parked.len() != before)
        {
            eprintln!("CAPACITY {outstanding} {} {limit} {remaining}", self.count);
        }
    }
    pub(super) fn has_parked(&self) -> bool { !self.parked.is_empty() }
    /// All displaced conversations: tokens, salt, bytes, image. Never while a load is queued.
    pub(super) fn take_parked(&mut self) -> Vec<(Vec<u32>, Option<CacheSalt>, usize, I)> {
        if !self.moves.is_empty() { return vec![]; }
        self.parked.drain(..).map(|(k, i)| (k.ids, k.salt, k.bytes, i)).collect()
    }
    pub(super) fn put_parked(&mut self, ids: Vec<u32>, salt: Option<CacheSalt>, bytes: usize, image: I) { self.parked.push((Key { proven: true, bytes, ids, salt }, image)); }
    /// Tokens and bytes of the displaced conversations, and of the shared heads.
    pub(super) fn sizes(&self) -> [Vec<(usize, usize)>; 2] { [&self.parked, &self.heads].map(|v| v.iter().map(|(k, _)| (k.ids.len(), k.bytes)).collect()) }
    pub(super) fn enabled(&self) -> bool {
        self.count != 0
    }
    pub(super) fn best(
        &self,
        prompt: &[u32],
        salt: Option<CacheSalt>,
        resident: usize,
    ) -> (Option<Source>, usize) {
        let mut best = (None, resident);
        for (i, (k, _)) in self.parked.iter().enumerate() {
            let n = k.ids.len();
            if n > best.1 && n < prompt.len() && k.salt == salt && prompt.starts_with(&k.ids) {
                best = (Some(Source::Parked(i)), n);
            }
        }
        for (i, (k, _)) in self.heads.iter().enumerate() {
            let n = k.ids.len();
            if n > best.1 && prompt.len() >= n + HEAD_TAIL && k.salt == salt && prompt.starts_with(&k.ids)
            {
                best = (Some(Source::Head(i)), n);
            }
        }
        best
    }
    /// A longer match exists only in a displaced slot. It becomes an image, or is dropped for
    /// lack of room, in the next flush. Until then neither slots nor images show it.
    pub(super) fn awaits(&self, prompt: &[u32], salt: Option<CacheSalt>, found: usize) -> bool {
        self.moves.iter().filter_map(|m| m.out.as_ref()).any(|k| {
            let n = k.ids.len();
            n > found && n < prompt.len() && k.salt == salt && prompt.starts_with(&k.ids)
        })
    }
    /// Slot and length of every image the next flush loads.
    pub(super) fn incoming(&self) -> Vec<(usize, usize)> {
        self.moves
            .iter()
            .filter_map(|m| m.incoming.map(|i| (m.slot, self.entry(i).0.ids.len())))
            .collect()
    }
    fn entry(&self, source: Source) -> &(Key, I) {
        match source {
            Source::Head(i) => &self.heads[i],
            Source::Parked(i) => &self.parked[i],
        }
    }
    /// Behind the first system block (tools) and behind the last leading one, if different.
    fn ends(&self, ids: &[u32]) -> [Option<usize>; 2] {
        let next = |from: usize| {
            let marker = self.marker?;
            ids[from..].iter().position(|&id| id == marker).map(|i| from + i + 1)
        };
        let first = next(0);
        let mut last = first;
        while let Some(end) = last
            && !self.block.is_empty()
            && ids[end..].starts_with(&self.block)
            && let Some(e) = next(end)
        {
            last = Some(e);
        }
        [first, last.filter(|_| last != first)]
    }
    /// The ends whose state is worth keeping. Splitting and saving costs time: pay it for prompts that come back,
    /// not for those with a date or an ID inside. The very first one is worth the bet, and so is a long one: sub agents
    /// start a moment apart, and each would compute it again.
    pub(super) fn wanted(&mut self, ids: &[u32], salt: Option<CacheSalt>, start: usize) -> Vec<usize> {
        let mut bet = self.heads.is_empty();
        self.ends(ids).into_iter().flatten().filter(|&end| {
            // The slot already begins with this head.
            if start > 0 && Self::part(start, end) < 64 { return false; }
            if std::mem::take(&mut bet) { return true; }
            let h = digest(&ids[..end], salt);
            if let Some(i) = self.seen.iter().position(|&v| v == h) {
                self.seen.remove(i);
                return true;
            }
            if self.seen.len() == MAX_SEEN { self.seen.pop_front(); }
            self.seen.push_back(h);
            let bet = Self::part(start, end) >= WAIT_ROWS && self.bets < MAX_BETS;
            self.bets += bet as usize;
            bet
        }).collect()
    }
    /// Ends of `ids` far enough behind `start` to wait for, with their digests.
    pub(super) fn long_ends(&self, ids: &[u32], salt: Option<CacheSalt>, start: usize) -> Vec<(usize, u64)> {
        self.ends(ids).into_iter().flatten()
            .filter(|&end| Self::part(start, end) >= WAIT_ROWS && ids.len() >= end)
            .map(|end| (end, digest(&ids[..end], salt))).collect()
    }
    /// A second request with this head exists, so the first one shall keep it.
    pub(super) fn meet(&mut self, digest: u64) {
        if self.seen.contains(&digest) { return; }
        if self.seen.len() == MAX_SEEN { self.seen.pop_front(); }
        self.seen.push_back(digest);
    }
    /// The state of a head that ends at `end` is still ahead of a slot with `done` rows.
    pub(super) fn ahead(done: usize, end: usize) -> bool { Self::part(done, end) >= 64 }
    /// Rows from `start` to the last boundary in front of the marker that ends at `end`.
    ///
    /// Scans and packed kernels restart their row groups at every call, up to 64 rows. A cut inside a group shifts all
    /// later groups, so the same prompt would depend on which request came first (#2017). Stay clear of the marker, so that even a one word question can follow.
    fn part(start: usize, end: usize) -> usize {
        end.saturating_sub(HEAD_TAIL).saturating_sub(start) / TILE * TILE
    }
    fn stored(&self, ids: &[u32], salt: Option<CacheSalt>) -> bool {
        self.heads.iter().any(|(k, _)| k.salt == salt && k.ids == ids)
    }
    /// Where a pass from `start` has to stop so that `keep_head` finds the state of the next head. Neither part
    /// may fall below the fast graph's 64-row packing threshold.
    pub(super) fn cut(&self, ends: &[usize], ids: &[u32], salt: Option<CacheSalt>, start: usize) -> Option<usize> {
        ends.iter().filter_map(|&end| {
            let part = Self::part(start, end);
            (part >= 64 && ids.len() - start - part >= HEAD_TAIL && !self.stored(&ids[..start + part], salt)).then_some(start + part)
        }).min()
    }
    /// After a pass: saves the slot's state if a head ends here. Heads are not consumed by a load and independent of
    /// the rotating conversation images. Only a new head evicts one, never while a load is queued.
    pub(super) fn keep_head<G: Graph<Snapshot = I>>(&mut self, g: &mut G, slot: usize, prompt: &[u32], s: &Slot) -> Result<(), String> {
        let n = s.ids.len();
        // A marker just behind the position counts too: the state here is then the head.
        let near = |&end: &usize| end > n && Self::part(n, end) < 64;
        if !self.moves.is_empty() || n < 64 || prompt.len() < n + HEAD_TAIL || self.stored(&s.ids, s.salt) {
            return Ok(());
        }
        let Some(&end) = s.heads.iter().flatten().find(|e| near(e)) else { return Ok(()) };
        let Some(bytes) = g.park_bytes(n).filter(|v| *v <= self.bytes && self.fits(*v)) else { return Ok(()) };
        if self.heads.len() == MAX_HEADS {
            let i = self.heads.iter().position(|(k, _)| !k.proven).unwrap_or(0);
            self.heads.remove(i);
        }
        let (image, actual) = match g.save(slot, n, self.bytes) {
            Err(e) if g.intact() => {
                eprintln!("HEAD skipped slot={slot} pos={n}: {e}");
                return Ok(());
            }
            r => r?,
        };
        if actual != bytes {
            return Err("head size mismatch".into());
        }
        // A bet leaves its digest behind, a second meeting takes it away.
        let proven = !self.seen.contains(&digest(&prompt[..end], s.salt));
        self.heads.push((Key { proven, bytes, ids: s.ids.clone(), salt: s.salt }, image));
        if self.trace {
            eprintln!("HEAD save {slot} {n} {bytes}");
        }
        Ok(())
    }
    pub(super) fn replace(&mut self, slot: usize, s: &mut Slot, incoming: Option<Source>, image: Option<(I, usize, usize)>) {
        // A lone request still displaces somebody. After a quiet period keep that state only
        // if an image is free, never push out another one for it.
        let queued = self.moves.iter().filter(|m| m.out.is_some()).count();
        let out = if (self.pressure || self.parked.len() + queued < self.count)
            && !s.ids.is_empty()
            && s.staged.is_none()
            && s.reservation.is_none()
        {
            Some(Key {
                proven: true,
                bytes: 0,
                ids: std::mem::take(&mut s.ids),
                salt: s.salt,
            })
        } else {
            s.ids.clear();
            None
        };
        if let Some(i) = incoming {
            s.ids.clone_from(&self.entry(i).0.ids)
        }
        if out.is_some() || incoming.is_some() {
            self.moves.push(Move {
                slot,
                out,
                image,
                incoming,
            });
        }
    }
    // Reserve RAM before saving. Protect all donors, including shared ones,
    // and rebase every queued load before the first DMA.
    fn reserve_images<G: Graph<Snapshot = I>>(&mut self, g: &G) {
        let Some(cap) = &self.auto else {
            return;
        };
        let mut total = self.held();
        for m in &mut self.moves {
            let Some(k) = &m.out else {
                continue;
            };
            let Some(n) = g
                .park_bytes(k.ids.len())
                .filter(|&v| v <= self.bytes && v <= cap.budget)
            else {
                m.out = None;
                continue;
            };
            total = total.saturating_add(n);
        }
        while total > cap.budget {
            let Some(index) = (0..self.parked.len()).find(|&i| {
                !self
                    .moves
                    .iter()
                    .any(|m| matches!(m.incoming,Some(Source::Parked(j)) if j==i))
            }) else {
                break;
            };
            total -= self.parked.remove(index).0.bytes;
            for m in &mut self.moves {
                if let Some(Source::Parked(j)) = &mut m.incoming {
                    if *j > index {
                        *j -= 1;
                    }
                }
            }
        }
    }
    pub(super) fn flush<G: Graph<Snapshot = I>>(&mut self, g: &mut G) -> Result<Vec<usize>, String> {
        let mut denied = Vec::new();
        // Indices cannot move until all consumers (including siblings) have loaded.
        // At most one extra image per physical slot during the exchange.
        if self.moves.is_empty() {
            return Ok(denied);
        }
        // A lone move after quiet may only use spare bytes (fits below).
        // A batch still reserves space together, protecting all its donors.
        if self.pressure || self.moves.len() > 1 {
            self.reserve_images(g);
        }
        let mut used = 0u64;
        let mut head = None;
        let mut moves = std::mem::take(&mut self.moves);
        for m in moves.drain(..) {
            if let Some(mut k) = m.out {
                let n = k.ids.len();
                let mut saved = None;
                if let Some(b) = g
                    .park_bytes(n)
                    .filter(|v| *v <= self.bytes && self.fits(*v))
                {
                    let now = std::time::Instant::now();
                    if let Some((image, bytes, _)) = m.image {
                        saved = Some(((image, bytes), b, now));
                    } else { match g.save(m.slot, n, self.bytes) {
                        // Without host memory this conversation starts cold again.
                        Err(e) if g.intact() => eprintln!("PARK skipped slot={} pos={n}: {e}", m.slot),
                        r => saved = Some((r?, b, now)),
                    } }
                }
                if let Some(((image, actual), b, now)) = saved {
                    if b != actual {
                        return Err("parking image size mismatch".into());
                    }
                    k.bytes = actual;
                    self.parked.push((k, image));
                    self.saves += 1;
                    if self.trace {
                        eprintln!(
                            "PARK save {} {} {} {}",
                            m.slot,
                            n,
                            b,
                            now.elapsed().as_micros()
                        );
                    }
                }
            }
            if let Some(i) = m.incoming {
                let now = std::time::Instant::now();
                // Do not publish a prefix whose pages could not be restored.
                if !g.ensure_room(m.slot, self.entry(i).0.ids.len())? {
                    denied.push(m.slot);
                    continue;
                }
                g.load(m.slot, &self.entry(i).1)?;
                if let Source::Parked(index) = i {
                    used |= 1 << index;
                } else if let Source::Head(index) = i {
                    head = Some(index);
                }
                if self.trace && matches!(i, Source::Head(_)) {
                    eprintln!(
                        "HEAD load {} {} {}",
                        m.slot,
                        self.entry(i).0.ids.len(),
                        now.elapsed().as_micros()
                    );
                }
                self.loads += 1;
                if self.trace {
                    eprintln!(
                        "PARK load {} {} {}",
                        m.slot,
                        self.entry(i).0.ids.len(),
                        now.elapsed().as_micros()
                    );
                }
            }
        }
        self.moves = moves;
        if let Some(i) = head {
            let mut h = self.heads.remove(i);
            h.0.proven = true;
            self.heads.push(h);
            self.bets = 0;
        }
        for i in (0..self.count).rev() {
            if used & (1 << i) != 0 {
                self.parked.remove(i);
            }
        }
        let excess = self.parked.len().saturating_sub(self.count);
        self.parked.drain(..excess);
        Ok(denied)
    }
}
impl<G: Graph> Adapter<G> {
    pub fn with_dynamic_parking(self, bytes_per_image: usize) -> Result<Self, &'static str> {
        let mut adapter = self.with_parking(2, bytes_per_image)?;
        adapter.kv.park.auto = Some(capacity::Capacity::new());
        Ok(adapter)
    }
    /// Retain the requested count ceiling, accounting actual image bytes against available RAM.
    pub fn with_budgeted_parking(self, count: usize, bytes: usize) -> Result<Self, &'static str> {
        let mut adapter = self.with_parking(count, bytes)?;
        let mut cap = capacity::Capacity::new();
        cap.fixed_count = Some(count);
        adapter.kv.park.auto = Some(cap);
        Ok(adapter)
    }
    pub fn with_shared_head(mut self, marker: u32) -> Result<Self, &'static str> {
        if !self.kv.park.enabled() || self.kv.serial != 0 {
            return Err("shared head requires parking on a fresh adapter");
        }
        self.kv.park.marker = Some(marker);
        Ok(self)
    }
    /// The template puts tools and the client's system prompt into separate blocks.
    /// `block` is what follows the marker when another system block comes next.
    pub fn with_head_block(mut self, block: Vec<u32>) -> Self {
        self.kv.park.block = block;
        self
    }
    pub fn with_parking(
        mut self,
        count: usize,
        bytes_per_image: usize,
    ) -> Result<Self, &'static str> {
        if self.kv.serial != 0
            || self.kv.ram.limit != 0
            || !(1..=64).contains(&count)
            || bytes_per_image == 0
        {
            return Err("invalid conversation parking configuration");
        }
        self.kv.park.trace = std::env::var("IKARUS_PARK_TRACE").as_deref() == Ok("1");
        self.kv.park.auto = None;
        self.kv.park.count = count;
        self.kv.park.bytes = bytes_per_image;
        Ok(self)
    }
}

#[cfg(test)]
mod budget_tests {
    use super::*;
    #[test]
    fn budget_protects_sibling_loads_and_includes_head() {
        let mut p = Pool::new();
        let mut cap = capacity::Capacity::new();
        cap.budget = 36;
        p.auto = Some(cap);
        p.bytes = 48;
        p.count = 4;
        let key = |n| Key {
            proven: true,
            bytes: 12,
            ids: vec![n; 3],
            salt: None,
        };
        p.heads.push((key(9), vec![9; 3]));
        p.parked = vec![(key(1), vec![1; 3]), (key(2), vec![2; 3])];
        for slot in 0..2 {
            p.moves.push(Move {
                slot,
                image: None,
                out: Some(key(3)),
                incoming: Some(Source::Parked(1)),
            });
        }
        let mut g = super::super::tests::head_setup(2).0.into_graph();
        g.step(0, 0, &[3; 3], false).unwrap();
        g.step(1, 0, &[3; 3], false).unwrap();
        p.flush(&mut g).unwrap();
        assert_eq!((p.loads, p.saves, p.held()), (2, 1, 24));
        assert_eq!(p.parked[0].0.ids, vec![3; 3]);
    }
}
