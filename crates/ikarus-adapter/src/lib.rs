//! Synchronous scheduler ports sharing one resident graph. Only committed,
//! inactive slots can be used as checkpoints. No CPU mirror of device KV.
#![forbid(unsafe_code)]
use ikarus_scheduler::*;
use std::{collections::HashMap, ops::Range, time::Instant};
#[cfg(feature = "device")]
pub mod device;
#[cfg(feature = "device")]
pub mod nano;
mod sample;
mod verify;
pub use verify::{DraftSource, VerifyGraph};
mod park;
mod pass;
pub use pass::Job;
use pass::{ALONE, SHARE};
mod capacity;
pub use capacity::available as available_ram;
mod swap;
mod spill;
mod rest;
mod disk;
pub use disk::DiskOptions;
mod view;
pub use view::{KvView, Place, Talk};
pub use swap::TransferStats;
use swap::*;
#[cfg(test)]
mod tests;

pub struct Row {
    pub logits: Vec<f32>,
    pub hidden: Vec<f32>,
}
/// Logits of one row, all or only the `MAX_CANDIDATES` highest, falling.
pub enum Near {
    Best(Vec<(u32, f32)>),
    Full(Row),
}
/// Live-Zahlen des Graphen für den Monitor (Experten im VRAM und CPU-Worker).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphStats {
    /// Experten je Schicht im VRAM (bei vollständig residentem Modell == `experts_total`).
    pub experts_in_vram: usize,
    /// Gesamtzahl Experten je Schicht im Modell (0 bei Fake-/Testgraphen ohne MoE).
    pub experts_total: usize,
    /// Anzahl MoE-Schichten.
    pub expert_layers: usize,
    /// Aktuelle VRAM-Größe des Expertenpools in Bytes (0 wenn nicht gepoolt).
    pub expert_pool_bytes: usize,
    /// Experten im RAM ausgelagert (Pool aktiv) statt alle fest im VRAM.
    pub experts_offloaded: bool,
    /// Kumulierte Experten-Nutzungen im Pool seit Start.
    pub pool_used: u64,
    /// Kumulierte Nachladungen aus dem RAM seit Start.
    pub pool_missed: u64,
    /// Kumulierte aus dem RAM kopierte Experten-Bytes seit Start.
    pub pool_copied_bytes: u64,
    /// Davon seit Start auf der CPU gerechnet statt kopiert.
    pub pool_cpu: u64,
    /// Aktive CPU-Worker für ausgelagerte Experten (0 solange keine CPU-Expertenworker laufen).
    pub cpu_workers: usize,
    /// Experten aller Schichten: gerade im VRAM, im ganzen Modell.
    pub experts_loaded: usize,
    pub experts_all: usize,
    /// Zugriffe auf die PLE-Tabelle auf der SSD: Lesevorgänge, Zeilen, Bytes, ns. `None`: Modell ohne PLE.
    pub ple: Option<[u64; 4]>,
}
/// One graph owns all physical slots. start=0 requires a full reset.
/// An error after submission is fatal for this graph.
pub trait Graph {
    /// Live-Zahlen zu Experten im VRAM und CPU-Workern für den Monitor.
    fn stats(&self) -> GraphStats { GraphStats::default() }
    /// VRAM the KV of all slots holds right now, for the monitor.
    fn kv_vram(&self) -> usize { 0 }
    /// Everything the byte order of an image depends on. None: images cannot go to a file.
    fn layout(&self) -> Option<String> { None }
    /// What a file needs of an image: a few bytes of its own and the data.
    fn export<'a>(&self, _image: &'a Self::Snapshot) -> Option<(Vec<u8>, std::borrow::Cow<'a, [u8]>)> { None }
    /// The opposite, for the tokens `ids`. `full` off: a turn mark. `fill` delivers exactly `bytes` bytes. No slot changes.
    fn import(&mut self, _ids: &[u32], _full: bool, _meta: &[u8], _bytes: usize, _fill: &mut dyn FnMut(&mut [u8]) -> Result<(), String>) -> Result<Self::Snapshot, String> {
        Err("import unsupported".into())
    }
    /// Pictures among `ids`, so that `adopt_images` can number them anew after a restart. None: they cannot be stored.
    fn pack_images(&self, _ids: &[u32]) -> Option<Vec<u8>> { Some(vec![]) }
    fn adopt_images(&mut self, packed: &[u8], _ids: &mut [u32]) -> bool { packed.is_empty() }
    /// Drop only device pages above the minimum, after a save or eviction.
    fn trim_idle(&mut self, _slot: usize) -> Result<bool, String> { Ok(false) }
    fn load_reserved(&mut self, slot: usize, image: &Self::Snapshot, _end: usize) -> Result<(), String> {
        self.load(slot, image)
    }
    /// False denotes a clean capacity rejection before any recurrent work.
    fn ensure_room(&mut self, _slot: usize, _end: usize) -> Result<bool, String> {
        Ok(true)
    }
    /// `ensure_room` would take places from the expert pool.
    fn needs_experts_room(&mut self, _slot: usize, _end: usize) -> Result<bool, String> { Ok(false) }
    fn verifier(&mut self) -> Option<&mut dyn VerifyGraph> {
        None
    }
    /// Parts of a prompt end on a multiple of this many rows, except for its last one.
    fn alignment(&self) -> usize {
        1
    }
    type Snapshot;
    /// Encode the images in `ids` that are still missing, before any slot changes. False: one of them
    /// cannot be encoded, which costs only its own request. An error is fatal for this graph.
    fn encode_images(&mut self, _ids: &[u32]) -> Result<bool, String> { Ok(true) }
    /// After a failed `save` or `mark`: true if every slot kept its state, so only the copy is missing.
    fn intact(&self) -> bool { false }
    fn park_bytes(&self, _pos: usize) -> Option<usize> { None }
    fn save(
        &mut self,
        _slot: usize,
        _pos: usize,
        _budget: usize,
    ) -> Result<(Self::Snapshot, usize), String> {
        Err("offload unsupported".into())
    }
    fn load(&mut self, _slot: usize, _image: &Self::Snapshot) -> Result<(), String> {
        Err("restore unsupported".into())
    }
    /// Recurrent state at `pos`, the end of a prompt. None: unsupported, nothing saved.
    fn mark(&mut self, _slot: usize, _pos: usize, _reuse: Option<Self::Snapshot>) -> Result<Option<Self::Snapshot>, String> {
        Ok(None)
    }
    /// Continue at the mark. The slot's KV below it has not changed since.
    fn rewind(&mut self, _slot: usize, _mark: &Self::Snapshot) -> Result<(), String> {
        Err("rewind unsupported".into())
    }
    /// Rows of a pass in `Lane::Short`. Zero: the graph keeps no second pass open.
    fn short_rows(&self) -> usize {
        0
    }
    /// Compute all jobs in one pass, with one row per job that ends its prompt. None: `until` has passed, call
    /// again with the same jobs to go on. Meanwhile the other lanes may work and the other slots may decode, save
    /// and load. These may not.
    fn prefill(&mut self, _lane: Lane, jobs: &[Job], _until: Instant) -> Result<Option<Vec<Option<Row>>>, String> {
        let one = jobs.len() == 1;
        jobs.iter().map(|j| self.step_next(j.slot, j.start, j.ids, j.last, Some(j.next).filter(|n| one && !n.is_empty())))
            .collect::<Result<_, _>>().map(Some)
    }
    /// None means unsupported and must leave every slot untouched.
    fn greedy_decode(&mut self, _jobs: &[(usize, usize, u32)]) -> Result<Option<Vec<u32>>, String> {
        Ok(None)
    }
    /// Like `decode`, for draws that need no more than the highest logits. None as in `greedy_decode`.
    fn decode_near(&mut self, _jobs: &[(usize, usize, u32)]) -> Result<Option<Vec<Near>>, String> {
        Ok(None)
    }
    /// Compute one independent decode row per entry in scheduler order.
    fn decode(&mut self, jobs: &[(usize, usize, u32)]) -> Result<Vec<Row>, String> {
        jobs.iter()
            .map(|&(i, p, id)| {
                self.step(i, p, &[id], true)?
                    .ok_or_else(|| "missing logits".into())
            })
            .collect()
    }
    fn shape(&self) -> (usize, usize, usize); // slots, context, chunk
    fn step(
        &mut self,
        slot: usize,
        start: usize,
        ids: &[u32],
        last: bool,
    ) -> Result<Option<Row>, String>;
    /// Only supplied when this graph has a single slot and no competing item.
    fn step_next(
        &mut self,
        slot: usize,
        start: usize,
        ids: &[u32],
        last: bool,
        _next: Option<&[u32]>,
    ) -> Result<Option<Row>, String> {
        self.step(slot, start, ids, last)
    }
}
#[derive(Default)]
struct Slot {
    shared_head: bool,
    /// Ends of leading prompt parts whose state other requests are likely to need. None: not looked up yet.
    heads: Option<Vec<usize>>,
    /// Ends of long heads in this slot's prompt and their digests. Later prompts with the same head wait for the state.
    promised: Vec<(usize, u64)>,
    /// Computed from token 0 in fixed chunks since admission.
    cold: bool,
    lookup: Option<ikarus_lookup::Lookup>,
    mtp_policy: Option<verify::AdaptiveMtp>,
    lease: Option<KvLease>,
    salt: Option<CacheSalt>,
    ids: Vec<u32>,
    used: u64,
    reservation: Option<KvReservation>,
    staged: Option<Vec<u32>>,
}
/// The state at the end of a slot's last prompt. Valid while the slot keeps the same
/// lease epoch and still holds these IDs.
struct Mark<I> {
    ids: Vec<u32>,
    used: u64,
    image: I,
}
struct Hit {
    mark: bool,
    host: Option<park::Source>,
    slot: usize,
    epoch: u64,
    len: usize,
    prompt: usize,
    salt: Option<CacheSalt>,
    promised: Vec<(usize, u64)>,
}
struct ResidentKv<I> {
    pressure: spill::Pressure<I>,
    ram: Ram<I>,
    park: park::Pool<I>,
    rest: rest::Rest<I>,
    disk: disk::Disk<I>,
    slots: Vec<Slot>,
    context: usize,
    serial: u64,
    hit: Option<Hit>,
    /// Smallest prompt that gets a turn mark. None: off.
    mark_min: Option<usize>,
    marks: Vec<Option<Mark<I>>>,
    /// Prompt end per slot, marked before its first decode step.
    want: Vec<Option<usize>>,
    rewinds: Vec<usize>,
    mark_trace: bool,
}
impl<I> ResidentKv<I> {
    /// Cached tokens of a free slot for this prompt, and whether they come from its turn mark.
    fn usable(&self, i: usize, tokens: &[u32], salt: Option<CacheSalt>) -> (usize, bool) {
        let s = &self.slots[i];
        if s.salt != salt {
            return (0, false);
        }
        let full = if s.ids.len() < tokens.len() && tokens.starts_with(&s.ids) { s.ids.len() } else { 0 };
        match &self.marks[i] {
            Some(m) if m.used == s.used
                && m.ids.len() > full
                && m.ids.len() < tokens.len()
                && s.ids.starts_with(&m.ids)
                && tokens.starts_with(&m.ids) => (m.ids.len(), true),
            _ => (full, false),
        }
    }
    fn next(&mut self) -> Result<u64, KvError> {
        self.serial = self.serial.checked_add(1).ok_or(KvError::Backend)?;
        Ok(self.serial)
    }
    fn index(&self, l: KvLease) -> Result<usize, KvError> {
        self.slots
            .iter()
            .position(|s| s.lease == Some(l))
            .ok_or(KvError::Invalid)
    }
    fn pending(&mut self, r: KvReservation) -> Result<&mut Slot, KvError> {
        let i = self.index(r.lease)?;
        let s = &mut self.slots[i];
        if s.reservation != Some(r) {
            return Err(KvError::Invalid);
        }
        Ok(s)
    }
}
impl<I> KvPort for ResidentKv<I> {
    fn deferred(&self, l: KvLease) -> bool {
        !self.pressure.queue.is_empty() && self.pressure.queue.iter().any(|p| p.lease == l)
    }
    fn capacity(&self) -> KvCapacity {
        KvCapacity {
            total_tokens: self.context * self.slots.len(),
            free_tokens: self
                .slots
                .iter()
                .map(|s| {
                    if s.lease.is_none() {
                        self.context
                    } else {
                        self.context - s.ids.len() - s.reservation.map_or(0, |r| r.len)
                    }
                })
                .sum(),
        }
    }
    fn cut(&mut self, l: &KvLease, prompt: &[u32], start: usize) -> Option<usize> {
        let i = self.index(*l).ok()?;
        let s = &mut self.slots[i];
        if !(s.cold || s.shared_head) {
            return None;
        }
        let (park, salt) = (&mut self.park, s.salt);
        let ends = s.heads.get_or_insert_with(|| park.wanted(prompt, salt, start));
        park.cut(ends, prompt, salt, start)
    }
    fn waits(&mut self, prompt: &[u32], salt: Option<CacheSalt>) -> bool {
        if self.slots.iter().all(|s| s.lease.is_none() || s.promised.is_empty()) { return false; }
        let own = self.slots.iter().enumerate().filter(|(_, s)| s.lease.is_none()).map(|(i, _)| self.usable(i, prompt, salt).0).max().unwrap_or(0);
        let len = self.park.best(prompt, salt, own).1;
        let mut wait = false;
        for (end, digest) in self.park.long_ends(prompt, salt, len) {
            let peer = self.slots.iter().find(|s| s.lease.is_some() && s.promised.contains(&(end, digest))
                && park::Pool::<I>::ahead(s.ids.len(), end) && s.heads.as_ref().is_none_or(|h| h.contains(&end)));
            // Not planned yet: tell it that the head is worth keeping.
            if peer.is_some_and(|s| s.heads.is_none()) { self.park.meet(digest); }
            wait |= peer.is_some();
        }
        wait
    }
    fn lookup_prefix(
        &mut self,
        tokens: &[u32],
        salt: Option<CacheSalt>,
    ) -> Result<PrefixMatch, KvError> {
        self.hit = None;
        if tokens.is_empty() || tokens.len() > self.context {
            return Err(KvError::Invalid);
        }
        let (slot, s) = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.lease.is_none())
            .max_by_key(|&(i, s)| (self.usable(i, tokens, salt).0, std::cmp::Reverse(s.used)))
            .ok_or(KvError::WouldBlock)?;
        let (len, marked) = self.usable(slot, tokens, salt);
        if len == 0 && std::env::var("IKARUS_PREFILL_TRACE").as_deref() == Ok("1") {
            // Compare only free slots of the same cache scope. Never log token IDs.
            let (common, stored) = self.slots.iter()
                .filter(|x| x.lease.is_none() && x.salt == salt)
                .map(|x| (tokens.iter().zip(&x.ids).take_while(|(a,b)| a == b).count(), x.ids.len()))
                .max().unwrap_or_default();
            use std::io::Write;
            let _ = writeln!(std::io::stderr().lock(), "IKARUS_MISS {} {common} {stored}", tokens.len());
        }
        let (host, len) = self.park.best(tokens, salt, len);
        if self.park.awaits(tokens, salt, len) {
            // Adapter::admit saves the displaced states and asks again in the same tick.
            self.park.deferred = true;
            return Err(KvError::WouldBlock);
        }
        if self.disk.wish(tokens, salt, len) {
            // Adapter::admit brings the conversation back and asks again in the same tick.
            self.park.deferred = true;
            return Err(KvError::WouldBlock);
        }
        let shared = len == 0 || matches!(host, Some(park::Source::Head(_)));
        self.hit = Some(Hit {
            promised: if shared { self.park.long_ends(tokens, salt, len) } else { vec![] },
            mark: marked && host.is_none(),
            host,
            slot,
            epoch: s.used,
            len,
            prompt: tokens.len(),
            salt,
        });
        Ok(PrefixMatch { cached_tokens: len })
    }
    fn admit(
        &mut self,
        request: RequestId,
        prompt_len: usize,
        prefix: &PrefixMatch,
    ) -> Result<KvLease, KvError> {
        let h = self.hit.take().ok_or(KvError::Invalid)?;
        if h.prompt != prompt_len
            || h.len != prefix.cached_tokens
            || self
                .slots
                .iter()
                .any(|s| s.lease.is_some_and(|l| l.request == request))
        {
            return Err(KvError::Invalid);
        }
        let l = KvLease {
            request,
            token: self.next()?,
        };
        let s = &mut self.slots[h.slot];
        if s.lease.is_some() || s.used != h.epoch {
            return Err(KvError::WouldBlock);
        }
        if h.mark {
            s.ids.truncate(h.len);
            self.rewinds.push(h.slot);
        } else if h.len == 0 || h.host.is_some() {
            self.park.replace(h.slot, s, h.host, self.rest.away[h.slot].take());
        }
        self.want[h.slot] = self.mark_min.filter(|&m| prompt_len >= m).map(|_| prompt_len);
        s.lookup = None;
        s.mtp_policy = None;
        s.shared_head = matches!(h.host, Some(park::Source::Head(_)));
        s.cold = h.len == 0;
        s.heads = None;
        s.promised = h.promised;
        s.salt = h.salt;
        s.lease = Some(l);
        s.used = l.token;
        Ok(l)
    }
    fn reserve(&mut self, l: &KvLease, p: Range<usize>) -> Result<KvReservation, KvError> {
        let i = self.index(*l)?;
        let token = self.next()?;
        let s = &mut self.slots[i];
        if p.is_empty() || p.end > self.context || p.start != s.ids.len() || s.reservation.is_some()
        {
            return Err(KvError::Invalid);
        }
        let r = KvReservation {
            token,
            lease: *l,
            start: p.start,
            len: p.len(),
        };
        s.reservation = Some(r);
        Ok(r)
    }
    fn commit(&mut self, r: KvReservation) -> Result<(), KvError> {
        let s = self.pending(r)?;
        let ids = s.staged.take().ok_or(KvError::Invalid)?;
        s.ids.extend(ids);
        s.reservation = None;
        Ok(())
    }
    fn commit_verified(&mut self, r: KvReservation, kept: usize) -> Result<(), KvError> {
        // The lease owns the entire fixed slot. Only the verified input
        // prefix is staged, never the last output (next tick's anchor).
        if r.len != 1 || !(1..=8).contains(&kept) || r.start + kept > self.context {
            return Err(KvError::Invalid);
        }
        let slot = self.pending(r)?;
        if slot.ids.len() != r.start || slot.staged.as_ref().map(Vec::len) != Some(kept) {
            return Err(KvError::Invalid);
        }
        self.commit(r)
    }
    fn abort(&mut self, r: KvReservation) -> Result<(), KvError> {
        let s = self.pending(r)?;
        s.reservation = None;
        // A graph step has already advanced recurrent state. Never reuse this prefix.
        if s.staged.take().is_some() {
            s.ids.clear();
            s.lookup = None;
        s.mtp_policy = None;
            s.lease = None;
        }
        Ok(())
    }
    fn release(&mut self, l: KvLease) {
        // Cancellation or timeout must never publish a trimmed device prefix.
        if self.deferred(l) {
            self.pressure.queue.retain(|p| p.lease != l);
            if let Ok(i) = self.index(l) {
                self.slots[i].ids.clear();
                self.slots[i].shared_head = false;
            }
        }
        self.ram.remove(l);
        if let Ok(i) = self.index(l) {
            let s = &mut self.slots[i];
            if s.staged.take().is_some() {
                s.ids.clear()
            }
            s.reservation = None;
            s.lookup = None;
        s.mtp_policy = None;
            s.lease = None;
        }
    }
    fn suspend(&mut self, l: KvLease) -> Result<(), KvError> {
        let i = self.index(l)?;
        let s = &self.slots[i];
        if self.ram.pending.is_some()
            || self.ram.saved.len() >= self.ram.limit
            || s.ids.is_empty()
            || s.reservation.is_some()
            || self.ram.blocked
        {
            return Err(KvError::WouldBlock);
        }
        self.ram.pending = Some(Transfer::Save(l, i));
        Ok(())
    }
    fn restore(&mut self, l: KvLease) -> Result<(), KvError> {
        if !self.ram.saved.contains_key(&l) {
            return Err(KvError::Invalid);
        }
        if self.ram.pending.is_some() {
            return Err(KvError::WouldBlock);
        }
        let i = self
            .slots
            .iter()
            .position(|s| s.lease.is_none())
            .ok_or(KvError::WouldBlock)?;
        self.ram.pending = Some(Transfer::Load(l, i));
        Ok(())
    }
    fn poll_events(&mut self) -> Vec<KvEvent> {
        std::mem::take(&mut self.ram.events)
    }
}
enum Selection {
    Full(Row),
    Best(Vec<(u32, f32)>),
    Top(u32),
}
struct Output {
    step: StepId,
    item: ItemId,
    request: RequestId,
    pos: usize,
    row: Selection,
}
struct Executor<G> {
    batch: bool,
    raw_top: bool,
    near: bool,
    /// Every decode request of the step may draft. Only log-probabilities need the ordinary path.
    drafts: bool,
    gpu_top: bool,
    graph: G,
    caps: EngineCaps,
    rows: HashMap<u64, Output>,
    next: u64,
    failure: Option<String>,
}
pub struct Adapter<G: Graph> {
    verify: Option<(DraftSource, usize)>,
    mtp_batch_fallback: bool,
    mtp_adaptive: bool,
    /// The graph brings its own round costs and stops unsure drafts itself (Flash-Next): several requests always share one
    /// step, a single one keeps the fixed depth.
    own_pace: bool,
    /// Round times of the graph for one slot, see `VerifyGraph::round_costs`.
    round_costs: Option<&'static [f64]>,
    pair: verify::Pair,
    joint: verify::Joint,
    lookup_chain: Option<verify::LookupChain>,
    marks_taken: usize,
    rewinds_done: usize,
    /// The passes in progress, short and long. Their slots neither decode nor move.
    passes: [Option<pass::Pass>; 2],
    kv: ResidentKv<G::Snapshot>,
    exec: Executor<G>,
}
impl<G: Graph> Adapter<G> {
    pub fn new(graph: G) -> Result<Self, &'static str> {
        let (slots, context, chunk) = graph.shape();
        if !(1..=8).contains(&slots)
            || context == 0
            || context > 262144
            || chunk == 0
            || chunk > 16384
        {
            return Err("invalid graph shape");
        }
        let caps = EngineCaps {
            max_items_per_step: slots,
            max_decode_tokens_per_step: slots,
            max_tokens_per_step: chunk + slots,
            max_prefill_tokens_per_step: chunk,
            max_short_tokens: graph.short_rows().min(chunk),
            prefill_constraints: PrefillConstraints {
                max_tokens: chunk,
                alignment: graph.alignment(),
                ..Default::default()
            },
            ..Default::default()
        };
        Ok(Self {
            verify: None,
            mtp_batch_fallback: std::env::var("IKARUS_MTP_BATCH_FALLBACK")
                .is_ok_and(|v| v == "1"),
            own_pace: false, round_costs: None,
            mtp_adaptive: std::env::var("IKARUS_MTP_ADAPTIVE").is_ok_and(|v| v == "1"),
            pair: verify::Pair::new(),
            joint: verify::Joint::new(),
            lookup_chain: None,
            marks_taken: 0,
            rewinds_done: 0,
            passes: [None, None],
            kv: ResidentKv {
                pressure: Default::default(),
                ram: Ram::new(),
                park: park::Pool::new(),
                rest: rest::Rest::new(slots),
                disk: disk::Disk::new(slots),
                slots: (0..slots).map(|_| Slot::default()).collect(),
                context,
                serial: 0,
                hit: None,
                mark_min: None,
                marks: (0..slots).map(|_| None).collect(),
                want: vec![None; slots],
                rewinds: vec![],
                mark_trace: false,
            },
            exec: Executor {
                graph,
                caps,
                rows: HashMap::new(),
                next: 0,
                failure: None,
                batch: false,
                raw_top: false,
                near: false,
                drafts: false,
                gpu_top: true,
            },
        })
    }
    /// Enable joint decode submissions. Prefill chunks retain their own sequence axis.
    pub fn with_batching(mut self, enable: bool) -> Self {
        self.exec.batch = enable;
        self
    }
    /// Route multi-slot MTP decode steps (B2..B8) to fast batched RAW decode (with MTP-KV sync).
    pub fn with_mtp_batch_fallback(mut self, enable: bool) -> Self {
        self.mtp_batch_fallback = enable;
        self
    }
    /// Enable per-slot adaptive MTP draft depth (0..=drafts) on B1 based on observed acceptance & round cost.
    pub fn with_mtp_adaptive(mut self, enable: bool) -> Self {
        self.mtp_adaptive = enable;
        self
    }
    /// Lengthen MTP drafts with repeats from the context.
    pub fn with_lookup_chain(mut self, enable: bool) -> Self {
        self.lookup_chain = enable.then(verify::LookupChain::new);
        self
    }
    /// Disable compact GPU selection for diagnostics or host-side consumers.
    pub fn with_gpu_greedy(mut self, enabled: bool) -> Self {
        self.exec.gpu_top = enabled;
        self
    }
    /// Keep the state at the end of every prompt of at least `min` tokens. Clients that send
    /// the history back without the reply's thinking then resume there instead of at the
    /// shared head. One pinned copy of the recurrent state per slot.
    pub fn with_turn_marks(mut self, min: usize) -> Self {
        self.kv.mark_min = Some(min.max(1));
        self.kv.mark_trace = std::env::var("IKARUS_PARK_TRACE").as_deref() == Ok("1");
        self
    }
    pub fn turn_marks(&self) -> (usize, usize) {
        (self.marks_taken, self.rewinds_done)
    }
    pub fn scheduler(&self) -> Result<Scheduler, ConfigError> {
        let caps = self.exec.caps.clone();
        let cfg = SchedulerConfig {
            max_active_requests: caps.max_items_per_step + self.kv.ram.limit,
            per_client_max_active: caps.max_items_per_step.max(4),
            max_tokens_per_step: caps.max_tokens_per_step,
            max_decode_tokens_per_step: caps.max_decode_tokens_per_step,
            max_prefill_tokens_per_step: caps.max_prefill_tokens_per_step,
            kv_preemption_enabled: self.kv.ram.limit > 0,
            kv_restore_failure_policy: ikarus_scheduler::RestoreFailurePolicy::FailRequest,
            // The default budget of 256K covers fewer than eight long agent prompts.
            // The request limit alone bounds the queue (at most 4 bytes per token).
            max_queued_prompt_tokens: SchedulerConfig::default().max_queued_requests * self.kv.context,
            ..Default::default()
        };
        Scheduler::new(
            cfg,
            ModelLimits {
                max_context_tokens: self.kv.context,
            },
            caps,
        )
    }
    pub fn into_graph(self) -> G {
        self.exec.graph
    }
    /// Liefert die aktuellen Graph-Statistiken (Experten im VRAM, CPU-Worker) für den Monitor.
    pub fn graph_stats(&self) -> GraphStats {
        self.exec.graph.stats()
    }
    pub fn cancel(
        &mut self,
        s: &mut Scheduler,
        id: RequestId,
        reason: CancelReason,
        clock: &dyn Clock,
    ) -> CancelAck {
        s.cancel(id, reason, &mut self.kv, clock.now())
    }
    pub fn failure(&self) -> Option<&str> {
        self.exec.failure.as_deref()
    }
    /// One decode round of all running requests, then a share of time for a prefill pass.
    pub fn tick(
        &mut self,
        s: &mut Scheduler,
        clock: &dyn Clock,
    ) -> Result<Option<StepId>, SchedulerError> {
        self.admit(s, clock)?;
        self.rest_idle(clock)?;
        // Rejoin the current batch as soon as pages are available.
        if !self.kv.pressure.queue.is_empty() { self.resume_ready()?; }
        let step = self.lanes(s, clock)?;
        if step.is_some() || self.kv.pressure.queue.is_empty() { return Ok(step); }
        self.resume_pressure(s, clock)?;
        self.lanes(s, clock)
    }
    fn lanes(&mut self, s: &mut Scheduler, clock: &dyn Clock) -> Result<Option<StepId>, SchedulerError> {
        let start = Instant::now();
        let decoded = self.decode_round(s, clock)?;
        if self.exec.failure.is_some() { return Ok(decoded); }
        let time = decoded.map_or(ALONE, |_| start.elapsed() * SHARE);
        Ok(self.prefill(s, clock, time)?.or(decoded))
    }
    /// An executed recurrent step cannot be retried at the old position, so the engine stops here.
    fn fault(&mut self, s: &mut Scheduler, step_id: StepId, detail: String, what: &'static str, clock: &dyn Clock) -> Result<(), SchedulerError> {
        self.exec.failure = Some(detail);
        self.passes = [None, None];
        self.finish(s, step_id, Err(ExecuteError::fatal(what)), clock)
    }
    /// Room for every planned row. False: the plan was given back and one request rejected or paused.
    fn make_plan_fit(&mut self, s: &mut Scheduler, plan: &StepPlan, clock: &dyn Clock) -> Result<bool, SchedulerError> {
        for item in &plan.items {
            let (k, step) = (item.kv, plan.step_id);
            let end = k.start + k.len;
            let room = self.kv.index(k.lease).map_err(|_| "invalid KV lease".to_owned())
                .and_then(|i| self.room(i, end));
            match room {
                Ok(true) => continue,
                Ok(false) if self.kv.pressure.enabled => {
                    s.abort_step(step, &mut self.kv, clock.now())?;
                    self.defer_pressure(k.lease, end, s, clock)?;
                }
                Ok(false) => s.reject_capacity(step, item.request_id, &mut self.kv, clock.now())?,
                Err(e) => self.fault(s, step, e, "KV preflight failed", clock)?,
            }
            return Ok(false);
        }
        Ok(true)
    }
    /// Samples the rows of an executed step and publishes it.
    fn finish(&mut self, s: &mut Scheduler, step_id: StepId, compute: Result<StepOutcome, ExecuteError>, clock: &dyn Clock) -> Result<(), SchedulerError> {
        let sampling = match compute.as_ref().map(|out| s.build_sample_batch(out)) {
            Ok(Ok(batch)) => batch.map(|b| sample::Pick(&self.exec).sample(&b)),
            Ok(Err(e)) => {
                self.exec.rows.clear();
                self.exec.failure = Some("scheduler rejected output".into());
                let _ = s.commit_step(StepCompletion { step_id, compute: Err(ExecuteError::fatal("invalid graph outcome")), sampling: None },
                    &mut self.kv, clock.now());
                return Err(e);
            }
            Err(_) => None,
        };
        self.exec.rows.clear();
        s.commit_step(StepCompletion { step_id, compute, sampling }, &mut self.kv, clock.now())
    }
    fn decode_round(&mut self, s: &mut Scheduler, clock: &dyn Clock) -> Result<Option<StepId>, SchedulerError> {
        let Some(plan) = s.plan_lane(Lane::Decode, &mut self.kv, clock.now())? else { return Ok(None) };
        let step_id = plan.step_id;
        if let Err(e) = self.take_marks(&plan) {
            self.fault(s, step_id, e, "turn mark failed", clock)?;
            return Ok(Some(step_id));
        }
        // The whole group falls back if any request needs the logits.
        let ours = self.exec.gpu_top;
        let all = |f: fn(&SamplingSpec) -> bool| ours && plan.items.iter().all(|i| s.sampling_spec(i.request_id).is_some_and(f));
        self.exec.raw_top = all(sample::raw_top);
        self.exec.near = all(|p| ikarus_sampler::candidate_limit(p).is_some());
        self.exec.drafts = all(|p| !p.logprobs);
        // Reserve mandatory rows before any slot executes. Optional draft rows
        // may fall back to RAW without rejecting a valid anchor.
        if !self.make_plan_fit(s, &plan, clock)? { return Ok(Some(step_id)); }
        let mut verify = self.verify.is_some() && !self.batch_instead(&plan);
        if let Some((_, depth)) = self.verify.filter(|_| verify && self.exec.drafts) {
            for item in &plan.items {
                let k = item.kv;
                let rows = s.verify_budget(item).unwrap_or(1).min(depth + 1);
                if rows <= k.len { continue; }
                match self.kv.index(k.lease).map_err(|_| "invalid KV lease".to_owned()).and_then(|i| self.room(i, k.start + rows)) {
                    Ok(true) => (),
                    Ok(false) => { verify = false; break; }
                    Err(e) => { self.fault(s, step_id, e, "KV preflight failed", clock)?; return Ok(Some(step_id)); }
                }
            }
        }
        if verify && self.try_verify(s, &plan, clock)? {
            return Ok(Some(step_id));
        }
        let t1_slot = if self.mtp_adaptive
            && matches!(self.verify, Some((DraftSource::Mtp, d)) if d >= 2)
            && plan.items.len() == 1
        {
            self.kv.index(plan.items[0].kv.lease).ok()
        } else {
            None
        };
        let batch = self.exec.batch && plan.items.len() > 1;
        let t1_start = (t1_slot.is_some() || batch).then(Instant::now);
        let compute = self.exec.decode(&mut self.kv, &plan);
        if let (Some(idx), Some(start), Ok(_)) = (t1_slot, t1_start, &compute) {
            if let Some(pol) = self.kv.slots[idx].mtp_policy.as_mut() {
                pol.observe_t1(start.elapsed().as_secs_f64() * 1e3);
            }
        }
        if let (true, Some(start), Ok(_)) = (batch, t1_start, &compute) {
            self.observe_batch(&plan, start.elapsed().as_secs_f64() * 1e3);
        }
        self.finish(s, step_id, compute, clock)?;
        Ok(Some(step_id))
    }
}
impl<G: Graph> Adapter<G> {
    /// Before the first decode step of a request its slot holds exactly the prompt.
    fn take_marks(&mut self, plan: &StepPlan) -> Result<(), String> {
        let k = &mut self.kv;
        for item in &plan.items {
            let StepKind::Decode { position, .. } = item.kind else { continue };
            let Ok(i) = k.index(item.kv.lease) else { continue };
            if k.want[i] != Some(position) {
                continue;
            }
            k.want[i] = None;
            let s = &k.slots[i];
            if s.ids.len() != position || s.staged.is_some() {
                continue;
            }
            let reuse = k.marks[i].take().map(|m| m.image);
            let t = Instant::now();
            let image = match self.exec.graph.mark(i, position, reuse) {
                Err(e) if self.exec.graph.intact() => {
                    eprintln!("MARK skipped slot={i} pos={position}: {e}");
                    None
                }
                r => r?,
            };
            if let Some(image) = image {
                if k.mark_trace {
                    eprintln!("MARK save {i} {position} {}", t.elapsed().as_micros());
                }
                k.marks[i] = Some(Mark { ids: s.ids.clone(), used: s.used, image });
                self.marks_taken += 1;
            }
        }
        Ok(())
    }
}
impl<G: Graph> Executor<G> {
    /// Keeps a computed row until the step is sampled.
    fn keep(&mut self, step: StepId, item: &StepItem, row: Selection) -> LogitsHandle {
        self.next += 1;
        self.rows.insert(self.next, Output { step, item: item.item_id, request: item.request_id, pos: item.kv.start + item.kv.len, row });
        LogitsHandle(self.next)
    }
    /// One row for every item of a decode plan.
    fn decode(&mut self, kv: &mut ResidentKv<G::Snapshot>, p: &StepPlan) -> Result<StepOutcome, ExecuteError> {
        let now = Instant::now();
        let invalid = || ExecuteError::backend("invalid plan or stale reservation");
        if self.failure.is_some() {
            return Err(ExecuteError::fatal("graph unavailable"));
        }
        if p.api_version != API_VERSION || p.items.len() > self.caps.max_items_per_step {
            return Err(invalid());
        }
        let mut jobs = Vec::with_capacity(p.items.len());
        for item in &p.items {
            let StepKind::Decode { position, token } = item.kind else { return Err(invalid()) };
            let k = item.kv;
            let i = kv.index(k.lease).map_err(|_| invalid())?;
            let s = &kv.slots[i];
            let r = s.reservation.ok_or_else(invalid)?;
            if k.lease.request != item.request_id
                || position != r.start
                || k.start != position
                || r.len != 1
                || k.len != 1
                || s.staged.is_some()
                || jobs.iter().any(|&(j, _, _)| j == i)
            {
                return Err(invalid());
            }
            jobs.push((i, position, token));
        }
        // From here on the device state moves. An abort must not reuse it.
        for &(i, _, token) in &jobs {
            kv.slots[i].staged = Some(vec![token]);
        }
        let rows = self.rows(&jobs).and_then(|r| if r.len() == jobs.len() { Ok(r) } else { Err("missing decode row".into()) }).map_err(|err| {
            self.failure = Some(err);
            ExecuteError::fatal("decode failed")
        })?;
        let items = p.items.iter().zip(rows).map(|(item, row)| ItemOutcome {
            item_id: item.item_id,
            result: ItemResult::DecodeDone { logits: self.keep(p.step_id, item, row) },
        }).collect();
        Ok(StepOutcome { step_id: p.step_id, items, compute_ns: now.elapsed().as_nanos() as u64 })
    }
    /// The cheapest result the sampling parameters allow.
    fn rows(&mut self, jobs: &[(usize, usize, u32)]) -> Result<Vec<Selection>, String> {
        if !self.batch {
            return jobs.iter().map(|&(i, pos, id)| self.graph.step(i, pos, &[id], true)?.map(Selection::Full).ok_or_else(|| "missing logits".into())).collect();
        }
        if self.raw_top && let Some(ids) = self.graph.greedy_decode(jobs)? {
            return Ok(ids.into_iter().map(Selection::Top).collect());
        }
        if self.near && let Some(rows) = self.graph.decode_near(jobs)? {
            return Ok(rows.into_iter().map(|r| match r { Near::Best(v) => Selection::Best(v), Near::Full(r) => Selection::Full(r) }).collect());
        }
        Ok(self.graph.decode(jobs)?.into_iter().map(Selection::Full).collect())
    }
}
