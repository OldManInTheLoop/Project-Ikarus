//! Resident linear sequences. One graph, queue and scratch, no host KV mirror.
use super::*;

struct Parked<'m> {
    st: State<'m>,
    pos: usize,
    previous: Vec<u32>,
    shift: i32,
    /// MTP-KV und offene Zelle dieser Folge (nur nach `mtp_enable`).
    mtp: Option<MtpSeq<'m>>,
}
pub struct Resident<'m> {
    engine: std::mem::ManuallyDrop<Engine<'m>>,
    quarantine: bool,
    batch: Option<batch::Workspace<'m>>,
    group: group::Group<'m>,
    parked: Vec<Option<Parked<'m>>>,
    active: usize,
    decode_gemv: bool,
    ring: PleUring<'m>,
    failed: bool,
    /// Angehaltene Durchgänge (kurz, lang) mit ihren Slots, und das Ergebnis eines langen, der vorzeitig enden musste.
    open: [Option<(Vec<usize>, pass::Run)>; 2],
    done: Option<Vec<Option<Output>>>,
    batch_top: Vec<(u32, f32)>,
    /// Host copy of the logits of a verify window, only for requests that draw.
    window: Option<swap::Pinned<'m>>,
    near: Vec<Vec<(u32, f32)>>,
}

impl<'m> Resident<'m> {
    /// False: one of the images cannot be encoded. No slot has changed.
    pub fn encode_images(&mut self, ids: &[u32]) -> Result<bool, E> {
        // Der Kodierer braucht das Ende des Expertenpools selbst.
        if self.engine.lent() && self.engine.lacks_images(ids)? { self.settle()?; }
        self.engine.encode_images(ids)
    }
    /// No step or transfer left the device state unknown.
    pub fn healthy(&self) -> bool { !self.failed && !self.quarantine }
    /// Experts of the whole model: (in VRAM, total).
    pub fn experts_overall(&self) -> (usize, usize) { self.engine.experts_overall() }
    pub fn ple_reads(&self) -> ikarus_loader::ple::PleReads { self.engine.ple_reads() }
    /// CPU threads that compute missing experts.
    pub fn cpu_workers(&self) -> usize { self.engine.cpu_workers() }
    /// Counters of the expert pool since the start.
    pub fn pool_stats(&self) -> Option<PoolStats> { self.engine.pool_stats() }
    /// Live expert residency in VRAM for the monitor: (in_vram, total, layers, pool_bytes, offloaded).
    pub fn expert_vram_info(&self) -> (usize, usize, usize, usize, bool) { self.engine.expert_vram_info() }
    /// Experts live in RAM, the pool in VRAM holds the hot ones.
    pub fn offloaded(&self) -> bool { self.engine.pool.is_some() }
    /// Only after a fenced snapshot or eviction. Preserve the initial mapping.
    pub fn trim_idle(&mut self, slot: usize) -> Result<bool, E> {
        self.select(slot)?;
        let e = &mut self.engine;
        if e.kv_budget.is_none() || e.st.kv_tokens[0].p.size <= grow::FLOOR * KV_TOKEN {
            return Ok(false);
        }
        e.fit_kv(0, true)?;
        e.resume_at(0, &[], 0)?;
        Ok(true)
    }
    /// The slot's KV for `end` tokens would take places from the expert pool.
    pub fn needs_experts_room(&mut self, slot: usize, end: usize) -> Result<bool, E> {
        if self.engine.kv_budget.is_none() || self.engine.pool.is_none() { return Ok(false); }
        let st = if slot == self.active { &self.engine.st } else { &self.parked.get(slot).and_then(Option::as_ref).ok_or("invalid KV slot")?.st };
        if end <= st.kv_tokens[0].p.size / KV_TOKEN { return Ok(false); }
        self.select(slot)?;
        self.engine.kv_lacks(end)
    }
    /// Preflight only grows. Never trim a cached owner before committing a reset.
    pub fn ensure_room(&mut self, slot: usize, end: usize) -> Result<bool, E> {
        if self.engine.kv_budget.is_none() { return Ok(true); }
        let st = if slot == self.active {
            &self.engine.st
        } else {
            &self.parked.get(slot).and_then(Option::as_ref).ok_or("invalid KV slot")?.st
        };
        if end <= st.kv_tokens[0].p.size / KV_TOKEN { return Ok(true); }
        self.select(slot)?;
        match self.fit(end, false) {
            Ok(()) => Ok(true),
            Err(e) if e.is::<grow::NoRoom>() => Ok(false),
            Err(e) => Err(e),
        }
    }

    pub fn new(engine: Engine<'m>, slots: usize) -> Result<Self, E> {
        if !(1..=8).contains(&slots) {
            return Err("slots outside 1..8".into());
        }
        let ring = PleUring::new(&engine.m.ple, 256)?;
        let mut parked = vec![None];
        // Duplicate only state geometry, never the contents of another request.
        let pool = |v: &[Buf<'m>]| v.iter().map(Buf::try_like).collect::<Result<Vec<_>, E>>();
        let s = &engine.st;
        for _ in 1..slots {
            parked.push(Some(Parked {
                pos: 0,
                previous: Vec::new(),
                shift: 0,
                mtp: None,
                st: State {
                    z: s.z,
                    gdn: pool(&s.gdn)?,
                    small: s.small.try_like()?,
                    kv_tokens: pool(&s.kv_tokens)?,
                    kv_status: pool(&s.kv_status)?,
                    index_keys: pool(&s.index_keys)?,
                },
            }));
        }
        Ok(Self {
            engine: std::mem::ManuallyDrop::new(engine),
            quarantine: false,
            batch: None,
            group: Default::default(),
            parked,
            active: 0,
            decode_gemv: false,
            ring,
            failed: false,
            open: [None, None], done: None,
            batch_top: Vec::new(), window: None, near: Vec::new(),
        })
    }
    /// Choose GEMV only for decode, retaining the configured prefill mode.
    /// The same policy must apply to one and many independent requests.
    pub fn with_decode_gemv(mut self, enabled: bool) -> Self {
        self.decode_gemv = enabled;
        self
    }
    /// Per-slot raw argmax. Only for callers that need no logit transformations.
    pub fn decode_top1(&mut self, jobs: &[(usize, usize, u32)]) -> Result<Vec<(u32, f32)>, E> {
        let old = self.engine.greedy;
        self.engine.greedy = true;
        self.engine.top1 = None;
        self.batch_top.clear();
        let result = self.decode_jobs(jobs);
        self.engine.greedy = old;
        result?;
        if jobs.len() == 1 {
            self.batch_top
                .push(self.engine.top1.take().ok_or("missing top1")?);
        }
        if self.batch_top.len() != jobs.len()
            || self
                .batch_top
                .iter()
                .any(|&(id, v)| id >= VOCAB || !v.is_finite())
        {
            self.failed = true;
            return Err("invalid GPU top1".into());
        }
        Ok(std::mem::take(&mut self.batch_top))
    }
    /// Opt into approximate W8A8 projections between completed steps.
    pub fn set_decode_m8(&mut self, policy: DecodeM8) {
        self.engine.decode_m8 = policy;
    }
    /// Count actual M8 submissions, including the final output block.
    pub fn m8_calls(&self) -> u64 {
        self.engine.m8_calls
    }
    pub fn decode_jobs(&mut self, jobs: &[(usize, usize, u32)]) -> Result<Vec<Output>, E> {
        let old = self.engine.mode;
        if self.decode_gemv {
            self.engine.mode = Mode::Decode
        }
        let result = if let &[(i, pos, id)] = jobs {
            self.run(i, pos, &[id], true, None)
                .and_then(|o| o.map(|x| vec![x]).ok_or_else(|| "missing output".into()))
        } else {
            self.decode_batch(jobs)
        };
        self.engine.mode = old;
        result
    }
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.parked.len(), self.engine.ctx_max, self.engine.rows_max)
    }
    /// Only switch at completed step boundaries. New leases must start at zero.
    pub fn run(
        &mut self,
        slot: usize,
        start: usize,
        ids: &[u32],
        last: bool,
        next: Option<&[u32]>,
    ) -> Result<Option<Output>, E> {
        if self.failed
            || slot >= self.parked.len()
            || ids.is_empty()
            || ids.len() > self.engine.rows_max
            || !self.engine.accepts(ids)
            || !self.engine.accepts(next.unwrap_or_default())
        {
            return Err("invalid resident step".into());
        }
        self.select(slot)?;
        if self.engine.verify_open() {
            return Err("step with open verify (accept or abort first)".into());
        }
        if ids.len() > pass::DECODE_ROWS {
            return Ok(self.prefill(true, &[Part { slot, start, ids, last, next: next.unwrap_or_default() }], None)?.and_then(|mut v| v.pop()).flatten());
        }
        if !self.encode_images(ids)? { return Err(BAD_IMAGE.into()); }
        self.failed = true;
        let e = &mut self.engine;
        if start == 0 {
            e.fit_kv(ids.len(), true)?;
            e.reset()?;
        }
        if e.pos != start {
            return Err("resident position mismatch".into());
        }
        let row = e.step_next(&mut self.ring, ids, next, last)?;
        self.failed = false;
        Ok(row)
    }

    fn select(&mut self, slot: usize) -> Result<(), E> {
        if self.failed || slot >= self.parked.len() {
            return Err("invalid or quarantined slot".into());
        }
        let e = &mut self.engine;
        if self.active != slot {
            // Die Prüfpuffer gibt es nur einmal: erst accept/abort, dann Slotwechsel.
            if e.verify_open() {
                return Err("open verify on another slot".into());
            }
            let mut other = self.parked[slot].take().ok_or("slot not parked")?;
            std::mem::swap(&mut other.st, &mut e.st);
            std::mem::swap(&mut other.pos, &mut e.pos);
            std::mem::swap(&mut other.previous, &mut e.previous);
            std::mem::swap(&mut other.shift, &mut e.shift);
            if let (Some(t), Some(o)) = (e.mtp.as_mut(), other.mtp.as_mut()) {
                t.swap_seq(o);
            }
            self.parked[self.active] = Some(other);
            self.active = slot;
        }
        Ok(())
    }
}
mod swap;
mod image;
pub use swap::Snapshot;

// In-flight DMA on an unconfirmed fence must never reference released memory.
impl Drop for Resident<'_> {
    fn drop(&mut self) {
        if self.quarantine || self.engine.idle().is_err() {
            std::mem::forget(std::mem::take(&mut self.parked));
            std::mem::forget(self.batch.take());
            std::mem::forget(std::mem::take(&mut self.group));
            return;
        }
        // SAFETY: initialized in new, never moved out. This is the sole destructor.
        unsafe { std::mem::ManuallyDrop::drop(&mut self.engine) }
    }
}

mod batch;
mod group;
pub use group::GROUP_MAX;
mod prefill;
pub use prefill::Part;
mod verify;
pub use verify::Best;
