use super::*;
pub(super) enum Transfer {
    Save(KvLease, usize),
    Load(KvLease, usize),
}
pub(super) struct Ram<I> {
    pub limit: usize,
    budget: usize,
    pub(super) used: usize,
    pub saved: HashMap<KvLease, (Slot, I, usize)>,
    pub pending: Option<Transfer>,
    pub events: Vec<KvEvent>,
    pub blocked: bool,
    pub stats: TransferStats,
}
#[derive(Default, Clone, Copy, Debug)]
pub struct TransferStats {
    pub saves: u64,
    pub restores: u64,
    pub bytes_out: usize,
    pub bytes_in: usize,
    pub save_ns: u64,
    pub load_ns: u64,
    pub failures: u64,
}
impl<I> Ram<I> {
    pub fn new() -> Self {
        Self {
            limit: 0,
            budget: 0,
            used: 0,
            saved: HashMap::new(),
            pending: None,
            events: vec![],
            blocked: false,
            stats: TransferStats::default(),
        }
    }
    pub fn remove(&mut self, l: KvLease) {
        if let Some((_, _, n)) = self.saved.remove(&l) {
            self.used -= n
        }
    }
}
impl<G: Graph> Adapter<G> {
    /// Configure before constructing the scheduler. The budget is for snapshot payloads.
    pub fn with_offload(mut self, images: usize, bytes: usize) -> Result<Self, &'static str> {
        if self.kv.park.enabled() || self.verify.is_some() || images == 0 || images > 8 || bytes == 0 || self.kv.serial != 0 {
            return Err("invalid RAM configuration");
        }
        self.kv.ram.limit = images;
        self.kv.ram.budget = bytes;
        Ok(self)
    }
    pub fn transfers(&self) -> TransferStats {
        self.kv.ram.stats
    }
    pub(super) fn admit(
        &mut self,
        s: &mut Scheduler,
        clock: &dyn Clock,
    ) -> Result<(), SchedulerError> {
        self.kv.ram.blocked = false;
        self.kv.disk.begin();
        let k = &mut self.kv;
        while !k.ram.saved.is_empty() {
            // DSH may have scheduled a victim even when zero restores were accepted.
            s.restore_waiting(k, clock.now());
            if k.ram.pending.is_none() {
                break;
            }
            self.exec.transfer(k);
            s.poll_kv_events(k, clock.now());
            // Give the restored request at least one step before another eviction.
            k.ram.blocked = true;
        }
        if k.park.enabled() {
            if k.park.failed { return Err(SchedulerError::EngineFaulted); }
            k.park.adjust(s.outstanding());
            k.park.observe(s.outstanding());
        }
        // Each repetition needs a newly displaced slot, so at least one admission.
        loop {
            s.admit_ready(&mut self.kv, clock.now())?;
            if self.kv.pressure.enabled {
                self.make_room()?;
            }
            let k = &mut self.kv;
            if k.park.enabled() {
                let denied = k.park.flush(&mut self.exec.graph).map_err(|err| {
                    k.park.failed = true;
                    self.exec.failure = Some(err);
                    SchedulerError::EngineFaulted
                })?;
                // Admission copied the donor IDs. Invalidate these before releasing the lease.
                for slot in denied {
                    let failed = &mut k.slots[slot];
                    failed.ids.clear();
                    failed.shared_head = false;
                    let lease = failed.lease.ok_or(SchedulerError::EngineFaulted)?;
                    s.reject_restore_capacity(lease, k, clock.now())?;
                }
            }
            self.recall().map_err(|e| {
                self.exec.failure = Some(e);
                SchedulerError::EngineFaulted
            })?;
            self.wake(s, clock)?;
            let k = &mut self.kv;
            rewind(&mut self.exec, k, &mut self.rewinds_done)?;
            if !std::mem::take(&mut k.park.deferred) {
                break;
            }
        }
        let k = &mut self.kv;
        if k.ram.pending.is_some() {
            self.exec.transfer(k);
            s.poll_kv_events(k, clock.now());
            k.ram.blocked = true;
            s.admit_ready(k, clock.now())?;
            rewind(&mut self.exec, k, &mut self.rewinds_done)?;
        }
        Ok(())
    }

    /// Take idle pages for the images about to be restored, as a cold start would.
    fn make_room(&mut self) -> Result<(), SchedulerError> {
        for (slot, end) in self.kv.park.incoming() {
            let room = match self.room(slot, end) {
                Ok(false) => self.reclaim_idle(slot, end),
                r => r,
            };
            if let Err(e) = room {
                self.kv.park.failed = true;
                self.exec.failure = Some(e);
                return Err(SchedulerError::EngineFaulted);
            }
        }
        Ok(())
    }
}
/// Admitted on a turn mark. Restore before the slot's first step.
fn rewind<G: Graph>(exec: &mut Executor<G>, k: &mut ResidentKv<G::Snapshot>, done: &mut usize) -> Result<(), SchedulerError> {
    for slot in std::mem::take(&mut k.rewinds) {
        let m = k.marks[slot].as_ref().ok_or(SchedulerError::EngineFaulted)?;
        let t = Instant::now();
        exec.graph.rewind(slot, &m.image).map_err(|err| {
            exec.failure = Some(err);
            SchedulerError::EngineFaulted
        })?;
        *done += 1;
        if k.mark_trace {
            eprintln!("MARK load {slot} {} {}", m.ids.len(), t.elapsed().as_micros());
        }
    }
    Ok(())
}
impl<G: Graph> Executor<G> {
    fn transfer(&mut self, kv: &mut ResidentKv<G::Snapshot>) {
        let ram = &mut kv.ram;
        let t = Instant::now();
        let event = match ram.pending.take().expect("transfer scheduled") {
            Transfer::Save(l, i) => {
                let request = l.request;
                let slot = &mut kv.slots[i];
                let available = ram.budget - ram.used;
                match self.graph.save(i, slot.ids.len(), available) {
                    Ok((image, n)) if n <= available => {
                        ram.saved.insert(l, (std::mem::take(slot), image, n));
                        ram.used += n;
                        ram.stats.saves += 1;
                        ram.stats.bytes_out += n;
                        ram.stats.save_ns += t.elapsed().as_nanos() as u64;
                        KvEvent::Offloaded { request }
                    }
                    _ => {
                        ram.stats.failures += 1;
                        KvEvent::OffloadFailed {
                            request,
                            error: KvError::Backend,
                        }
                    }
                }
            }
            Transfer::Load(l, i) => {
                let request = l.request;
                let (slot, image, n) = ram.saved.remove(&l).expect("verified lease");
                ram.used -= n;
                kv.slots[i] = Slot::default();
                match self.graph.load(i, &image) {
                    Ok(()) => {
                        kv.slots[i] = slot;
                        ram.stats.restores += 1;
                        ram.stats.bytes_in += n;
                        ram.stats.load_ns += t.elapsed().as_nanos() as u64;
                        KvEvent::RestoreReady { request, lease: l }
                    }
                    Err(_) => {
                        ram.stats.failures += 1;
                        KvEvent::RestoreFailed {
                            request,
                            error: KvError::Backend,
                        }
                    }
                }
            }
        };
        ram.events.push(event);
    }
}

#[cfg(test)]
impl<G: Graph> Executor<G> {
    pub(super) fn transfer_for_test(&mut self, kv: &mut ResidentKv<G::Snapshot>) {
        self.transfer(kv);
    }
}
