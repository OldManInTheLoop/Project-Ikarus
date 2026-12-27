//! Ruhende Gespräche haben im VRAM nichts verloren. Das Gespräch behält seinen Slot samt Token und
//! Marke, nur sein Zustand zieht ins RAM um. Kommt die nächste Anfrage dazu, liegt er vor dem ersten Schritt wieder im VRAM.
//! Ausgelöst wird das, sobald der KV einer anderen Anfrage sonst dem Expertenpool Platz nähme, und nach einer Ruhezeit.
//! Reicht das RAM nicht, bleibt alles im VRAM. Vorbild: Basalt parkt bei Speicherdruck zuerst ruhende Gespräche.
use super::*;

/// Bis hierhin gibt ein Slot keine Seiten frei.
const FLOOR: usize = 4096;

pub(super) struct Rest<I> {
    pub(super) enabled: bool,
    /// Ruhezeit in ns. `None`: nur bei Bedarf.
    pub(super) after: Option<Timestamp>,
    /// Je Slot der ausgelagerte Zustand: Abbild, Bytes, Token.
    pub(super) away: Vec<Option<(I, usize, usize)>>,
    since: Vec<Option<Timestamp>>,
    pub(super) out: usize,
    pub(super) back: usize,
}
impl<I> Rest<I> {
    pub(super) fn new(slots: usize) -> Self {
        Self { enabled: false, after: None, away: (0..slots).map(|_| None).collect(), since: vec![None; slots], out: 0, back: 0 }
    }
}
impl<G: Graph> Adapter<G> {
    /// `after`: So lange ruht ein Gespräch, bevor es das VRAM auch ohne Bedarf verlässt.
    pub fn with_rest(mut self, after: Option<std::time::Duration>) -> Self {
        self.kv.rest.enabled = true;
        self.kv.rest.after = after.map(|d| d.as_nanos() as Timestamp);
        self
    }
    /// Ruhende Slots, der am längsten unbenutzte zuerst.
    fn resting(&self) -> Vec<usize> {
        let k = &self.kv;
        let mut v: Vec<_> = (0..k.slots.len()).filter(|&i| k.slots[i].lease.is_none() && k.rest.away[i].is_none() && k.slots[i].ids.len() > FLOOR).collect();
        v.sort_unstable_by_key(|&i| k.slots[i].used);
        v
    }
    /// Sichert den Zustand im RAM und gibt das VRAM frei. `false`: nichts geändert.
    pub(super) fn send_to_rest(&mut self, i: usize) -> Result<bool, String> {
        let n = self.kv.slots[i].ids.len();
        if !self.kv.rest.enabled || n <= FLOOR || self.kv.slots[i].lease.is_some() || self.kv.rest.away[i].is_some() { return Ok(false); }
        let budget = available_ram().unwrap_or(0).saturating_sub(capacity::margin());
        if self.exec.graph.park_bytes(n).is_none_or(|b| b > budget) { return Ok(false); }
        let t = Instant::now();
        let (image, bytes) = match self.exec.graph.save(i, n, budget) {
            Err(e) if self.exec.graph.intact() => { eprintln!("KV rest skipped slot={i} pos={n}: {e}"); return Ok(false); }
            r => r?,
        };
        if !self.exec.graph.trim_idle(i)? { return Ok(false); }
        self.kv.rest.away[i] = Some((image, bytes, n));
        self.kv.rest.out += 1;
        eprintln!("KV rest slot={i} pos={n} bytes={bytes} us={}", t.elapsed().as_micros());
        Ok(true)
    }
    /// Platz im VRAM. Bevor der Expertenpool etwas abgibt, gehen ruhende Gespräche ins RAM.
    pub(super) fn room(&mut self, slot: usize, end: usize) -> Result<bool, String> {
        // Ein offener langer Durchgang leiht sich Plätze des Pools, dann bleibt dessen Größe besser stehen.
        if self.kv.rest.enabled && self.passes.iter().all(Option::is_none) {
            for i in self.resting() {
                if i == slot { continue; }
                if !self.exec.graph.needs_experts_room(slot, end)? { break; }
                self.send_to_rest(i)?;
            }
        }
        self.exec.graph.ensure_room(slot, end)
    }
    /// Holt die Zustände frisch zugelassener Anfragen zurück, vor ihrem ersten Schritt.
    pub(super) fn wake(&mut self, s: &mut Scheduler, clock: &dyn Clock) -> Result<(), SchedulerError> {
        for i in 0..self.kv.slots.len() {
            let Some(lease) = self.kv.slots[i].lease else { continue };
            let Some((image, bytes, n)) = self.kv.rest.away[i].take() else { continue };
            let t = Instant::now();
            let done = match self.room(i, n) {
                Ok(false) => self.reclaim_idle(i, n),
                r => r,
            }.and_then(|room| { if room { self.exec.graph.load_reserved(i, &image, n)?; } Ok(room) });
            match done {
                Ok(true) => {
                    self.kv.rest.back += 1;
                    eprintln!("KV wake slot={i} pos={n} bytes={bytes} us={}", t.elapsed().as_micros());
                }
                // Zu wenig VRAM: Nur diese Anfrage scheitert. Das Gespräch ruht weiter, außer es sollte an seiner Marke beginnen.
                Ok(false) => {
                    let k = &mut self.kv;
                    if k.slots[i].ids.len() == n {
                        k.rest.away[i] = Some((image, bytes, n));
                    } else {
                        k.slots[i].ids.clear();
                        k.slots[i].shared_head = false;
                    }
                    k.want[i] = None;
                    k.rewinds.retain(|&r| r != i);
                    s.reject_restore_capacity(lease, k, clock.now())?;
                }
                Err(e) => {
                    self.exec.failure = Some(e);
                    return Err(SchedulerError::EngineFaulted);
                }
            }
        }
        Ok(())
    }
    /// Lagert aus, was lange genug ruht, und liefert die Zeit bis zum nächsten Mal. `None`: nichts wartet darauf.
    pub fn rest_idle(&mut self, clock: &dyn Clock) -> Result<Option<std::time::Duration>, SchedulerError> {
        if self.passes.iter().any(Option::is_some) || self.exec.failure.is_some() { return Ok(None); }
        let now = clock.now();
        let list = if self.kv.rest.after.is_some() { self.resting() } else { vec![] };
        let after = self.kv.rest.after.unwrap_or(0);
        for i in 0..self.kv.slots.len() { if !list.contains(&i) { self.kv.rest.since[i] = None; } }
        let mut next = None;
        for i in list {
            let since = *self.kv.rest.since[i].get_or_insert(now);
            let mut left = after.saturating_sub(now.saturating_sub(since));
            if left == 0 {
                match self.send_to_rest(i) {
                    Ok(true) => continue,
                    // Kein Platz im RAM: nach einer weiteren Ruhezeit noch einmal.
                    Ok(false) => (self.kv.rest.since[i], left) = (Some(now), after.max(1)),
                    Err(e) => {
                        self.exec.failure = Some(e);
                        return Err(SchedulerError::EngineFaulted);
                    }
                }
            }
            next = Some(next.map_or(left, |n: Timestamp| n.min(left)));
        }
        let disk = self.retire_idle(now);
        Ok(next.into_iter().chain(disk).min().map(std::time::Duration::from_nanos))
    }
}
