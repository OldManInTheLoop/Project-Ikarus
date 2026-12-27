//! PLE: n-gram-Hash-Einbettung. Die Tabelle bleibt auf der SSD.
//!
//! Zeilenberechnung 1:1 nach der Referenz llama.cpp `src/models/qwen4exp.cpp`
//! (`llm_graph_input_ple::set_input`, Stand 3cf03257):
//! Kontext ctx[0] = aktuelles Token, ctx[s] = Vorgänger s Positionen zurück. Ein fehlender
//! Vorgänger oder ein EOS schneidet ab: ab dort ist alles EOS. Das eigene EOS schneidet nicht.
//! Für n = 2..=ngram: mixed = XOR_j (ctx[j] · m[j]) über j < n (Multiplikation mod 2^64),
//! je Kopf h der Gruppe: Zeile = mixed mod vocab[h] + offset[h].

use crate::dataset::Dataset;
use crate::gguf::{Error, Result};
use std::fs::{File, OpenOptions};
use std::os::unix::fs::{FileExt, OpenOptionsExt};

fn bad<T>(s: impl Into<String>) -> Result<T> { Err(Error::Format(format!("PLE: {}", s.into()))) }

#[derive(Clone, Debug)]
pub struct PleHash {
    pub ngram: usize,
    pub per_gram: usize,
    pub eos: u32,
    pub image_token: u32,
    pub multipliers: Vec<u64>,
    pub offsets: Vec<u64>,
    pub vocab: Vec<u64>,
}

impl PleHash {
    pub fn from_dataset(ds: &Dataset) -> Result<Self> {
        let m = ds.meta();
        let u = |k: &str| m.get(&format!("qwen4exp.ple.{k}")).and_then(|v| v.as_u64()).ok_or_else(|| Error::Format(format!("PLE: {k} fehlt")));
        let a = |k: &str| -> Result<Vec<u64>> {
            m.get(&format!("qwen4exp.ple.{k}")).and_then(|v| v.as_array())
                .and_then(|a| a.iter().map(|x| x.as_u64()).collect::<Option<Vec<_>>>())
                .ok_or_else(|| Error::Format(format!("PLE: {k} fehlt")))
        };
        let h = PleHash {
            ngram: u("ngram_size")? as usize, per_gram: u("heads_per_ngram")? as usize,
            eos: u("eos_token_id")? as u32, image_token: u("image_token_id").unwrap_or(0) as u32,
            multipliers: a("layer_multipliers")?, offsets: a("head_offsets")?, vocab: a("head_vocab_sizes")?,
        };
        if h.ngram < 2 { return bad(format!("ngram_size {}", h.ngram)); }
        if h.multipliers.len() != h.ngram { return bad("layer_multipliers-Länge ≠ ngram_size"); }
        if h.offsets.len() != h.n_heads() || h.vocab.len() != h.n_heads() { return bad("head_offsets/head_vocab_sizes-Länge ≠ Köpfe"); }
        for i in 0..h.n_heads() {
            // gleiche Grenzen wie die Referenz
            if h.vocab[i] == 0 || h.offsets[i] + h.vocab[i] > i32::MAX as u64 { return bad(format!("Kopf {i}: Offset/Größe ungültig")); }
        }
        Ok(h)
    }

    pub fn n_heads(&self) -> usize { (self.ngram - 1) * self.per_gram }

    /// Zeilen bis zu dieser Grenze werden adressiert.
    pub fn rows_needed(&self) -> u64 { (0..self.n_heads()).map(|i| self.offsets[i] + self.vocab[i]).max().unwrap_or(0) }

    /// Zeilen-Indizes für ein Token. `prev_oldest_first`: die bis zu `ngram-1` Vorgänger,
    /// ältester zuerst; `None` = fehlt (vor Sequenzbeginn). Schreibt `n_heads()` Werte nach `out`.
    #[allow(clippy::needless_range_loop)] // Indizes wie in der Referenz
    pub fn rows(&self, cur: u32, prev_oldest_first: &[Option<u32>], out: &mut [u32]) {
        debug_assert_eq!(out.len(), self.n_heads());
        let n_prev = prev_oldest_first.len();
        let mut ctx = [0u64; 8];
        debug_assert!(self.ngram <= ctx.len());
        ctx[0] = cur as u64;
        let mut cut = false;
        for s in 1..self.ngram {
            let t = if cut || s > n_prev { None } else { prev_oldest_first[n_prev - s] };
            cut = cut || t.is_none() || t == Some(self.eos);
            ctx[s] = if cut { self.eos as u64 } else { t.unwrap() as u64 };
        }
        for n in 2..=self.ngram {
            let mut mixed = ctx[0].wrapping_mul(self.multipliers[0]);
            for j in 1..n { mixed ^= ctx[j].wrapping_mul(self.multipliers[j]); }
            let base = (n - 2) * self.per_gram;
            for g in 0..self.per_gram {
                let h = base + g;
                out[h] = (mixed % self.vocab[h] + self.offsets[h]) as u32;
            }
        }
    }
}

/// Zugriffe auf die Tabelle seit dem Start: Lesevorgänge (je Abschnitt einer), gelesene Zeilen, Bytes von der SSD in ganzen 4-KiB-Blöcken,
/// Dauer in ns. Lesen zwei Bahnen zugleich, zählt die Dauer beider.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PleReads { pub calls: u64, pub rows: u64, pub bytes: u64, pub ns: u64 }
#[derive(Default)]
struct Counter([std::sync::atomic::AtomicU64; 4]);

/// Lesezugriff auf die PLE-Tabelle auf der SSD. Immer direkt, nie über einen Zwischenspeicher im RAM.
pub struct PleTable {
    count: Counter,
    file: File,
    direct: bool,
    data_offset: u64,
    pub row_bytes: usize,
    pub n_rows: u64,
}

const DIRECT_ALIGN: u64 = 4096;

/// Neon-2 (P0 R1): Ring-Schnittstelle für deterministische CPU-Fehlerinjektion (EIO, Kurzlesen, Submit-Fehler).
trait PleRingBackend {
    fn entries(&self) -> usize;
    unsafe fn push_read(&mut self, fd: i32, buf: *mut u8, len: u32, off: u64, user: u64) -> bool;
    fn pending_sq(&self) -> u32;
    fn withdraw_sq(&mut self) -> u32;
    fn submit(&mut self, min_complete: u32) -> std::io::Result<u32>;
    fn wait_cqe(&mut self, min_complete: u32) -> std::io::Result<()>;
    fn pop(&mut self) -> Option<(u64, i32)>;
}

impl PleRingBackend for crate::uring::Ring {
    fn entries(&self) -> usize { self.entries as usize }
    unsafe fn push_read(&mut self, fd: i32, buf: *mut u8, len: u32, off: u64, user: u64) -> bool {
        unsafe { crate::uring::Ring::push_read(self, fd, buf, len, off, user) }
    }
    fn pending_sq(&self) -> u32 { crate::uring::Ring::pending_sq(self) }
    fn withdraw_sq(&mut self) -> u32 { crate::uring::Ring::withdraw_sq(self) }
    fn submit(&mut self, min_complete: u32) -> std::io::Result<u32> { crate::uring::Ring::submit(self, min_complete) }
    fn wait_cqe(&mut self, min_complete: u32) -> std::io::Result<()> { crate::uring::Ring::wait_cqe(self, min_complete) }
    fn pop(&mut self) -> Option<(u64, i32)> { crate::uring::Ring::pop(self) }
}

/// Neon-2 (P0 R1): Kern-Ausführung für `PleUring::read_rows` mit vollständiger Inflight-Buchhaltung,
/// sicherem Drain aller noch laufenden Kernel-Aufträge bei EIO/Kurzlesen/Submit-Fehler und dauerhafter
/// Ringsperre (`poisoned`), falls ein laufender Auftrag nicht sauber abgeholt werden kann.
#[allow(clippy::too_many_arguments)]
fn read_rows_on_ring<R: PleRingBackend>(
    ring: &mut R,
    slots_base: *mut u8,
    slot_bytes: usize,
    depth: usize,
    inflight: &mut usize,
    poisoned: &mut bool,
    fd: i32,
    data_offset: u64,
    rb: usize,
    n_rows: u64,
    rows: &[u32],
    out: &mut [u8],
) -> Result<()> {
    if *poisoned || *inflight != 0 {
        return bad("PLE-Ring nach Fehler gesperrt (ausstehende Aufträge oder defekter Zustand)");
    }
    if out.len() != rows.len() * rb { return bad("Ausgabepuffer hat falsche Länge"); }
    if let Some(&r) = rows.iter().find(|&&r| r as u64 >= n_rows) { return bad(format!("Zeile {r} ≥ {n_rows}")); }
    if rows.is_empty() { return Ok(()); }

    // freie Plätze; user_data = Zeilennummer << 20 | Platz
    let mut free: Vec<usize> = (0..depth).rev().collect();
    let (mut next, mut done, mut queued) = (0usize, 0usize, 0usize);
    let mut first_err: Option<Error> = None;

    while done < rows.len() && first_err.is_none() {
        while next < rows.len() && !free.is_empty() {
            let slot = *free.last().unwrap();
            let off = data_offset + rows[next] as u64 * rb as u64;
            let start = off / DIRECT_ALIGN * DIRECT_ALIGN;
            let len = ((off + rb as u64).div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN - start) as u32;
            let buf = unsafe { slots_base.add(slot * slot_bytes) };
            if !unsafe { ring.push_read(fd, buf, len, start, ((next as u64) << 20) | slot as u64) } { break; }
            free.pop();
            next += 1;
            queued += 1;
        }
        let target_min = 1u32.min((queued + *inflight) as u32);
        match ring.submit(target_min) {
            Ok(_) => {
                let rem = ring.pending_sq() as usize;
                let consumed = queued.saturating_sub(rem);
                *inflight += consumed;
                queued = rem;
            }
            Err(e) => {
                let rem = ring.pending_sq() as usize;
                let consumed = queued.saturating_sub(rem);
                *inflight += consumed;
                let _ = ring.withdraw_sq();
                queued = 0;
                first_err = Some(Error::Io(e));
                break;
            }
        }
        while let Some((u, res)) = ring.pop() {
            if *inflight == 0 {
                // Unerwartete/veraltete CQE: Ring dauerhaft sperren.
                *poisoned = true;
                return bad("unerwartete PLE-Fertigmeldung");
            }
            *inflight -= 1;
            let (i, slot) = ((u >> 20) as usize, (u & 0xfffff) as usize);
            free.push(slot);
            if first_err.is_some() {
                continue;
            }
            if res < 0 {
                first_err = Some(Error::Io(std::io::Error::from_raw_os_error(-res)));
                continue;
            }
            let off = data_offset + rows[i] as u64 * rb as u64;
            let s = (off % DIRECT_ALIGN) as usize;
            if (res as usize) < s + rb {
                first_err = Some(Error::Format(format!("PLE: kurzer Lesevorgang Zeile {}", rows[i])));
                continue;
            }
            let src = unsafe { std::slice::from_raw_parts(slots_base.add(slot * slot_bytes + s), rb) };
            out[i * rb..(i + 1) * rb].copy_from_slice(src);
            done += 1;
        }
    }

    if let Some(err) = first_err {
        // Noch nicht übergebene SQEs zurückziehen, dann alle bereits im Kernel laufenden Aufträge abholen.
        if queued > 0 {
            let _ = ring.withdraw_sq();
        }
        while *inflight > 0 {
            let mut drained = false;
            while ring.pop().is_some() {
                if *inflight > 0 { *inflight -= 1; }
                drained = true;
            }
            if *inflight == 0 { break; }
            if !drained && ring.wait_cqe(1).is_err() {
                // Laufende Kernel-Aufträge nicht abholbar: Ring dauerhaft sperren!
                *poisoned = true;
                break;
            }
        }
        return Err(err);
    }
    Ok(())
}

/// Versuche je Aufruf. Lesen ist wiederholbar, solange der Ring sauber geleert wurde.
const READ_TRIES: usize = 3;

/// `read_rows_on_ring` mit Wiederholung bei E/A-Fehlern und kurzen Lesevorgängen. Eingabefehler und ein gesperrter
/// Ring werden sofort gemeldet. Ohne Wiederholung beendet ein einzelner Lesefehler den Server.
#[allow(clippy::too_many_arguments)]
fn read_rows_retry<R: PleRingBackend>(
    ring: &mut R, slots_base: *mut u8, slot_bytes: usize, depth: usize, inflight: &mut usize, poisoned: &mut bool,
    fd: i32, data_offset: u64, rb: usize, n_rows: u64, rows: &[u32], out: &mut [u8],
) -> Result<()> {
    let valid = out.len() == rows.len() * rb && rows.iter().all(|&r| (r as u64) < n_rows);
    let mut tries = 0;
    loop {
        tries += 1;
        let r = read_rows_on_ring(ring, slots_base, slot_bytes, depth, inflight, poisoned, fd, data_offset, rb, n_rows, rows, out);
        match r {
            Err(e) if valid && tries < READ_TRIES && !*poisoned && *inflight == 0 =>
                eprintln!("PLE: Lesefehler, Versuch {tries}/{READ_TRIES}: {e}"),
            r => return r,
        }
    }
}

/// Höchstzahl der Ringe für lange Abschnitte.
const LANES: usize = 4;

/// PLE-Leser mit io_uring und O_DIRECT: viele Zeilen gleichzeitig im Flug, bei langen Abschnitten auf mehreren Ringen.
/// Wiederverwendbar über Schritte; je Strom (Faden) einer.
pub struct PleUring<'t> { table: &'t PleTable, lanes: Vec<Lane> }

/// Ein Ring mit seinen Puffern.
struct Lane { ring: crate::uring::Ring, slots: Option<Aligned>, slot_bytes: usize, depth: usize, inflight: usize, poisoned: bool }
// SAFETY: Ring und Puffer gehören allein dieser Struktur, benutzt werden sie nur über `&mut`.
unsafe impl Send for Lane {}

impl<'t> PleUring<'t> {
    pub fn new(table: &'t PleTable, depth: usize) -> Result<Self> {
        if !table.direct { return bad("io_uring-Leser verlangt O_DIRECT"); }
        Ok(PleUring { table, lanes: vec![Lane::new(table, depth)?] })
    }

    /// Wie `PleTable::read_rows`, aber alle Zeilen über einen Ring mit bis zu `depth` Lesevorgängen im Flug.
    pub fn read_rows(&mut self, rows: &[u32], out: &mut [u8]) -> Result<()> {
        let t = std::time::Instant::now();
        let read = self.read_all(rows, out)?;
        self.table.counted(read.as_deref().unwrap_or(rows), t.elapsed());
        Ok(())
    }
    /// Liefert die wirklich gelesenen Zeilen, wenn es andere sind als `rows`.
    fn read_all(&mut self, rows: &[u32], out: &mut [u8]) -> Result<Option<Vec<u32>>> {
        const LANE: usize = 4096;
        let rb = self.table.row_bytes;
        if rows.len() < 2 * LANE || out.len() != rows.len() * rb { return self.lanes[0].read(self.table, rows, out).map(|()| None); }
        // Langer Abschnitt: jede Zeile nur einmal, verteilt auf mehrere Ringe.
        let mut by: Vec<u64> = rows.iter().enumerate().map(|(i, &r)| (r as u64) << 32 | i as u64).collect();
        by.sort_unstable();
        let (mut once, mut from) = (Vec::with_capacity(rows.len()), vec![0u32; rows.len()]);
        for v in by {
            if once.last() != Some(&((v >> 32) as u32)) { once.push((v >> 32) as u32); }
            from[v as u32 as usize] = once.len() as u32 - 1;
        }
        let mut raw = vec![0u8; once.len() * rb];
        while self.lanes.len() < LANES.min(once.len().div_ceil(LANE)) { self.lanes.push(Lane::new(self.table, self.lanes[0].depth)?); }
        let per = once.len().div_ceil(self.lanes.len());
        let t = self.table;
        std::thread::scope(|s| {
            let hs: Vec<_> = self.lanes.iter_mut().zip(once.chunks(per).zip(raw.chunks_mut(per * rb)))
                .map(|(l, (r, o))| s.spawn(move || l.read(t, r, o))).collect();
            // Erst alle abwarten, dann den ersten Fehler melden.
            let done: Vec<_> = hs.into_iter().map(|h| h.join().expect("PLE-Lesefaden")).collect();
            done.into_iter().collect::<Result<()>>()
        })?;
        for (o, &i) in out.chunks_exact_mut(rb).zip(&from) { o.copy_from_slice(&raw[i as usize * rb..][..rb]); }
        Ok(Some(once))
    }
}

impl Lane {
    fn new(table: &PleTable, depth: usize) -> Result<Self> {
        let ring = crate::uring::Ring::new(depth as u32)?;
        let depth = ring.entries();
        let slot_bytes = 2 * DIRECT_ALIGN as usize + (table.row_bytes).next_multiple_of(DIRECT_ALIGN as usize);
        Ok(Lane { ring, slots: Some(Aligned::new(slot_bytes * depth)), slot_bytes, depth, inflight: 0, poisoned: false })
    }

    fn read(&mut self, t: &PleTable, rows: &[u32], out: &mut [u8]) -> Result<()> {
        use std::os::fd::AsRawFd;
        let Some(slots) = self.slots.as_ref() else { return bad("PLE-Ring nach Fehler gesperrt") };
        read_rows_retry(&mut self.ring, slots.ptr, self.slot_bytes, self.depth, &mut self.inflight, &mut self.poisoned,
            t.file.as_raw_fd(), t.data_offset, t.row_bytes, t.n_rows, rows, out)
    }
}

impl Drop for Lane {
    fn drop(&mut self) {
        // Neon-2 (P0 R1): Laufende Kernel-DMAs vor Freigabe von `slots` abholen; bei Fehler Puffer leaken statt UAF.
        while self.inflight > 0 {
            let mut drained = false;
            while self.ring.pop().is_some() {
                if self.inflight > 0 { self.inflight -= 1; }
                drained = true;
            }
            if self.inflight == 0 { break; }
            if !drained && self.ring.wait_cqe(1).is_err() {
                if let Some(s) = self.slots.take() {
                    std::mem::forget(s);
                }
                break;
            }
        }
    }
}

/// 4-KiB-ausgerichteter Puffer für O_DIRECT.
struct Aligned { ptr: *mut u8, layout: std::alloc::Layout }
impl Aligned {
    fn new(len: usize) -> Self {
        let layout = std::alloc::Layout::from_size_align(len, DIRECT_ALIGN as usize).unwrap();
        // SAFETY: Größe > 0, Layout gültig.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null());
        Aligned { ptr, layout }
    }
    fn buf(&mut self) -> &mut [u8] { unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) } }
}
impl Drop for Aligned { fn drop(&mut self) { unsafe { std::alloc::dealloc(self.ptr, self.layout) } } }

impl PleTable {
    fn counted(&self, rows: &[u32], t: std::time::Duration) {
        let rb = self.row_bytes as u64;
        let blocks: u64 = rows.iter().map(|&r| { let at = self.data_offset + r as u64 * rb; (at + rb).div_ceil(DIRECT_ALIGN) - at / DIRECT_ALIGN }).sum();
        for (c, v) in self.count.0.iter().zip([1, rows.len() as u64, blocks * DIRECT_ALIGN, t.as_nanos() as u64]) { c.fetch_add(v, std::sync::atomic::Ordering::Relaxed); }
    }
    /// Zugriffe über `PleUring` seit dem Start.
    pub fn reads(&self) -> PleReads {
        let [calls, rows, bytes, ns] = [0, 1, 2, 3].map(|i| self.count.0[i].load(std::sync::atomic::Ordering::Relaxed));
        PleReads { calls, rows, bytes, ns }
    }
    /// `direct`: mit O_DIRECT lesen (kein Seitencache im RAM).
    pub fn open(ds: &Dataset, direct: bool) -> Result<Self> {
        let l = ds.tensor("per_layer_token_embd.weight").ok_or_else(|| Error::Format("PLE: Tabelle fehlt".into()))?;
        let (be, bb) = l.info.ty.block();
        if l.info.dims.len() != 2 || l.info.dims[0] % be != 0 { return bad("Tabellenform"); }
        let row_bytes = (l.info.dims[0] / be * bb) as usize;
        let path = &ds.shards[l.shard].path;
        let mut o = OpenOptions::new();
        o.read(true);
        if direct { o.custom_flags(libc::O_DIRECT); }
        let file = o.open(path)?;
        let t = PleTable { file, direct, data_offset: l.file_offset, row_bytes, n_rows: l.info.dims[1], count: Default::default() };
        let h = PleHash::from_dataset(ds)?;
        if h.rows_needed() > t.n_rows { return bad(format!("Hash adressiert {} Zeilen, Tabelle hat {}", h.rows_needed(), t.n_rows)); }
        Ok(t)
    }

    /// Liest die Zeilen `rows` hintereinander nach `out` (`rows.len() · row_bytes`), verteilt auf `threads` Fäden.
    pub fn read_rows(&self, rows: &[u32], out: &mut [u8], threads: usize) -> Result<()> {
        let rb = self.row_bytes;
        if out.len() != rows.len() * rb { return bad("Ausgabepuffer hat falsche Länge"); }
        if let Some(&r) = rows.iter().find(|&&r| r as u64 >= self.n_rows) { return bad(format!("Zeile {r} ≥ {}", self.n_rows)); }
        let threads = threads.clamp(1, rows.len().max(1));
        let per = rows.len().div_ceil(threads);
        std::thread::scope(|s| {
            let hs: Vec<_> = rows.chunks(per).zip(out.chunks_mut(per * rb))
                .map(|(rs, os)| s.spawn(move || self.read_part(rs, os))).collect();
            hs.into_iter().try_for_each(|h| h.join().expect("PLE-Lesefaden"))
        })
    }

    fn read_part(&self, rows: &[u32], out: &mut [u8]) -> Result<()> {
        let rb = self.row_bytes;
        if !self.direct {
            for (r, o) in rows.iter().zip(out.chunks_exact_mut(rb)) {
                self.file.read_exact_at(o, self.data_offset + *r as u64 * rb as u64)?;
            }
            return Ok(());
        }
        // Eine Zeile kann eine 4-KiB-Grenze kreuzen: höchstens zwei Blöcke.
        let mut a = Aligned::new(2 * DIRECT_ALIGN as usize + rb.next_multiple_of(DIRECT_ALIGN as usize));
        for (r, o) in rows.iter().zip(out.chunks_exact_mut(rb)) {
            let off = self.data_offset + *r as u64 * rb as u64;
            let start = off / DIRECT_ALIGN * DIRECT_ALIGN;
            let end = (off + rb as u64).div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN;
            let len = (end - start) as usize;
            let buf = &mut a.buf()[..len];
            let s = (off - start) as usize;
            // Der letzte Block darf am Dateiende kürzer sein; nur die Zeile selbst muss vollständig sein.
            let mut got = 0;
            while got < s + rb {
                match self.file.read_at(&mut buf[got..], start + got as u64) {
                    Ok(0) => return bad(format!("Zeile {r} endet hinter dem Dateiende")),
                    Ok(n) => got += n,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(e) => return Err(e.into()),
                }
                // O_DIRECT verlangt ausgerichtete Fortsetzung; ein nicht ausgerichteter Rest ist das Dateiende.
                if got < s + rb && !got.is_multiple_of(DIRECT_ALIGN as usize) { return bad(format!("kurzer Lesevorgang Zeile {r}")); }
            }
            o.copy_from_slice(&buf[s..s + rb]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    #[derive(Clone, Copy)]
    enum Fault {
        Ok,
        Eio,
        ShortRead(usize),
    }

    struct PendingSqe {
        buf: *mut u8,
        len: u32,
        off: u64,
        user: u64,
    }

    /// Deterministischer CPU-Mock-Ring für P0 R1 (EIO, Kurzlesen, Submit-Fehler, verzögerte CQEs, Drain-Fehler).
    struct MockRing {
        entries: usize,
        backing: Vec<u8>,
        sq: VecDeque<PendingSqe>,
        in_kernel: VecDeque<PendingSqe>,
        cq: VecDeque<(u64, i32)>,
        faults: VecDeque<Fault>,
        submit_fail_at: Option<usize>,
        submit_calls: usize,
        wait_fail: bool,
        max_complete_per_submit: usize,
        total_submitted_to_kernel: usize,
        total_popped: usize,
    }

    impl MockRing {
        fn new(entries: usize, backing: Vec<u8>) -> Self {
            Self {
                entries,
                backing,
                sq: VecDeque::new(),
                in_kernel: VecDeque::new(),
                cq: VecDeque::new(),
                faults: VecDeque::new(),
                submit_fail_at: None,
                submit_calls: 0,
                wait_fail: false,
                max_complete_per_submit: usize::MAX,
                total_submitted_to_kernel: 0,
                total_popped: 0,
            }
        }

        fn complete_one(&mut self) {
            if let Some(sqe) = self.in_kernel.pop_front() {
                let fault = self.faults.pop_front().unwrap_or(Fault::Ok);
                let res = match fault {
                    Fault::Ok => {
                        let start = sqe.off as usize;
                        let end = (start + sqe.len as usize).min(self.backing.len());
                        let n = end.saturating_sub(start);
                        unsafe {
                            std::ptr::copy_nonoverlapping(self.backing.as_ptr().add(start), sqe.buf, n);
                        }
                        n as i32
                    }
                    Fault::Eio => -libc::EIO,
                    Fault::ShortRead(n) => {
                        let start = sqe.off as usize;
                        let take = n.min(self.backing.len().saturating_sub(start));
                        unsafe {
                            std::ptr::copy_nonoverlapping(self.backing.as_ptr().add(start), sqe.buf, take);
                        }
                        take as i32
                    }
                };
                self.cq.push_back((sqe.user, res));
            }
        }
    }

    impl PleRingBackend for MockRing {
        fn entries(&self) -> usize { self.entries }
        unsafe fn push_read(&mut self, _fd: i32, buf: *mut u8, len: u32, off: u64, user: u64) -> bool {
            if self.sq.len() >= self.entries { return false; }
            self.sq.push_back(PendingSqe { buf, len, off, user });
            true
        }
        fn pending_sq(&self) -> u32 { self.sq.len() as u32 }
        fn withdraw_sq(&mut self) -> u32 {
            let n = self.sq.len() as u32;
            self.sq.clear();
            n
        }
        fn submit(&mut self, min_complete: u32) -> std::io::Result<u32> {
            self.submit_calls += 1;
            if self.submit_fail_at == Some(self.submit_calls) {
                return Err(std::io::Error::from_raw_os_error(libc::EIO));
            }
            let moved = self.sq.len() as u32;
            while let Some(s) = self.sq.pop_front() {
                self.in_kernel.push_back(s);
                self.total_submitted_to_kernel += 1;
            }
            let to_complete = (min_complete as usize).max(1).min(self.max_complete_per_submit);
            for _ in 0..to_complete {
                if self.in_kernel.is_empty() { break; }
                self.complete_one();
            }
            Ok(moved)
        }
        fn wait_cqe(&mut self, min_complete: u32) -> std::io::Result<()> {
            if self.wait_fail {
                return Err(std::io::Error::from_raw_os_error(libc::EIO));
            }
            for _ in 0..min_complete.max(1) {
                if self.in_kernel.is_empty() { break; }
                self.complete_one();
            }
            Ok(())
        }
        fn pop(&mut self) -> Option<(u64, i32)> {
            let c = self.cq.pop_front()?;
            self.total_popped += 1;
            Some(c)
        }
    }

    fn make_backing(data_offset: u64, rb: usize, n_rows: usize) -> Vec<u8> {
        let total = (data_offset as usize + n_rows * rb).next_multiple_of(DIRECT_ALIGN as usize) + DIRECT_ALIGN as usize;
        let mut v = vec![0u8; total];
        for r in 0..n_rows {
            let off = data_offset as usize + r * rb;
            for j in 0..rb {
                v[off + j] = ((r * 31 + j * 7 + 13) & 0xff) as u8;
            }
        }
        v
    }

    #[test]
    fn r1_eio_short_read_and_submit_error_drain_inflight_no_stale_reuse() {
        let rb = 256usize;
        let data_offset = 192u64; // realer unaligned GGUF-Offset wie in ple.txt
        let n_rows = 256u64;
        let backing = make_backing(data_offset, rb, n_rows as usize);
        let depth = 8usize;
        let slot_bytes = 2 * DIRECT_ALIGN as usize + rb.next_multiple_of(DIRECT_ALIGN as usize);
        let slots = Aligned::new(slot_bytes * depth);

        // 1. EIO mit 4 laufenden Aufträgen (nur 2 pro submit fertig -> 2 bleiben im Kernel und müssen gedraint werden!)
        {
            let mut ring = MockRing::new(depth, backing.clone());
            ring.max_complete_per_submit = 2;
            ring.faults = VecDeque::from([Fault::Ok, Fault::Eio, Fault::Ok, Fault::Ok]);
            let (mut inflight, mut poisoned) = (0usize, false);
            let mut out = vec![0xAAu8; 4 * rb];
            let err = read_rows_on_ring(&mut ring, slots.ptr, slot_bytes, depth, &mut inflight, &mut poisoned, -1, data_offset, rb, n_rows, &[1, 2, 3, 4], &mut out);
            assert!(err.is_err(), "EIO must fail");
            assert_eq!(inflight, 0, "all in-flight completions must be drained");
            assert!(!poisoned);
            assert_eq!(ring.in_kernel.len(), 0);
            assert_eq!(ring.cq.len(), 0);
            assert_eq!(ring.total_submitted_to_kernel, ring.total_popped);

            // Folgelauf (B1 = 16 Zeilen) darf keine alten CQEs sehen und muss exakte Daten liefern.
            ring.max_complete_per_submit = usize::MAX;
            let b1_rows: Vec<u32> = (10..26).collect();
            let mut out_b1 = vec![0u8; b1_rows.len() * rb];
            read_rows_on_ring(&mut ring, slots.ptr, slot_bytes, depth, &mut inflight, &mut poisoned, -1, data_offset, rb, n_rows, &b1_rows, &mut out_b1).unwrap();
            assert_eq!(inflight, 0);
            for (i, &r) in b1_rows.iter().enumerate() {
                let off = data_offset as usize + r as usize * rb;
                assert_eq!(&out_b1[i * rb..(i + 1) * rb], &backing[off..off + rb]);
            }
        }

        // 2. Kurzlesen mit 4 laufenden Aufträgen -> Drain aller alten Aufträge + sauberer B8-Folgelauf (128 Zeilen)
        {
            let mut ring = MockRing::new(depth, backing.clone());
            ring.max_complete_per_submit = 2;
            ring.faults = VecDeque::from([Fault::Ok, Fault::ShortRead(100), Fault::Ok, Fault::Ok]);
            let (mut inflight, mut poisoned) = (0usize, false);
            let mut out = vec![0u8; 4 * rb];
            let err = read_rows_on_ring(&mut ring, slots.ptr, slot_bytes, depth, &mut inflight, &mut poisoned, -1, data_offset, rb, n_rows, &[5, 6, 7, 8], &mut out);
            assert!(err.is_err(), "short read must fail");
            assert_eq!(inflight, 0);
            assert_eq!(ring.in_kernel.len(), 0);
            assert_eq!(ring.cq.len(), 0);

            ring.max_complete_per_submit = usize::MAX;
            let b8_rows: Vec<u32> = (0..128).collect();
            let mut out_b8 = vec![0u8; b8_rows.len() * rb];
            read_rows_on_ring(&mut ring, slots.ptr, slot_bytes, depth, &mut inflight, &mut poisoned, -1, data_offset, rb, n_rows, &b8_rows, &mut out_b8).unwrap();
            assert_eq!(inflight, 0);
            for (i, &r) in b8_rows.iter().enumerate() {
                let off = data_offset as usize + r as usize * rb;
                assert_eq!(&out_b8[i * rb..(i + 1) * rb], &backing[off..off + rb]);
            }
        }

        // 3. Submit-Fehler beim 2. Submit während noch Aufträge im Kernel sind -> withdraw SQ + drain Kernel
        {
            let mut ring = MockRing::new(depth, backing.clone());
            ring.max_complete_per_submit = 1;
            ring.submit_fail_at = Some(2);
            let (mut inflight, mut poisoned) = (0usize, false);
            let rows: Vec<u32> = (0..12).collect();
            let mut out = vec![0u8; rows.len() * rb];
            let err = read_rows_on_ring(&mut ring, slots.ptr, slot_bytes, depth, &mut inflight, &mut poisoned, -1, data_offset, rb, n_rows, &rows, &mut out);
            assert!(err.is_err(), "submit error must fail");
            assert_eq!(inflight, 0);
            assert_eq!(ring.sq.len(), 0, "unsubmitted SQEs must be withdrawn");
            assert_eq!(ring.in_kernel.len(), 0, "already-submitted reads must be drained");
            assert_eq!(ring.cq.len(), 0);
            assert_eq!(ring.total_submitted_to_kernel, ring.total_popped);
        }

        // 4. Fehlgeschlagener Drain sperrt den Ring dauerhaft (`poisoned = true`, keine Wiederverwendung!)
        {
            let mut ring = MockRing::new(depth, backing.clone());
            ring.max_complete_per_submit = 1;
            ring.faults = VecDeque::from([Fault::Eio, Fault::Ok, Fault::Ok, Fault::Ok]);
            ring.wait_fail = true;
            let (mut inflight, mut poisoned) = (0usize, false);
            let mut out = vec![0u8; 4 * rb];
            let err = read_rows_on_ring(&mut ring, slots.ptr, slot_bytes, depth, &mut inflight, &mut poisoned, -1, data_offset, rb, n_rows, &[1, 2, 3, 4], &mut out);
            assert!(err.is_err());
            assert!(poisoned, "ring must be locked when drain fails");
            let calls_before = ring.submit_calls;
            let err2 = read_rows_on_ring(&mut ring, slots.ptr, slot_bytes, depth, &mut inflight, &mut poisoned, -1, data_offset, rb, n_rows, &[1], &mut out[..rb]);
            assert!(err2.is_err(), "poisoned ring must reject subsequent reads");
            assert_eq!(ring.submit_calls, calls_before, "poisoned ring must not submit new I/O");
        }
    }

    #[test]
    fn transient_read_errors_are_retried() {
        let (rb, off, n) = (256usize, 192u64, 64usize);
        let backing = make_backing(off, rb, n);
        let slot = 2 * DIRECT_ALIGN as usize + rb.next_multiple_of(DIRECT_ALIGN as usize);
        let slots = Aligned::new(slot * 8);
        let rows = [1u32, 2, 3, 4];
        for fault in [Fault::Eio, Fault::ShortRead(100)] {
            let mut ring = MockRing::new(8, backing.clone());
            ring.faults = VecDeque::from([Fault::Ok, fault]);
            let (mut inflight, mut poisoned) = (0, false);
            let mut out = vec![0; 4 * rb];
            read_rows_retry(&mut ring, slots.ptr, slot, 8, &mut inflight, &mut poisoned, -1, off, rb, n as u64, &rows, &mut out).unwrap();
            for (i, &r) in rows.iter().enumerate() {
                let o = off as usize + r as usize * rb;
                assert_eq!(&out[i * rb..(i + 1) * rb], &backing[o..o + rb]);
            }
        }
        // Dauerfehler: begrenzt viele Versuche, dann ein Fehler.
        let mut ring = MockRing::new(8, backing);
        ring.faults = VecDeque::from([Fault::Eio; 64]);
        let (mut inflight, mut poisoned) = (0, false);
        let mut out = vec![0; rb];
        assert!(read_rows_retry(&mut ring, slots.ptr, slot, 8, &mut inflight, &mut poisoned, -1, off, rb, n as u64, &[1], &mut out).is_err());
        assert_eq!(ring.submit_calls, READ_TRIES);
    }

    #[test]
    fn last_row_of_an_unaligned_file_is_readable() {
        let (rb, off, n) = (256usize, 192u64, 40usize);
        let bytes = make_backing(off, rb, n)[..off as usize + n * rb].to_vec();
        let path = std::env::current_exe().unwrap().with_file_name(format!("ple-tail-{}", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let file = OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(&path);
        std::fs::remove_file(&path).unwrap();
        let t = PleTable { file: file.unwrap(), direct: true, data_offset: off, row_bytes: rb, n_rows: n as u64, count: Default::default() };
        let mut out = vec![0; rb];
        t.read_rows(&[n as u32 - 1], &mut out, 1).unwrap();
        assert_eq!(out, bytes[bytes.len() - rb..]);
        // Der Zähler: Zeile 14 liegt in einem Block, Zeile 15 (Byte 4032 bis 4288) auf zweien.
        let mut u = PleUring::new(&t, 8).unwrap();
        u.read_rows(&[14, 15], &mut vec![0; 2 * rb]).unwrap();
        u.read_rows(&[14], &mut out).unwrap();
        let r = t.reads();
        assert_eq!((r.calls, r.rows, r.bytes), (2, 3, 4 * 4096));
        assert!(r.ns > 0 && u.read_rows(&[n as u32], &mut out).is_err() && t.reads() == r);
    }
}
