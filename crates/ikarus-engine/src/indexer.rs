//! Asynchrone Anbindung der Indexer-Kernels aus ikarus-prefill an die In-Order-Liste.
//! Engine-Schlüssel sind FP16-Tiles [Gruppe/16][128][16], Queries und Scores bleiben FP32.
//! Top-k über Neons exakte parallele Kernel (5e76a38, Board #418), bitgleich zu `index_topk`:
//! A `index_topk_wg256` (eine Workgroup je Zeile) für `stride <= 8192` oder `rows >= 32`, sonst B (mehrere
//! Workgroups je Zeile, `index_topk_mw_*`, 2 KB Zwischenspeicher je Zeile). `IKARUS_INDEX_TOPK=alt`: alter Kernel.
use ikarus_l0::{CmdList, Device, Kernel, Module};
use std::ffi::c_void;

type P = *const c_void;
type E = Box<dyn std::error::Error>;

pub const ZEBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/index.bin"));

/// Zeilen, bis zu denen Pfad B (mehrere Workgroups) gilt; Zwischenspeicher je Zeile in Bytes.
pub const TOPK_MW_ROWS: u32 = 32;
pub const TOPK_MW_SCRATCH: usize = 512 * 4;
const TOPK_MW_PARTS: u32 = 32;

pub struct Indexer {
    scores: Kernel,
    // Neon-2: Multi-SG SLM-Tiled Index-Scores fuer Prefill (IKARUS_INDEX_TILED=0 schaltet ab).
    scores_tiled: Kernel,
    // Kacheln zu 32 Zeilen und 64 Gruppen, ab 32 Zeilen, bitgleich. IKARUS_INDEX_TILED64=0 schaltet ab.
    scores_tiled_64: Kernel,
    scores_batch: Kernel,
    // Neon-3 (Wave 5, #1222): Bitgleiche Index-Scores (512-B Block-Reads, 8 DPAS B1, IKARUS_W5_INDEX=0 schaltet ab).
    scores_b1_fast: Kernel,
    scores_batch_fast: Kernel,
    topk: Kernel,
    wg256: Kernel,
    wg256_fast: Kernel,
    mw: [Kernel; 5],
    /// Top-k mit `first` je Zeile (Neon 4923ab3): wg256, mw pass/count/emit.
    batch: [Kernel; 4],
    alt: bool,
    tiled: bool,
    tiled64: bool,
    topk_fast: bool,
    w5_index: bool,
    /// `IKARUS_INDEX_FUSED=1`: `esimd_index.cpp`, in der Folge sample, bound, filter, select, redo.
    fused: Option<([Kernel; 5], Module)>,
    /// Zuletzt freigeben: Kernel gehören zum Modul.
    _m: Module,
}

impl Indexer {
    pub fn load(d: &Device) -> Result<Self, E> {
        let m = d.module_native(ZEBIN)?;
        let scores = m.kernel("index_scores")?;
        scores.group_size(16, 1, 1)?;
        let scores_tiled = m.kernel("index_scores_tiled")?;
        scores_tiled.group_size(128, 1, 1)?;
        let scores_tiled_64 = m.kernel("index_scores_tiled_32x64")?;
        scores_tiled_64.group_size(256, 1, 1)?;
        let scores_batch = m.kernel("index_scores_batch")?;
        scores_batch.group_size(16, 1, 1)?;
        // Neon-3 (Wave 5, #1222): bitgleiche Index-Scores-Kernel laden.
        let scores_b1_fast = m.kernel("index_scores_b1_fast")?;
        scores_b1_fast.group_size(16, 1, 1)?;
        let scores_batch_fast = m.kernel("index_scores_batch_fast")?;
        scores_batch_fast.group_size(16, 1, 1)?;
        let topk = m.kernel("index_topk")?;
        topk.group_size(16, 1, 1)?;
        let k256 = |n: &str| -> Result<Kernel, E> { let k = m.kernel(n)?; k.group_size(256, 1, 1)?; Ok(k) };
        let wg256 = k256("index_topk_wg256")?;
        let wg256_fast = k256("index_topk_wg256_fast")?;
        let mw = [k256("index_topk_mw_init")?, k256("index_topk_mw_pass")?, k256("index_topk_mw_reduce")?,
            k256("index_topk_mw_count")?, k256("index_topk_mw_emit")?];
        let batch = [k256("index_topk_wg256_batch")?, k256("index_topk_mw_pass_batch")?,
            k256("index_topk_mw_count_batch")?, k256("index_topk_mw_emit_batch")?];
        let alt = std::env::var("IKARUS_INDEX_TOPK").is_ok_and(|v| v == "alt");
        let tiled = !std::env::var("IKARUS_INDEX_TILED").is_ok_and(|v| v == "0");
        let tiled64 = std::env::var("IKARUS_INDEX_TILED64").map_or(true, |v| v == "1");
        let topk_fast = std::env::var("IKARUS_INDEX_TOPK_FAST").is_ok_and(|v| v == "1");
        let w5_index = !std::env::var("IKARUS_W5_INDEX").is_ok_and(|v| v == "0");
        let fused = if fused_on() {
            let e = d.module_native(ikarus_prefill::xmx::ESIMD_INDEX_ZEBIN)?;
            let k = |n: &str| -> Result<Kernel, E> { let k = e.kernel(n)?; k.group_size(1, 1, 1)?; Ok(k) };
            Some(([k("_ZTS15ik_index_sample")?, k("_ZTS14ik_index_bound")?, k("_ZTS15ik_index_filter")?, k("_ZTS15ik_index_select")?, k("_ZTS13ik_index_redo")?], e))
        } else { None };
        Ok(Self { fused, _m: m, scores, scores_tiled, scores_tiled_64, scores_batch, scores_b1_fast, scores_batch_fast, topk, wg256, wg256_fast, mw, batch, alt, tiled, tiled64, topk_fast, w5_index })
    }

    /// Scores für `rows` Zeilen ab absoluter Position `first`; `stride` ist die
    /// auf 16 aufgerundete Gruppenzahl des Abschnittsendes (> 512).
    #[allow(clippy::too_many_arguments)]
    pub fn scores(&self, l: &CmdList, keys: P, q: P, out: P, first: u32, rows: u32, stride: u32) -> Result<(), E> {
        if rows == 0 || stride <= 512 || !stride.is_multiple_of(16) {
            return Err("index scores Größe".into());
        }
        if self.tiled64 && rows >= 32 {
            let k = &self.scores_tiled_64;
            k.ptr(0, keys)?;
            k.ptr(1, q)?;
            k.ptr(2, out)?;
            k.arg(3, first)?;
            k.arg(4, rows)?;
            k.arg(5, stride)?;
            l.launch(k, [stride.div_ceil(64), rows.div_ceil(32), 1])?;
            return Ok(());
        }
        if self.tiled && rows >= 16 {
            let k = &self.scores_tiled;
            k.ptr(0, keys)?;
            k.ptr(1, q)?;
            k.ptr(2, out)?;
            k.arg(3, first)?;
            k.arg(4, rows)?;
            k.arg(5, stride)?;
            l.launch(k, [stride.div_ceil(32), rows.div_ceil(16), 1])?;
            return Ok(());
        }
        if self.w5_index && rows == 1 {
            // Neon-3 (Wave 5): bitgleiche B1 Index-Scores (8 DPAS + 512-B LSC-Block-Reads).
            let k = &self.scores_b1_fast;
            k.ptr(0, keys)?;
            k.ptr(1, q)?;
            k.ptr(2, out)?;
            k.arg(3, first)?;
            l.launch(k, [stride / 16, 1, 1])?;
            return Ok(());
        }
        let k = &self.scores;
        k.ptr(0, keys)?;
        k.ptr(1, q)?;
        k.ptr(2, out)?;
        k.arg(3, first)?;
        k.arg(4, rows)?;
        l.launch(k, [stride / 16, rows.div_ceil(4).max(1), 1])?;
        Ok(())
    }

    /// Scores für `rows` unabhängige Slots mit je einem Token (Neon c307a6f, #517): Schlüsselzeiger `keys_ptrs[r]`
    /// (0 = Slot ohne Indexer, Zeile wird -inf), Position `firsts[r]`, Ausgabe `[rows][out_stride]`. Je Zeile bitgleich
    /// zu `scores(…, rows = 1)`.
    #[allow(clippy::too_many_arguments)]
    pub fn scores_batch(&self, l: &CmdList, keys_ptrs: P, q: P, out: P, firsts: P, rows: u32, out_stride: u32) -> Result<(), E> {
        if rows == 0 || out_stride <= 512 || !out_stride.is_multiple_of(16) {
            return Err("index scores_batch Größe".into());
        }
        // Neon-3 (Wave 5): bitgleiche Batched Index-Scores (512-B LSC-Block-Reads).
        let k = if self.w5_index { &self.scores_batch_fast } else { &self.scores_batch };
        k.ptr(0, keys_ptrs)?;
        k.ptr(1, q)?;
        k.ptr(2, out)?;
        k.ptr(3, firsts)?;
        k.arg(4, rows)?;
        k.arg(5, out_stride)?;
        l.launch(k, [out_stride / 16, rows, 1])?;
        Ok(())
    }

    /// Ist der gemeinsame Top-k verfügbar (nicht mit `IKARUS_INDEX_TOPK=alt`)?
    pub fn topk_batch_ok(&self) -> bool { !self.alt }

    /// Top-k für `rows` Slots mit je einem Token in einem Start (Neon 4923ab3): `n = (firsts[r] + 1) / 4` je Zeile,
    /// Zeilen mit n ≤ 512 erhalten `0..n` und Nullen wie `ik_groups_all`. Je Zeile bitgleich zu `topk(…, rows = 1)`.
    #[allow(clippy::too_many_arguments)]
    pub fn topk_batch(&self, l: &CmdList, scores: P, ids: P, counts: P, firsts: P, stride: u32, rows: u32, scratch: P) -> Result<(), E> {
        if rows == 0 || stride <= 512 || !stride.is_multiple_of(16) || self.alt {
            return Err("index topk_batch Größe".into());
        }
        let [wg, pass, count, emit] = &self.batch;
        if stride > 8192 && rows < TOPK_MW_ROWS {
            let [init, _, reduce, _, _] = &self.mw;
            let parts = TOPK_MW_PARTS;
            init.ptr(0, scratch)?;
            init.arg(1, rows)?;
            l.launch(init, [rows, 1, 1])?;
            for p in 0u32..4 {
                pass.ptr(0, scores)?;
                pass.ptr(1, scratch)?;
                pass.ptr(2, firsts)?;
                pass.arg(3, stride)?;
                pass.arg(4, p)?;
                pass.arg(5, parts)?;
                l.launch(pass, [parts, rows, 1])?;
                reduce.ptr(0, scratch)?;
                reduce.arg(1, p)?;
                l.launch(reduce, [rows, 1, 1])?;
            }
            count.ptr(0, scores)?;
            count.ptr(1, scratch)?;
            count.ptr(2, firsts)?;
            count.arg(3, stride)?;
            count.arg(4, parts)?;
            l.launch(count, [parts, rows, 1])?;
            emit.ptr(0, scores)?;
            emit.ptr(1, scratch)?;
            emit.ptr(2, ids)?;
            emit.ptr(3, counts)?;
            emit.ptr(4, firsts)?;
            emit.arg(5, stride)?;
            emit.arg(6, parts)?;
            l.launch(emit, [parts, rows, 1])?;
            return Ok(());
        }
        wg.ptr(0, scores)?;
        wg.ptr(1, ids)?;
        wg.ptr(2, counts)?;
        wg.ptr(3, firsts)?;
        wg.arg(4, stride)?;
        l.launch(wg, [rows, 1, 1])?;
        Ok(())
    }

    /// Top-512-Gruppen je Zeile, zeitlich sortiert; `counts` meldet UINT_MAX bei Fehler.
    /// `scratch`: mindestens `TOPK_MW_ROWS * TOPK_MW_SCRATCH` Bytes (nur Pfad B).
    #[allow(clippy::too_many_arguments)]
    pub fn topk(&self, l: &CmdList, scores: P, ids: P, counts: P, first: u32, stride: u32, rows: u32, scratch: P) -> Result<(), E> {
        if rows == 0 || stride <= 512 || !stride.is_multiple_of(16) {
            return Err("index topk Größe".into());
        }
        if !self.alt && stride > 8192 && rows < TOPK_MW_ROWS {
            let [init, pass, reduce, count, emit] = &self.mw;
            let parts = TOPK_MW_PARTS;
            init.ptr(0, scratch)?;
            init.arg(1, rows)?;
            l.launch(init, [rows, 1, 1])?;
            for p in 0u32..4 {
                pass.ptr(0, scores)?;
                pass.ptr(1, scratch)?;
                pass.arg(2, first)?;
                pass.arg(3, stride)?;
                pass.arg(4, p)?;
                pass.arg(5, parts)?;
                l.launch(pass, [parts, rows, 1])?;
                reduce.ptr(0, scratch)?;
                reduce.arg(1, p)?;
                l.launch(reduce, [rows, 1, 1])?;
            }
            count.ptr(0, scores)?;
            count.ptr(1, scratch)?;
            count.arg(2, first)?;
            count.arg(3, stride)?;
            count.arg(4, parts)?;
            l.launch(count, [parts, rows, 1])?;
            emit.ptr(0, scores)?;
            emit.ptr(1, scratch)?;
            emit.ptr(2, ids)?;
            emit.ptr(3, counts)?;
            emit.arg(4, first)?;
            emit.arg(5, stride)?;
            emit.arg(6, parts)?;
            l.launch(emit, [parts, rows, 1])?;
            return Ok(());
        }
        let k = if self.alt {
            &self.topk
        } else if self.topk_fast {
            &self.wg256_fast
        } else {
            &self.wg256
        };
        k.ptr(0, scores)?;
        k.ptr(1, ids)?;
        k.ptr(2, counts)?;
        k.arg(3, first)?;
        k.arg(4, stride)?;
        if !self.alt && !self.topk_fast { k.arg(5, 0u32)?; }
        l.launch(k, [rows, 1, 1])?;
        Ok(())
    }

    /// So viele der `rows` Zeilen nimmt `fused` in einem Aufruf, 0: gar keine, dann gilt `scores` und `topk`.
    /// `bytes`: Größe des Score-Puffers.
    pub fn fused_rows(&self, first: u32, rows: u32, bytes: usize) -> u32 {
        if self.fused.is_none() { return 0; }
        fused_plan(first, rows, bytes).map_or(0, |p| p.rows)
    }

    /// Bewerten und Auswählen in einem Zug für `rows` Zeilen aus `fused_rows`. Zeilen, die das nicht entscheiden kann, tragen danach
    /// `REDO` in `counts` und brauchen `redo`. `scores`: `bytes` groß, hier Stichprobe und Kandidaten. `bound`: 4 Bytes je Zeile.
    /// `after` läuft nach jedem Start mit dessen Namen, zum Messen.
    #[allow(clippy::too_many_arguments)]
    pub fn fused(&self, l: &CmdList, keys: P, q: P, scores: P, bytes: usize, bound: P, ids: P, counts: P, first: u32, rows: u32, after: &mut dyn FnMut(&'static str) -> Result<(), E>) -> Result<(), E> {
        let ([sample, limit, filter, select, _], _) = self.fused.as_ref().ok_or("index fused aus")?;
        let p = fused_plan(first, rows, bytes).filter(|p| p.rows == rows).ok_or("index fused Größe")?;
        sample.ptr(0, keys)?; sample.ptr(1, q)?; sample.ptr(2, scores)?; sample.arg(3, first)?;
        l.launch(sample, [rows / 8, 1, 1])?;
        after("  davon Stichprobe")?;
        limit.ptr(0, scores)?; limit.ptr(1, bound)?; limit.arg(2, first)?; limit.arg(3, FUSED_WANT)?;
        l.launch(limit, [rows, 1, 1])?;
        after("  davon Schranke")?;
        filter.ptr(0, keys)?; filter.ptr(1, q)?; filter.ptr(2, bound)?; filter.ptr(3, scores)?;
        filter.arg(4, first)?; filter.arg(5, p.spans)?; filter.arg(6, p.room)?;
        l.launch(filter, [rows / 8, p.spans, 1])?;
        after("  davon Filter")?;
        select.ptr(0, scores)?; select.ptr(1, ids)?; select.ptr(2, counts)?; select.arg(3, p.spans)?; select.arg(4, p.room)?;
        l.launch(select, [rows, 1, 1])?;
        after("  davon Auswahl")
    }

    /// Rückweg nach `fused`: Zeilen mit `REDO` vollständig bewerten und mit `index_topk_wg256` auswählen. Der Host weiß nicht, ob es
    /// welche gibt, die Starts laufen darum immer und enden für die übrigen Zeilen sofort. Gibt die Zahl der Starts zurück.
    #[allow(clippy::too_many_arguments)]
    pub fn redo(&self, l: &CmdList, keys: P, q: P, scores: P, bytes: usize, ids: P, counts: P, first: u32, rows: u32) -> Result<usize, E> {
        let ([.., again], _) = self.fused.as_ref().ok_or("index fused aus")?;
        let stride = ((first + rows) / 4).next_multiple_of(16);
        let most = (bytes / (stride as usize * 4)) as u32 & !7;
        if most == 0 || !rows.is_multiple_of(8) { return Err("index redo Größe".into()); }
        let mut starts = 0;
        for b in (0..rows).step_by(most as usize) {
            let n = most.min(rows - b);
            let (qp, ip, cp) = (q.wrapping_byte_add(b as usize * 2048), ids.wrapping_byte_add(b as usize * 2048), counts.wrapping_byte_add(b as usize * 4));
            again.ptr(0, keys)?; again.ptr(1, qp)?; again.ptr(2, cp)?; again.ptr(3, scores)?; again.arg(4, first + b)?; again.arg(5, stride)?;
            l.launch(again, [n / 8, stride.div_ceil(FUSED_SPAN * 16), 1])?;
            let k = &self.wg256;
            k.ptr(0, scores)?; k.ptr(1, ip)?; k.ptr(2, cp)?; k.arg(3, first + b)?; k.arg(4, stride)?; k.arg(5, 1u32)?;
            l.launch(k, [n, 1, 1])?;
            starts += 2;
        }
        Ok(starts)
    }
}

/// Vermerk in `counts`: Diese Zeile braucht den Rückweg.
pub const REDO: u32 = 0xffff_fffe;
// Wie in esimd_index.cpp: Kacheln je Abschnitt, höchstens so viele Kandidaten je Zeile. Dazu die angestrebte Zahl.
const FUSED_SPAN: u32 = 256;
const FUSED_MOST: u32 = 1984;
const FUSED_WANT: u32 = 1100;
/// Kürzere Texte bleiben beim bisherigen Weg. Die CPU-Prüfung mit textähnlichen Werten beginnt hier.
const FUSED_FROM: u32 = 16384;

fn fused_on() -> bool { std::env::var("IKARUS_INDEX_FUSED").is_ok_and(|v| v == "1") }

/// So viele Werte zu 4 B braucht der Score-Puffer für `fused` bei `rows` Zeilen, 0: ohne eigenen Bedarf. Der bisherige Weg legt ihn nach
/// `ctx` an. Bei 32K sind das 8 MiB, und `fused` rechnet dann nur gut 256 Zeilen je Start: 64 Fäden, die Karte wird nicht voll.
/// `IKARUS_INDEX_MIB`: Obergrenze, zum Messen.
pub(crate) fn fused_values(rows: usize, ctx: usize) -> usize {
    if !fused_on() || ctx <= FUSED_FROM as usize { return 0; }
    let most = std::env::var("IKARUS_INDEX_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(64usize).min(1024) << 20;
    fused_bytes(rows, ctx).min(most) / 4
}

/// Bytes, mit denen `rows` Zeilen an jeder Stelle bis `ctx` in einen Aufruf passen.
fn fused_bytes(rows: usize, ctx: usize) -> usize { rows * 8 * if ctx.div_ceil(4 * 16 * FUSED_SPAN as usize) > 8 { 16384 } else { 8192 } }

#[derive(Debug, PartialEq)]
struct FusedPlan { rows: u32, spans: u32, room: u32 }

/// Aufteilung wie in checks/index_cpu: 8192 Paare je Zeile, über acht Abschnitten 16.384.
fn fused_plan(first: u32, rows: u32, bytes: usize) -> Option<FusedPlan> {
    let mut rows = rows & !7;
    if first < FUSED_FROM { return None; }
    // Weniger Zeilen können weniger Abschnitte brauchen und je Zeile etwas mehr Platz. Darum, bis es passt; `rows` sinkt jedes Mal.
    while rows > 0 {
        let spans = ((first + rows) / 4).div_ceil(FUSED_SPAN * 16);
        let slots = FUSED_MOST.min(if spans > 8 { 16384 } else { 8192 } / spans) & !31;
        let fit = (bytes / (spans * slots * 8) as usize) as u32 & !7;
        if rows <= fit { return Some(FusedPlan { rows, spans, room: slots - 1 }); }
        rows = fit;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_plan_stays_inside_the_buffer() {
        let full = 64 << 20;
        assert_eq!(fused_plan(65536, 4096, full), Some(FusedPlan { rows: 1024, spans: 5, room: 1631 }));
        assert_eq!(fused_plan(262144 - 512, 512, full), Some(FusedPlan { rows: 512, spans: 16, room: 1023 }));
        assert_eq!(fused_plan(8192, 4096, full), None);
        assert_eq!(fused_plan(65536, 7, full), None);
        for bytes in [full, full / 2, full / 8] {
            for first in (FUSED_FROM..262144 - 4096).step_by(1237) {
                for rows in [8, 100, 1024, 4096] {
                    let p = fused_plan(first, rows, bytes).unwrap();
                    assert!(p.rows > 0 && p.rows <= rows && p.rows.is_multiple_of(8), "{p:?}");
                    assert!(p.rows as usize * p.spans as usize * (p.room as usize + 1) * 8 <= bytes, "{p:?}");
                    assert!((p.room + 1).is_multiple_of(32) && p.room < FUSED_MOST && p.spans * FUSED_SPAN * 16 >= (first + p.rows) / 4, "{p:?}");
                    // Die Stichprobe, 4 KB je Zeile, liegt im selben Puffer.
                    assert!(p.rows as usize * 4096 <= bytes);
                    assert_eq!(fused_plan(first, p.rows, bytes), Some(p));
                }
            }
        }
    }

    #[test]
    fn fused_bytes_fit_all_rows_at_once() {
        for ctx in [32768, 131072, 262144] {
            for rows in [64, 1024, 4096] {
                for first in (FUSED_FROM..ctx - rows + 1).step_by(1237) {
                    assert_eq!(fused_plan(first, rows, fused_bytes(rows as usize, ctx as usize)).unwrap().rows, rows, "{ctx} {first}");
                }
            }
        }
    }

    // Neon-3 (Wave 5, #1222): CPU-Beleg (0 ULP), dass der 512-B Block-Read + Shuffle-Transponierer
    // in `index_scores_b1_fast`/`index_scores_batch_fast` exakt dieselben `b[p]`-Bits liefert
    // wie der skalare `d16u32`-Pfad in `index_scores` (inkl. Teil-Tile-Maskierung `g_ok`).
    #[test]
    fn index_block_read8_shuffle_matches_scalar_0ulp() {
        // Synthetisches Tile [128][16] aus u16 (FP16-Rohbits).
        let mut keys = vec![0u16; 128 * 16];
        for d in 0..128usize {
            for g in 0..16usize {
                keys[d * 16 + g] = ((d as u16) << 8) ^ ((g as u16) * 0x13) ^ 0x3C01;
            }
        }
        // Reinterpretiert als u32 (Little-Endian, wie `(const __global uint *)keys`).
        let kt: Vec<u32> = keys.chunks_exact(2).map(|c| (c[0] as u32) | ((c[1] as u32) << 16)).collect();

        for g_lim in [1usize, 7, 15, 16] {
            for d0 in (0..128usize).step_by(16) {
                // `intel_sub_group_block_read8(kt + d0 * 8)`: v[p][lane] = kt[d0*8 + p*16 + lane].
                let mut v = [[0u32; 16]; 8];
                for p in 0..8usize {
                    for lane in 0..16usize {
                        v[p][lane] = kt[d0 * 8 + p * 16 + lane];
                    }
                }
                for lane in 0..16usize {
                    let g_ok = lane < g_lim;
                    let src0 = lane >> 1;
                    let src1 = 8 + src0;
                    let odd = (lane & 1) != 0;
                    for p in 0..8usize {
                        // Referenz: index_pair(keys[(d0+2p)*16+lane], keys[(d0+2p+1)*16+lane])
                        let ref_b = if g_ok {
                            let k0 = keys[(d0 + 2 * p) * 16 + lane] as u32;
                            let k1 = keys[(d0 + 2 * p + 1) * 16 + lane] as u32;
                            k0 | (k1 << 16)
                        } else {
                            0u32
                        };
                        // Fast-Pfad: Shuffle + Bit-Pack
                        let w0 = v[p][src0];
                        let w1 = v[p][src1];
                        let pk = if odd {
                            (w0 >> 16) | (w1 & 0xFFFF_0000)
                        } else {
                            (w0 & 0xFFFF) | (w1 << 16)
                        };
                        let fast_b = if g_ok { pk } else { 0u32 };
                        assert_eq!(fast_b, ref_b, "mismatch g_lim={g_lim} d0={d0} lane={lane} p={p}");
                    }
                }
            }
        }
    }
}
