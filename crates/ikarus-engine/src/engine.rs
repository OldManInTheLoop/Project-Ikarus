//! Gerätegraph je Abschnitt (Prefill) nach ikarus-prefill/src/forward.rs `step`.
//! Alle Starts hängen an einer In-Order-Liste; eine Synchronisation je Abschnitt.
//! Projektionen: `Mode::Exact` dichte über Neons GEMV (FP32), Experten über Codex' Xmx-F32;
//! `Mode::Fast` beides über Codex' Xmx-F16. Zwischenkernel: glue.cl (Opus).
//!
//! Grenze v1: Kontext ≤ 2048 Tokens (≤ 512 KV-Gruppen, ohne Indexer). Darüber Fehler.
pub mod resident;
mod beside;
mod experts;
mod pass;
pub use pass::SHORT;
use beside::{Beside, Step};
use pass::Span;
mod grow;
mod profile;
mod workers;
pub mod nano;
pub use experts::PoolStats;
use crate::{buf::Buf, images::{BAD_IMAGE, Images, is_image}, indexer::Indexer, Glue, LangTables, Proj};
use ikarus_l0::{CmdList, Device, HostBuf, Kernel, Module};
use ikarus_loader::{
    catalog::{Hc, Mixer, Moe, Tensor},
    ple::PleUring,
    model::Model, GgmlType as Ty,
};
use ikarus_prefill::{row_dense::RowDense, row_q8::{self, RowQ8}, vit::Vit};
use ikarus_prefill::{
    xmx::{Input, w4_expert_is_odd4, w4_expert_sizes, w8_dense_sc32_sizes, w8_dense_sizes, Path, Pool, Product, Routes, W4ExpertWeight, W8DenseWeight, Xmx},
    MAX_TOKENS,
};
use std::{ffi::c_void, sync::Arc};

type P = *const c_void;
type E = Box<dyn std::error::Error>;
const H: u32 = 2048;
const S: u32 = 8192; // 4 HC-Ströme
/// Maße des geladenen Modells. `H` und `S` gelten nur noch für die Wege, die es allein für Qwen4 gibt (MTP, schnelle Kernel).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
    pub h: u32, pub layers: usize, pub rank: u32, pub experts: u32, pub top: u32, pub ff: u32,
    /// GDN-Wertköpfe, Query-Köpfe.
    pub v: u32, pub q: u32,
    pub flash: bool,
}
impl Shape {
    fn new(flash: bool) -> Self {
        let d = if flash { ikarus_prefill::forward::Dims::FLASH_NEXT } else { ikarus_prefill::forward::Dims::QWEN4 };
        Shape { h: d.h as u32, layers: d.layers, rank: d.hc_rank as u32, experts: d.experts as u32, top: d.top as u32, ff: d.ff as u32, v: d.gdn_heads as u32, q: d.q_heads as u32, flash }
    }
    pub fn s(&self) -> u32 { 4 * self.h }
    pub fn qsa(&self) -> usize { self.layers / 4 }
    pub fn gdn(&self) -> usize { self.layers - self.qsa() }
    /// Gefaltete Kanäle: q und k je 2048, dann v.
    pub fn conv(&self) -> u32 { 4096 + 128 * self.v }
    pub fn packed(&self) -> u32 { self.conv() + 2 * self.v }
    pub fn inner(&self) -> u32 { 128 * self.v }
    /// Zeilenabstand von qkvz: Bei Flash-Next liegt das Gate in einem eigenen Bereich dahinter.
    pub fn qkvz(&self) -> u32 { if self.flash { self.conv() } else { self.conv() + self.inner() } }
    fn small_ple(&self) -> usize { self.gdn() * 3 * self.conv() as usize }
    fn small_tail(&self) -> usize { self.small_ple() + 9 * self.s() as usize }
    /// Teile des kleinen Zustands `p` (`State::small`).
    fn gdn_conv(&self, p: P, i: usize) -> P { p.wrapping_byte_add(i * 3 * self.conv() as usize * 4) }
    fn ple_conv(&self, p: P) -> P { p.wrapping_byte_add(self.small_ple() * 4) }
    fn index_tail(&self, p: P, i: usize) -> P { p.wrapping_byte_add((self.small_tail() + i * 3 * 128) * 4) }
    fn small(&self) -> usize { self.small_tail() + self.qsa() * 3 * 128 }
}
const VOCAB: u32 = 248_320;
const KV_TOKEN: usize = 528;
const INDEX_KEY_BYTES: usize = std::mem::size_of::<[u16; 128]>();
/// Bis zu dieser Zeilenzahl teilen schmale GEMVs K auf (Decode).
const SPLIT_ROWS: usize = 16;

/// Bleiben `OVERREAD` Bytes ab `end` auf der Seite des letzten Bytes? 64 KiB teilt jede Seitengröße des Treibers.
fn tail_in_page(end: usize) -> bool {
    const PAGE: usize = 64 << 10;
    (end - 1) / PAGE == (end - 1 + ikarus_prefill::row_dense::OVERREAD) / PAGE
}
#[test]
fn tail_never_leaves_the_page() {
    assert!(tail_in_page(65_536 - 128) && !tail_in_page(65_536 - 127) && !tail_in_page(65_536) && tail_in_page(65_537));
}
/// Ab dieser Zeilenzahl ein gemeinsamer HC-Schritt je Zeile (ik_hc_update), darunter getrennte Kernel.
const FUSE_ROWS: u32 = 64;
/// So viele Zeilen rechnen die XMX-Kernel höchstens in einem Start (Größe ihrer Zwischenspeicher). Längere Abschnitte laufen in Teilen.
const PART_ROWS: u32 = 4096;
/// Längster Abschnitt bei Flash-Next.
pub const FLASH_ROWS: usize = 16384;
const SCORE_ROWS: usize = 256;
/// Zellen je Start beim Nachtragen für den Entwurfskopf.
const MTP_CHUNK: usize = 256;
/// So weit zurück liest der Entwurfskopf höchstens: 512 volle Gruppen und der Rest der laufenden (ik_groups_recent), aufgerundet.
const MTP_REACH: usize = 2056;
/// So viel VRAM nimmt sich der Treiber beim ersten Prompt selbst (gemessen 355 MB). Ohne den Abzug fehlte es wachsendem KV.
const DRIVER_LATER: usize = 384 << 20;
/// Flash-Next: So viele Experten je Schicht behält der Pool mindestens. Braucht der KV mehr, lagert der Server Folgen ins RAM aus.
const POOL_MIN: usize = 200;
/// Zeigertabellen je QSA-Schicht für B-Decode mit höchstens 64 Slots: history, status, keys (je 64 × u64), firsts und
/// Positionen (je 64 × u32), ab 2048 Indexschlüssel und Rest (je 64 × u64), ab 3072 Positionen der Gruppenanfänge (64 × 3 × u32).
const QTAB: usize = 4096;
/// Zeigertabellen der höchstens 36 GDN-Schichten (Faltung, Zustand) für höchstens 64 Slots.
pub(crate) const GDN_MAX: usize = 36;
pub(crate) const GTAB: usize = 2 * GDN_MAX * 64 * 8;

/// Zeiger eines Slots für die gemeinsamen QSA-Starts (`qsa_slot_prep` → `qsa_slots_finish`).
/// Eine Zeile eines gemeinsamen Entwurfs: MTP-KV des Slots, Position der Zelle, RoPE wie `rope_at`.
#[derive(Clone, Copy)]
pub(crate) struct MtpCell { tok: P, stat: P, first: u32, rope: (u32, P) }

pub(crate) struct QsaSlot { tok: P, stat: P, keys: Option<P>, first: u32 }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// FP32-genau: dicht Neon-GEMV, Experten Xmx-F32 (gruppiert).
    Exact,
    /// Prefill-Tempo: Xmx-F16 dicht und Experten, GDN-Scan.
    Fast,
    /// Decode (wenige Zeilen): dicht Neon-GEMV, Experten Neon-IQ-GEMV je Slot, FP32-genau.
    Decode,
}

/// Opt-in only: INT8 activations may change token selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeM8 { Off, Qkv, HcDown, Large, All }

/// Ergebnis eines Abschnitts.
pub struct Output { pub logits: Vec<f32>, pub hidden: Vec<f32> }

struct Scratch<'d> {
    /// Zeilen, für die die Gerätepuffer reichen.
    rows: usize,
    ids: HostBuf,
    /// Rückgabe in einem Zug, Aufteilung siehe `pass::back_bytes`.
    back: HostBuf,
    /// Zwei PLE-Puffer: einer geht zum Gerät, in den anderen liest ein Thread schon für den nächsten Durchgang.
    ple_host: [HostBuf; 2],
    hc: Buf<'d>, xn: Buf<'d>, xn16: Buf<'d>, xn8: Buf<'d>, xsc: Buf<'d>, x8: Buf<'d>, x16: Buf<'d>, x8sc: Buf<'d>, inv: Buf<'d>, p: Buf<'d>, lo: Buf<'d>, inj: Buf<'d>, inj0: Buf<'d>, rope_tab: Buf<'d>, g: Buf<'d>, x: Buf<'d>, y: Buf<'d>,
    qkvz: Buf<'d>, ab: Buf<'d>, packed: Buf<'d>, o: Buf<'d>, o2: Buf<'d>,
    q: Buf<'d>, k: Buf<'d>, v: Buf<'d>, groups: Buf<'d>, counts: Buf<'d>,
    part: Buf<'d>,
    logits: Buf<'d>, top_ids: Buf<'d>, top_w: Buf<'d>, shared_w: Buf<'d>, perm: Buf<'d>, offset: Buf<'d>,
    mid: Buf<'d>, eo: Buf<'d>, sg: Buf<'d>, su: Buf<'d>, so: Buf<'d>,
    pe: Buf<'d>, pk: Buf<'d>, pv: Buf<'d>, pq: Buf<'d>, gated: Buf<'d>, pn: Buf<'d>,
    iraw: Buf<'d>, iq: Buf<'d>, iscores: Buf<'d>,
    /// Zwischenspeicher des Top-k mit mehreren Workgroups (Neon, Indexer Pfad B).
    itopk: Buf<'d>,
    /// Zeigertabellen der QSA-Schichten für mehrere Slots in einem Start (`QTAB` Bytes je Schicht): Host, Gerät.
    qtab_h: HostBuf, qtab: Buf<'d>,
    /// Positionen (t, h, w) der Zeilen eines Schritts mit Bild und der drei Zellen davor.
    rope_h: HostBuf, rope: Buf<'d>,
    /// Zeigertabellen der GDN-Schichten im B-Decode (#553-3): [30][64] Faltungszustand, dann [30][64] GDN-Zustand (u64).
    pub(crate) gtab_h: HostBuf, pub(crate) gtab: Buf<'d>,
    /// Zeilen, deren Logits gesucht sind, vor den Experten der letzten Schicht.
    out_logits: Buf<'d>, hidden: Buf<'d>, head: Buf<'d>,
    /// `rope_tab` gilt für alle Zeilen des laufenden Durchgangs.
    rope_shared: bool,
    ple: Option<pass::Ple<'d>>,
    /// Gemeinsamer Bereich von GDN, QSA, Experten und PLE bei Flash-Next; die Felder oben sind dann Ausschnitte.
    _common: Buf<'d>,
}

impl<'d> Scratch<'d> {
    /// Puffer für `r` Zeilen aus `dev` (Bytes). Host-Puffer und Positionen reichen für `most` Zeilen; 0: Platzhalter für eine Leihe.
    fn new(d: &'d Device, z: Shape, r: usize, most: usize, ctx_max: usize, dev: &dyn Fn(usize) -> Buf<'d>) -> Self {
        let f = |n: usize| dev(n * 4);
        let key_stride = ((ctx_max / 4).max(1)).next_multiple_of(16);
        let score_rows = r.min(SCORE_ROWS);
        let (h, sw, rank, nq, top, ff, inner) = (z.h as usize, z.s() as usize, z.rank as usize, z.qsa(), z.top as usize, z.ff as usize, z.inner() as usize);
        // Flash-Next: GDN, QSA, Experten und PLE rechnen nacheinander auf derselben Liste und lesen nichts voneinander aus diesen
        // Puffern (Ergebnisse stehen in y, so, x). Sie teilen sich darum einen Bereich; der gewonnene Platz geht an den Expertenpool.
        let share = z.flash;
        let (n_o, n_o2, n_qkvz, n_ab, n_packed) = (r * inner.max(256 * z.q as usize), r * inner, r * (z.conv() + z.inner()) as usize, r * 2 * z.v as usize, r * z.packed() as usize);
        let (n_q, n_scores) = (r * 512 * z.q as usize, (score_rows * key_stride).max(if share { 0 } else { crate::indexer::fused_values(r, ctx_max) }));
        // Je Phase die Puffer in Werten zu 4 B. o2 entsteht erst, wenn packed gelesen ist. eo lebt bis zum HC-Schritt nach den Experten.
        let phases: [&[usize]; 4] = [&[n_o, n_packed.max(n_o2), n_qkvz, n_ab], &[n_o, n_q, r * 512, r * 512, r * 128, r * 512, n_scores],
            &[r * top * h, r * top * ff], &[r * h, r * sw, r * sw]];
        let place = |phase: usize, i: usize| phases[phase][..i].iter().map(|n| (n * 4).next_multiple_of(4096)).sum::<usize>();
        let common = dev(if share { (0..phases.len()).map(|p| place(p, phases[p].len())).max().unwrap() } else { 0 });
        let part_of = |phase: usize, i: usize, n: usize| if share { common.view(place(phase, i), n * 4) } else { f(n) };
        let int8 = |n: usize| dev(if share { 0 } else { n }); // nur im Schnellprofil von Qwen4
        let (xn, g) = (f(r * sw), f(r * sw));
        // Vor der PLE ist xn verbraucht, und der nächste Mix rechnet xn und g neu.
        let (pk, pq) = if share { (g.view(0, g.p.size), xn.view(0, xn.p.size)) } else { (f(r * sw), f(r * sw)) };
        Scratch {
            rows: r, ids: host(d, most * 4), back: host(d, if most == 0 { 0 } else { pass::back_bytes(z, most) }), ple_host: [host(d, most * h * 4), host(d, most * h * 4)],
            hc: f(r * sw), xn, xn16: dev(r.next_multiple_of(8) * sw * 2), xn8: int8(r.next_multiple_of(32) * sw), xsc: int8(r.next_multiple_of(32) * 1024), x8: int8(r.next_multiple_of(32) * h), x16: int8(r.next_multiple_of(8) * h * 2), x8sc: int8(r.next_multiple_of(32) * 64), inv: f(r * 4), p: f(r * (rank + 4)), lo: f(r * rank), inj: f(r * 4), inj0: f(r * 4), rope_tab: dev(r * 32 * 16),
            g, x: f(r * h), y: f(r * h),
            qkvz: part_of(0, 2, n_qkvz), ab: part_of(0, 3, n_ab), packed: part_of(0, 1, n_packed), o: part_of(0, 0, n_o), o2: part_of(0, 1, n_o2),
            q: part_of(1, 1, n_q), k: part_of(1, 2, r * 512), v: part_of(1, 3, r * 512), groups: f(r * 512), counts: f(r), part: f(SPLIT_ROWS * 16 * 2048),
            logits: f(r * z.experts as usize), top_ids: f(r * top), top_w: f(r * top), shared_w: f(r), perm: f(r * top), offset: f(257),
            mid: part_of(2, 1, r * top * ff), eo: part_of(2, 0, r * top * h), sg: f(r * ff), su: f(r * ff), so: f(r * h),
            pe: f(r * h), pk, pv: part_of(3, 0, r * h), pq, gated: part_of(3, 1, r * sw),
            pn: part_of(3, 2, r * sw), iraw: part_of(1, 4, r * 128), iq: part_of(1, 5, r * 512), iscores: part_of(1, 6, n_scores),
            itopk: dev(crate::indexer::TOPK_MW_ROWS as usize * crate::indexer::TOPK_MW_SCRATCH),
            qtab_h: host(d, nq * QTAB), qtab: dev(nq * QTAB),
            rope_h: host(d, (most + 3 * VERIFY_MAX) * 12), rope: dev((most + 3 * VERIFY_MAX) * 12),
            gtab_h: host(d, GTAB), gtab: dev(GTAB),
            out_logits: f(VOCAB as usize * VERIFY_MAX), hidden: f(h * VERIFY_MAX), head: f(sw * VERIFY_MAX), rope_shared: false, ple: None, _common: common,
        }
    }

    /// Tauscht mit `o` alles, was nicht nach Zeilen eines Schritts bemessen ist oder länger lebt als er.
    fn swap_lasting(&mut self, o: &mut Self) {
        macro_rules! swap { ($($f:ident)*) => { $(std::mem::swap(&mut self.$f, &mut o.$f);)* } }
        swap!(ids back ple_host qtab_h qtab rope_h rope gtab_h gtab out_logits hidden head ple);
    }
}

/// Höchstzahl Zeilen eines MTP-Prüfschritts.
pub const VERIFY_MAX: usize = 8;

/// Puffer des Prüfschritts. `on`: der laufende Schritt schreibt qkvz/packed/iraw/pn je Schicht hierher.
struct Verify<'d> {
    on: bool,
    first: usize,
    rows: usize,
    previous: Vec<u32>,
    ids: Vec<u32>,
    /// Neuer GDN-Zustand des Prüfschritts (gdn_io: alt bleibt in st.gdn); bei voller Annahme getauscht.
    alt_gdn: Vec<Buf<'d>>, snap: Buf<'d>,
    qkvz: Vec<Buf<'d>>, packed: Vec<Buf<'d>>, iraw: Vec<Buf<'d>>, pn: Buf<'d>,
    out: Buf<'d>,
    top: Vec<(u32, f32)>,
    logits: Vec<f32>,
    vlog: Option<HostBuf>,
}

/// MTP-Draft (M3): Block 40 mit eigener KV, dichte Attention. Zelle i = (R_i nach Schicht 39, Token i+1), Position i.
struct Mtp<'d> {
    kv_tokens: Buf<'d>, kv_status: Buf<'d>,
    /// Eingang eh_proj [Zeilen][4][4096], MTP-HC [Zeilen][S], Eingangs-R [Zeilen][S], HC-Zeilen des letzten verify.
    x: Buf<'d>, rm: Buf<'d>, rin: Buf<'d>, vr: Buf<'d>,
    /// R der letzten Hauptmodell-Zeile, deren Zelle noch fehlt (Position, schon vom Draft gerechnet).
    pend_r: Buf<'d>, pend: Option<(usize, bool)>,
    /// Draft-Ergebnisse auf dem Gerät: IDs [0..8), Logits [8..16), Kopf-Index [16..24), Wahrscheinlichkeit [24..32),
    /// Softmax-Zwischensummen [32..96).
    drafts: Buf<'d>,
    /// Token-IDs (Host) im Wechsel: accept wartet nicht auf das Gerät, die nächste Schreibung trifft den anderen Puffer.
    ids: [HostBuf; 2], ids_slot: usize, back: HostBuf,
    /// Wahrscheinlichkeiten der Entwürfe des letzten `draft`.
    probs: Vec<f32>,
    /// Draft-Kopf über eine Token-Teilmenge (XeStrata draft_vocab): Zeilen von output (ggf. Row-Planar), ID-Tabelle, Anzahl, is_planar.
    dhead: Option<(Buf<'d>, Buf<'d>, u32, bool)>,
}

/// Folgeneigener Teil des MTP-Zustands (Resident: je Slot). Alles andere in `Mtp` ist Arbeitsfläche, die zwischen
/// zwei abgeschlossenen Aufrufen (Schritt, draft, verify+accept/abort) keinen Folgenzustand trägt.
pub(crate) struct MtpSeq<'d> {
    kv_tokens: Buf<'d>, kv_status: Buf<'d>, pend_r: Buf<'d>, pend: Option<(usize, bool)>,
}

impl<'d> Mtp<'d> {
    /// Leeren Folgenzustand gleicher Geometrie anlegen (Inhalt undefiniert, `pend = None`).
    pub(crate) fn seq_like(&self) -> Result<MtpSeq<'d>, E> {
        Ok(MtpSeq { kv_tokens: self.kv_tokens.try_like()?, kv_status: self.kv_status.try_like()?, pend_r: self.pend_r.try_like()?, pend: None })
    }
    /// Folgenzustand mit `o` tauschen (nur Zeiger, kein Gerätezugriff).
    pub(crate) fn swap_seq(&mut self, o: &mut MtpSeq<'d>) {
        std::mem::swap(&mut self.kv_tokens, &mut o.kv_tokens);
        std::mem::swap(&mut self.kv_status, &mut o.kv_status);
        std::mem::swap(&mut self.pend_r, &mut o.pend_r);
        std::mem::swap(&mut self.pend, &mut o.pend);
    }
}

struct State<'d> {
    z: Shape,
    gdn: Vec<Buf<'d>>,      // 30 × [32][128][128]
    /// Kleine Zustände in einem Puffer (eine Kopie für Sicherung/Rücknahme im Prüfschritt):
    /// GDN-Faltung 30 × [3][8192], PLE-Faltung [9][8192], Indexer-Rest 10 × [3][128] (f32).
    small: Buf<'d>,
    kv_tokens: Vec<Buf<'d>>, // 10 × [ctx][528]
    kv_status: Vec<Buf<'d>>, // 10 × [ctx][4]
    index_keys: Vec<Buf<'d>>, // 10 × [Gruppe/16][128][16] f16
}

impl State<'_> {
    fn gdn_conv(&self, i: usize) -> P { self.z.gdn_conv(self.small.ptr(), i) }
    fn ple_conv(&self) -> P { self.z.ple_conv(self.small.ptr()) }
    fn index_tail(&self, i: usize) -> P { self.z.index_tail(self.small.ptr(), i) }
}

/// Bildkodierer mit dem Verzeichnis der Bilder.
struct Vision<'d> { vit: Vit<'d>, images: Arc<Images>, pad: u32, rows: Option<HostBuf> }

/// Teilt `out` in Stücke zu ganzen Vielfachen von `unit` und ruft `f(Nummer des ersten Vielfachen, Stück)`,
/// ab `least` Vielfachen auf acht Fäden.
fn on_threads<T: Send>(out: &mut [T], unit: usize, least: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let n = out.len() / unit;
    if n < least { return f(0, out); }
    let part = n.div_ceil(8);
    std::thread::scope(|s| for (i, c) in out.chunks_mut(part * unit).enumerate() { let f = &f; s.spawn(move || f(i * part, c)); });
}

/// Token samt den zwei davor, und die Zahl der letzteren.
type PlePart = (Vec<Option<u32>>, usize);
/// Liest die PLE-Zeilen aller `parts` hintereinander von der SSD und entpackt sie als FP32 nach `dst`.
fn ple_fill(m: &Model, ring: &mut PleUring, parts: &[PlePart], dst: &mut [u8]) -> Result<(), E> {
    let (hash, n_heads) = (&m.ple_hash, m.ple_hash.n_heads());
    let mut rows = Vec::new();
    for (all, before) in parts {
        let from = rows.len();
        rows.resize(from + (all.len() - before) * n_heads, 0u32);
        on_threads(&mut rows[from..], n_heads, 2048, |at, out| for (i, out) in out.chunks_exact_mut(n_heads).enumerate() {
            let k = before + at + i;
            hash.rows(all[k].unwrap(), &all[..k], out);
        });
    }
    ple_read(m, ring, &rows, dst)
}

/// Liest die Tabellenzeilen `rows` in einer Anfrage und entpackt sie als FP32 nach `dst`.
fn ple_read(m: &Model, ring: &mut PleUring, rows: &[u32], dst: &mut [u8]) -> Result<(), E> {
    let (row, iq4) = (m.ple.row_bytes, m.catalog.ple_table.ty == Ty::IQ4NL);
    let mut raw = vec![0u8; rows.len() * row];
    ring.read_rows(rows, &mut raw)?;
    // Bytes f32 je Tabellenzeile.
    let wide = if iq4 { row / 18 * 128 } else { row * 2 };
    let dst = &mut dst[..rows.len() * wide];
    on_threads(dst, wide, 2048, |at, out| {
        let raw = &raw[at * row..][..out.len() / wide * row];
        if iq4 {
            for (o, b) in out.as_chunks_mut::<128>().0.iter_mut().zip(raw.as_chunks::<18>().0) {
                for (o, v) in o.as_chunks_mut::<4>().0.iter_mut().zip(ikarus_decode::reference::dequant_iq4_nl_block(b)) { *o = v.to_le_bytes(); }
            }
        } else {
            for (o, b) in out.as_chunks_mut::<4>().0.iter_mut().zip(raw.as_chunks::<2>().0) {
                *o = f32::from_bits((u16::from_le_bytes(*b) as u32) << 16).to_le_bytes();
            }
        }
    });
    Ok(())
}

type PoolRoom<'a, 'm> = Box<dyn FnOnce(&Engine<'m>) -> Result<usize, String> + 'a>;
pub struct Engine<'m> {
    z: Shape,
    /// Expertenpool, wenn die Experten im RAM liegen (`Model::offload`).
    pool: Option<experts::Pool<'m>>,
    m: &'m Model,
    /// Verhindert Engines auf freigegebenen Experten und die Freigabe unter einer zweiten Engine.
    _lease: ikarus_loader::model::ExpertLease<'m>,
    d: &'m Device,
    glue: Glue,
    proj: Proj,
    indexer: Indexer,
    xmx: Xmx,
    pack: Kernel,
    _kvm: Module,
    lut: Buf<'m>,
    l: CmdList,
    /// Aufgezeichnete Liste + Queue: ein Submit je Schritt statt Einzelstarts (Feld `replay`).
    rec: CmdList,
    queue: ikarus_l0::Queue,
    pub replay: bool,
    replaying: bool,
    /// Arbeitsspeicher für Decode und Prüfschritte, je einer für den kurzen und den langen Durchgang.
    s: Scratch<'m>, lanes: [Scratch<'m>; 2],
    /// Der eigene Speicher der langen Bahn, solange sie sich einen vom Expertenpool geliehen hat.
    own: Option<Scratch<'m>>,
    st: State<'m>,
    pub mode: Mode,
    pub rows_max: usize,
    pub ctx_max: usize,
    kv_budget: Option<grow::Budget>,
    pos: usize,
    previous: Vec<u32>,
    /// Text an Zelle c steht auf Position c + shift: Ein Bild belegt weniger Positionen als Zellen.
    shift: i32,
    /// Während der Entwurfskopf Zeilen mit Bild in Reichweite bekommt: Position der ersten und ihr Eintrag in `s.rope`.
    rope_from: Option<(u32, P)>,
    vision: Option<Vision<'m>>,
    /// Nur für Tests: Nach so vielen erfolgreichen PLE-Lesevorgängen schlägt der nächste fehl (simulierter Lesefehler).
    #[doc(hidden)]
    pub ple_fail_after: Option<u32>,
    /// Fehlgeschlagene PLE-Vorlesevorgänge (verworfen; der nächste Schritt liest dann seriell).
    pub ple_prefetch_errors: u32,
    /// Replay: Liste schon abgeschickt (vor dem PLE-Vorlesen), `finish` wartet nur noch.
    submitted: bool,
    pub launches: usize,
    f16_eo_g: bool,
    /// q/k/v/Gate der GDN-Schichten in FP16 statt FP32 (`IKARUS_F16_QKV=1`), nur im schnellen Prefill.
    f16_qkv: bool,
    /// HC-Mix aus dem normierten Strom in INT8 statt aus FP32 (`IKARUS_HC_MIX_I8=1`); der Strom bleibt FP32.
    hc_mix_i8: bool,
    /// Dasselbe in FP16 (Vorgabe bei Qwen4, `IKARUS_HC_MIX_F16=0` aus; Flash ungeprüft, dort aus): Rundung 0,02 % statt 0,8 %.
    hc_mix_f16: bool,
    /// Option B: GGUF-Experten nach dem Umpacken freigegeben; Experten nur noch über W4.
    pub experts_released: bool,
    /// Dichte W8A8-Gewichte (Neon a0594e1), Schlüssel: Dateiversatz des GGUF-Tensors.
    w8: std::collections::HashMap<u64, (W8DenseWeight, bool)>,
    /// hc_down über verlustfreies per-32 W8A8 (Neon 2be6384) statt FP16-xn im XMX-Format; aus mit IKARUS_W8_HCDOWN=0.
    /// Bei Flash-Next gesetzt: keine HC- und Mix-Kernel mit den festen Maßen von Qwen4.
    joint_short: bool,
    /// Dichte Projektionen für wenige Zeilen, nur Flash-Next.
    row_dense: Option<RowDense>,
    /// Q8_0-Zeilenkernel für HC up und Shared Expert, nur Qwen4.
    row_q8: Option<RowQ8>,
    /// Flash-Next, Eingang des MTP-Kopfs: RMS je Strom statt über alle vier (XeStrata `--mtp-hnorm stream`).
    pub mtp_hnorm_stream: bool,
    /// Flash-Next: `draft` hört vor dem ersten Entwurf unter dieser Wahrscheinlichkeit auf.
    pub mtp_min_p: f32,
    /// Flash-Next: ab so vielen Zeilen rechnen dichte Produkte und Experten auf XMX in FP16, darunter die GEMVs.
    xmx_from: u32,
    /// Gerade rechnen Prompt-Zeilen (Qwen4 im Fast-Modus, Flash-Next): immer auf dem Weg langer Abschnitte. Sonst rundet ein kurzer Prompt anders, je
    /// nachdem, wie viele Zeilen anderer Prompts im selben Durchgang stehen, und bei Temperatur 0 wechselt der Text.
    wide: bool,
    /// Sprachfilter (`LoadOptions::langfix`) auf den Logits des Hauptmodells, die Entwürfe bleiben ohne.
    lang: Option<LangTables<'m>>,
    /// Nur für Messungen bei Flash-Next: Diese Schritte rechnen auch lange Abschnitte in FP32 statt über XMX in FP16.
    /// 1 dichte Produkte, 2 GDN, 4 Attention, 8 Experten; 16: dichte Produkte über OpenCL statt ESIMD, zur Kontrolle der Rundung.
    pub fp32_steps: u32,
    /// So viele Zeilen von `x` liegen noch gepackt im Eingabepuffer von `Xmx::product` (Flash-Next), 0: keine.
    x16_rows: u32,
    /// So viele Zeilen von `x` liegen als FP16-Kacheln in `s.x16` (von hc_up mitgeschrieben), 0: keine. Wie `x8_rows`.
    x_f16_rows: u32,
    /// hc_up schreibt die FP16-Kacheln gleich mit (`IKARUS_X16_DIREKT=0` schaltet ab).
    x16_direkt: bool,
    w8_hc_down: bool,
    /// IKARUS_HC8=0: hc_down per-32 wieder über f32-xn + Neons Packer (Vergleich).
    hc8_off: bool,
    /// x liegt für so viele Zeilen zusätzlich als INT8-A (sc = 128) in `x8` vor (0 = nein); IKARUS_X8=0 schaltet ab.
    x8_rows: u32,
    x8_off: bool,
    /// W4A8-Experten (Neon #167): je Schicht gate/up/down im 4-Bit-DPAS-B-Format, sonst None.
    w4: Vec<Option<[W4ExpertWeight; 3]>>,
    _w4_bufs: Vec<Buf<'m>>,
    /// Letzter Abschnitt: Sekunden bis alle Starts angehängt waren (Host) und bis zum Ende.
    pub host_s: f64,
    pub total_s: f64,
    /// Letzter Abschnitt: serielles PLE-Lesen vor dem Start (0 bei Vorlesen) und Warten in `finish` (Sekunden).
    /// IKARUS_GLUE_FUSE=0: Decode-Zwischenkernel unfusioniert (Gegenprobe D3).
    unfused_glue: bool,
    /// HC-Streuen und Norm in einem Start; der Kernel ist für beide Modellbreiten gebaut.
    hc_norm_fuse: bool,
    /// Opt-in Rang-1 Single-Kernel-Fusion `hc_up (W8A8) + ik_hc_mix_inv8` (`IKARUS_HC_UP_MIX=1`).
    hc_up_mix: bool,
    /// Gate, Up und SwiGLU des Shared Expert in einem Start (`IKARUS_SHEXP_FUSE`).
    shexp_fuse: bool,
    hc_down_pre: bool,
    /// 0=FP32, 1=BF16 (`IKARUS_HC_BF16=1`), 2=IEEE FP16 (`IKARUS_HC_F16=1` or `IKARUS_HC_BF16=f16`).
    hc_fmt: u8,
    hc_fmt_live: u8,
    mix_skip_x: bool,
    /// Der laufende Mix speist GDN oder QSA (nicht die FFN).
    mix_vor_mischer: bool,
    /// `s.x` ist nach dem letzten Mix nicht geschrieben, nur `s.x8` und `s.x16`.
    x_fehlt: bool,
    rope_tab_an: bool,
    /// Im Prüfschritt PLE lesen, während Schicht 0 rechnet (`IKARUS_PLE_NEBEN=0`: vorher).
    ple_neben: bool,
    /// 0=off, 1=all 6 in sc128, 2=norouter (router sc32, rest sc128), 3=sc32rb (router+beta_alpha sc32, rest sc128)
    w8_all: u8,
    /// Opt-in Rang-1 Teil 2: MoE-Down akkumuliert gewichtet per L2-FP32-Atomic nach `y` (`IKARUS_MOE_ATOMIC_Y=1`).
    moe_atomic_y: bool,
    atomic_y_ready: bool,
    /// Neon-2: IKARUS_GDN_PREFILL_FUSE=0 schaltet fusionierte Prefill-GDN-Vorbereitung ab (A/B).
    gdn_prefill_fuse: bool,
    /// HC-Schritt nach dem Mischer schreibt den Strom nicht zurück (`Some(false)`), der nach der FFN holt ihn nach (`Some(true)`).
    hc_defer: Option<bool>,
    /// Neon-2: 0-ULP Inline-Pack-Producer ik_norm_gate_i8 vor gw.out (W8A8 sc=128), per IKARUS_NORM_GATE_I8=0 abschaltbar (A/B).
    norm_gate_i8: bool,
    /// IKARUS_DECODE_W8: welche Matrizen im Decode über mm_decode_w8 laufen: aus (Standard), `shexp`, `all` (dazu hc_down,
    /// hc_up). Gemessen 19.12. (B1 Option B): aus 9,00 · shexp 8,93 · all 9,37 ms; hc_down hat nur 17 Workgroups (n = 260).
    decode_w8: DecodeW8,
    /// Experimental M8 for independent decode only. Activation rounding changes logits.
    decode_m8: DecodeM8,
    /// P1 Wave 1 (Neon): `IKARUS_P1_GEMV=1` aktiviert verlustfreie In-WG 8-SG K-Split-GEMVs (Original-GGUF-Skalen,
    /// 0 split_sum) + fusionierten Shared-Expert Q8_0 gate+up+SwiGLU im Decode.
    p1_gemv: bool,
    /// P1 Wave 2 (Neon): `IKARUS_P1_ROUTER=1` aktiviert vektorisiertes `ik_router_top8_rank_v4` (0 ULP).
    p1_router: bool,
    /// P1 Wave 3a (Neon): `IKARUS_P1_HC_FUSE=1` aktiviert 0-ULP fusioniertes `hc_down+hc_pre` & `hc_up+hc_mix` (−160 Starts/Token).
    p1_hc_fuse: bool,
    /// Neon-2 (#1150): Opt-in gepipelinte Decode-GEMVs fuer Q5_K (`IKARUS_P2_Q5K=1`) & IQ4_XS (`IKARUS_P2_IQ4XS=1`), oder beide via `IKARUS_P2_GEMV=1`.
    planar_w: std::collections::HashMap<u64, Buf<'m>>,
    p2_q4k: bool,
    p2_q5k: bool,
    p2_iq4xs: bool,
    /// Neon Wave 6: vier BF16-Projektionen der QSA-Schicht in einem Start, bitgleich (`IKARUS_W6_QSA4=0` schaltet ab).
    w6_qsa4: bool,
    /// Optionaler Prefix-Draft-Kopf 0..N auf bereits vorhandenem output/planar_w (0 Extra-VRAM, 0 map_id).
    mtp_prefix: Option<u32>,
    /// Überspringt ungenutztes `softmax_top` im Draft-Kopf (z. B. für `ikarus-adapter`, das `draft_probs()` nicht liest).
    mtp_skip_softmax: bool,
    /// Qwen4: unsichere Entwürfe nicht prüfen. An, wenn `IKARUS_MTP_MIN_P` gesetzt ist, geht vor `IKARUS_MTP_SKIP_SOFTMAX`.
    mtp_stop: bool,
    /// Number of M8 projections submitted by mm_any (diagnostic).
    pub m8_calls: u64,
    /// Decode-Attention ab dieser Position über Neons `attention_decode_split` (16 WGs je KV-Kopf, 93bcf07) statt
    /// `attention_f32` (2 WGs). IKARUS_ATT_SPLIT=<Position>, `off` = nie. Exact bleibt immer bei `attention_f32`.
    att_split_from: usize,
    /// Greedy: Top-1 per GPU-argmax (Neon `argmax_f32`), nur 8 B statt der Logits zurück; `Output::logits` bleibt leer,
    /// das Ergebnis steht in `top1`. Exakter Tie-Break: kleinere ID.
    pub greedy: bool,
    /// MTP-Prüfschritt (M2): Zustand vor `verify`, Eingaben je Schicht für die Rücknahme.
    vf: Option<Verify<'m>>,
    mtp: Option<Mtp<'m>>,
    /// Logits aller Zeilen des letzten `verify` zurücklesen (nur Prüfungen).
    pub verify_logits: bool,
    /// Top-1 (ID, Logit) des letzten Schritts mit `greedy`.
    pub top1: Option<(u32, f32)>,
    pub ple_s: f64,
    pub wait_s: f64,
    /// Messmodus: nach jeder Stufe synchronisieren und Zeit je Kategorie sammeln.
    pub profile: Option<std::collections::BTreeMap<&'static str, f64>>,
    /// Determinismus-Sonde: Prüfsummen von Zwischenständen (Position des Abschnitts, Schicht, Stelle, Summe).
    pub probe: Option<Vec<(usize, usize, &'static str, u64)>>,
    probe_host: Option<HostBuf>,
    mark: Option<std::time::Instant>,
}

fn host(d: &Device, bytes: usize) -> HostBuf { d.alloc_host(bytes.max(64), 64).expect("Host-USM") }

impl<'m> Engine<'m> {
    pub fn new(m: &'m Model, rows_max: usize, ctx_max: usize, mode: Mode) -> Result<Self, E> {
        Self::build(m, rows_max, ctx_max, mode, false, None, None)
    }

    /// Server-only startup. Release original routed experts in small groups.
    /// As with normal releasable weights, discard the model on any build failure.
    pub fn new_budgeted(m: &'m Model, rows_max: usize, ctx_max: usize, mode: Mode) -> Result<Self, E> {
        Self::build(m, rows_max, ctx_max, mode, true, None, None)
    }

    pub fn new_growing(m: &'m Model, rows_max: usize, ctx_max: usize, mode: Mode,
        room: impl Fn() -> Result<usize, String> + Send + Sync + 'static) -> Result<Self, E> {
        Self::build(m, rows_max, ctx_max, mode, true, Some(Box::new(room)), None)
    }

    /// Modell mit Experten im RAM. `pool` nennt die VRAM-Bytes für die häufig gebrauchten Experten und wird erst gefragt,
    /// wenn alle anderen Puffer stehen: So kann der Aufrufer den wirklich freien Rest vergeben.
    pub fn new_offloaded(m: &'m Model, rows_max: usize, ctx_max: usize, pool: impl FnOnce() -> Result<usize, String>) -> Result<Self, E> {
        Self::build(m, rows_max, ctx_max, Mode::Decode, false, None, Some(Box::new(|_| pool())))
    }

    /// Wie `new_offloaded` für `slots` Folgen: Der KV wächst je Folge mit und holt sich den Platz vom Expertenpool. `room`
    /// nennt das freie VRAM. Zustände und Mindest-KV der weiteren Folgen bleiben beim Verteilen frei. Bei einer Folge ist
    /// der KV wie bisher sofort ganz belegt.
    pub fn new_offloaded_slots(m: &'m Model, rows_max: usize, ctx_max: usize, slots: usize, room: impl Fn() -> Result<usize, String> + Clone + Send + Sync + 'static) -> Result<Self, E> {
        if slots <= 1 { return Self::new_offloaded(m, rows_max, ctx_max, room); }
        let first = room.clone();
        Self::build(m, rows_max, ctx_max, Mode::Decode, false, Some(Box::new(room)), Some(Box::new(move |e: &Engine<'m>| {
            first()?.checked_sub(e.extra_resident_bytes(slots).1 + DRIVER_LATER).ok_or_else(|| "zu wenig VRAM für die weiteren Folgen".into())
        })))
    }

    /// Zählung des Expertenpools seit dem Start.
    pub fn pool_stats(&self) -> Option<PoolStats> { self.pool.as_ref().map(|p| p.slots.stats) }
    pub fn cpu_workers(&self) -> usize { self.pool.as_ref().and_then(|p| p.cpu.as_ref()).map_or(0, workers::Workers::count) }
    pub fn pool_slots(&self) -> Option<usize> { self.pool.as_ref().map(|p| p.slots.per_layer()) }
    /// Live-Stand der Experten im VRAM für den Monitor: (je Schicht im VRAM, gesamt je Schicht, Schichten, Pool-Bytes, ausgelagert).
    pub fn expert_vram_info(&self) -> (usize, usize, usize, usize, bool) {
        let total = self.z.experts as usize;
        match &self.pool {
            Some(p) => {
                let per = p.slots.per_layer();
                (per, total, p.slots.layer_count(), per * p.slots.stride(), true)
            }
            None => (total, total, self.z.layers as usize, 0, false),
        }
    }
    /// Experten im ganzen Modell: (im VRAM, gesamt). Der MTP-Kopf zählt mit, sobald er geladen ist; seine liegen immer im VRAM.
    pub fn experts_overall(&self) -> (usize, usize) {
        let main = self.z.experts as usize * self.z.layers;
        let head = if self.mtp.is_some() { self.m.catalog.layers[self.z.layers].moe.gate_exps.dims[2] as usize } else { 0 };
        (self.pool.as_ref().map_or(main, |p| p.slots.loaded()) + head, main + head)
    }
    /// Zugriffe auf die PLE-Tabelle auf der SSD seit dem Start.
    pub fn ple_reads(&self) -> ikarus_loader::ple::PleReads { self.m.ple.reads() }
    /// Router-IDs mitschreiben (`true`) bzw. abholen.
    pub fn log_routes(&mut self, on: bool) -> Vec<(usize, Vec<u32>)> {
        self.pool.as_mut().and_then(|p| std::mem::replace(&mut p.log, on.then(Vec::new))).unwrap_or_default()
    }

    fn build(m: &'m Model, rows_max: usize, ctx_max: usize, mode: Mode, staged: bool, kv_budget: Option<grow::Budget>, pool: Option<PoolRoom<'_, 'm>>) -> Result<Self, E> {
        let c = &m.catalog.config;
        let z = Shape::new(c.is_flash_next());
        if z.flash && (mode != Mode::Decode || m.offload.is_none()) { return Err("Flash-Next rechnet nur im Decode-Modus mit Expertenarena".into()); }
        check_shape(c, &m.ple_hash, m.ple.row_bytes)?;
        check_types(&m.catalog)?;
        let most = if z.flash { FLASH_ROWS } else { PART_ROWS as usize };
        if !(1..=most).contains(&rows_max) || ctx_max > MAX_TOKENS || ctx_max == 0 {
            return Err(format!("rows_max 1..{most}, ctx_max 1..{MAX_TOKENS}").into());
        }
        // Vor jedem Gerätezugriff: keine Engine auf schon freigegebenen Experten.
        let lease = m.expert_use.lease()?;
        let d = &m.device;
        let glue = Glue::load_for(d, z.flash)?;
        let proj = Proj::load_for(d, z.flash)?;
        let indexer = Indexer::load(d)?;
        let xmx = Xmx::load_for(d, z.flash)?;
        let kvm = d.module_native(include_bytes!(concat!(env!("OUT_DIR"), "/kv4.bin")))?;
        let pack = kvm.kernel("ikv4_pack")?;
        pack.group_size(64, 1, 1)?;
        let l = d.compute_list(true)?;
        let rec = d.recorded_list(true)?;
        let queue = d.compute_queue()?;
        let lut_bytes = ikarus_decode::pack_iq_tables_le();
        let lut = Buf::new(d, lut_bytes.len());
        lut.put(&l, &lut_bytes);

        let nq = z.qsa();
        let f = |n: usize| Buf::new(d, n * 4);
        // Lange Durchgänge leihen sich ihren Arbeitsspeicher bei Flash-Next vom Expertenpool (`enter`).
        let few = rows_max.min(pass::DECODE_ROWS);
        let s = Scratch::new(d, z, few, few, ctx_max, &|n| Buf::new(d, n.max(64)));
        let lane = |rows: usize, most: usize| -> Result<_, E> {
            let mut s = Scratch::new(d, z, rows, most, ctx_max, &|n| Buf::new(d, n.max(64)));
            s.ple = Some(pass::Ple::new(m)?);
            Ok(s)
        };
        let small = rows_max.min(SHORT);
        let lanes = [lane(small, small)?, lane(if z.flash { 0 } else { rows_max }, rows_max)?];
        let st = State { z,
            gdn: (0..z.gdn()).map(|_| f(z.v as usize * 128 * 128)).collect(),
            small: f(z.small()),
            kv_tokens: (0..nq).map(|_| grow::buffer(d, ctx_max, |n| n * KV_TOKEN, kv_budget.is_some())).collect::<Result<_, _>>()?,
            kv_status: (0..nq).map(|_| grow::buffer(d, ctx_max, |n| n * 4, kv_budget.is_some())).collect::<Result<_, _>>()?,
            index_keys: (0..nq).map(|_| grow::buffer(d, ctx_max, grow::index_bytes, kv_budget.is_some())).collect::<Result<_, _>>()?,
        };
        let mut e = Engine { z, row_dense: None, row_q8: None, mtp_hnorm_stream: std::env::var("IKARUS_MTP_HNORM").map_or(true, |v| v != "all"), mtp_min_p: std::env::var("IKARUS_MTP_MIN_P").ok().and_then(|v| v.parse().ok()).unwrap_or(0.6), pool: None, kv_budget, m, _lease: lease, d, glue, proj, indexer, xmx, _kvm: kvm, pack, lut, l, rec, queue, replay: false, replaying: false, s, lanes, own: None, st, mode, rows_max, ctx_max, pos: 0,
            wide: false, lang: None, previous: Vec::new(), shift: 0, rope_from: None, vision: None, submitted: false, ple_fail_after: None, ple_prefetch_errors: 0, launches: 0, f16_eo_g: std::env::var("IKARUS_F16_EO_G").map_or(!z.flash, |v| v == "1"), f16_qkv: std::env::var("IKARUS_F16_QKV").is_ok_and(|v| v == "1"), hc_mix_i8: std::env::var("IKARUS_HC_MIX_I8").is_ok_and(|v| v == "1"), hc_mix_f16: std::env::var("IKARUS_HC_MIX_F16").map_or(!z.flash && !std::env::var("IKARUS_HC_MIX_I8").is_ok_and(|v| v == "1"), |v| v == "1"), experts_released: false, w8: Default::default(), joint_short: false, fp32_steps: 0, x16_rows: 0, x_f16_rows: 0, mix_vor_mischer: false, x_fehlt: false, ple_neben: std::env::var("IKARUS_PLE_NEBEN").map_or(true, |v| v != "0"), rope_tab_an: std::env::var("IKARUS_ROPE_TAB").map_or(true, |v| v != "0"), x16_direkt: std::env::var("IKARUS_X16_DIREKT").map_or(true, |v| v != "0"), xmx_from: if z.flash { std::env::var("IKARUS_FLASH_XMX").ok().and_then(|v| v.parse().ok()).unwrap_or(12) } else { u32::MAX }, w8_hc_down: false, hc8_off: std::env::var("IKARUS_HC8").is_ok_and(|v| v == "0"), x8_rows: 0, x8_off: std::env::var("IKARUS_X8").is_ok_and(|v| v == "0"), w4: Vec::new(), _w4_bufs: Vec::new(), host_s: 0.0, total_s: 0.0, ple_s: 0.0, wait_s: 0.0, unfused_glue: std::env::var("IKARUS_GLUE_FUSE").is_ok_and(|v| v == "0"), hc_norm_fuse: std::env::var("IKARUS_GLUE_FUSE").map_or(true, |v| v != "0"), hc_up_mix: ikarus_prefill::fast_switch("IKARUS_HC_UP_MIX"), shexp_fuse: std::env::var("IKARUS_SHEXP_FUSE").is_ok_and(|v| v == "1"), hc_down_pre: std::env::var("IKARUS_HC_DOWN_PRE").is_ok_and(|v| v == "1"), hc_fmt: if std::env::var("IKARUS_HC_F16").is_ok_and(|v| v == "1") || std::env::var("IKARUS_HC_BF16").is_ok_and(|v| v == "f16") { 2 } else if std::env::var("IKARUS_HC_BF16").is_ok_and(|v| v == "1") { 1 } else { 0 }, hc_fmt_live: 0, mix_skip_x: false, w8_all: match std::env::var("IKARUS_W8_ALL").as_deref() { Ok("1") => 1, Ok("norouter") => 2, Ok("sc32rb") => 3, _ => 0 }, moe_atomic_y: std::env::var("IKARUS_MOE_ATOMIC_Y").is_ok_and(|v| v == "1"), atomic_y_ready: false, gdn_prefill_fuse: !std::env::var("IKARUS_GDN_PREFILL_FUSE").is_ok_and(|v| v == "0"), decode_m8: DecodeM8::Off, hc_defer: None, norm_gate_i8: !std::env::var("IKARUS_NORM_GATE_I8").is_ok_and(|v| v == "0"), p1_gemv: ikarus_prefill::decode_switch("IKARUS_P1_GEMV"), p1_router: ikarus_prefill::decode_switch("IKARUS_P1_ROUTER"), p1_hc_fuse: ikarus_prefill::decode_switch("IKARUS_P1_HC_FUSE"), planar_w: Default::default(), p2_q4k: ikarus_prefill::decode_switch("IKARUS_P2_Q4K"), p2_q5k: ikarus_prefill::decode_switch_group("IKARUS_P2_Q5K", "IKARUS_P2_GEMV"), p2_iq4xs: ikarus_prefill::decode_switch_group("IKARUS_P2_IQ4XS", "IKARUS_P2_GEMV"), mtp_prefix: std::env::var("IKARUS_MTP_PREFIX").ok().and_then(|v| v.parse::<u32>().ok()).filter(|&n| n >= 256 && n < VOCAB && n.is_multiple_of(8)), mtp_skip_softmax: std::env::var("IKARUS_MTP_SKIP_SOFTMAX").is_ok_and(|v| v == "1") && std::env::var_os("IKARUS_MTP_MIN_P").is_none(), mtp_stop: std::env::var_os("IKARUS_MTP_MIN_P").is_some(), w6_qsa4: !std::env::var("IKARUS_W6_QSA4").is_ok_and(|v| v == "0"), m8_calls: 0, decode_w8: match std::env::var("IKARUS_DECODE_W8").as_deref() { Ok("shexp") => DecodeW8::Shexp, Ok("all") => DecodeW8::All, _ => DecodeW8::Off }, att_split_from: match std::env::var("IKARUS_ATT_SPLIT").as_deref() { Ok("off") => usize::MAX, Ok(v) => v.parse().unwrap_or(ATT_SPLIT_FROM), Err(_) => ATT_SPLIT_FROM }, greedy: false, top1: None, vf: None, mtp: None, verify_logits: false, profile: None, probe: None, probe_host: None, mark: None };
        e.lang = m.langfix.as_ref().map(|f| LangTables::new(d, &e.l, f, VERIFY_MAX)).transpose()?;
        e.proj.lut = e.lut.ptr();
        e.xmx.lut = e.lut.ptr();
        if z.flash {
            // Fusionierte Kernel mit festen Qwen4-Maßen: aus, bis es sie für diese Form gibt.
            e.unfused_glue = true;
            // Ab 64 Zeilen nähme die Engine sonst HC- und Mix-Kernel mit festen 2048 Werten. `Resident` lehnt dieses Modell ab,
            // niemand setzt den Schalter also zurück.
            e.joint_short = true;
            e.row_dense = Some(RowDense::load(d)?);
            (e.p1_gemv, e.p1_router, e.p1_hc_fuse, e.hc_up_mix, e.w6_qsa4) = (false, false, false, false, false);
            // Vor dem Pool: Er bekommt den Rest des VRAM.
            if m.offload.as_ref().is_some_and(|o| o.mtp_head.is_some()) {
                e.mtp_enable()?;
                e.ensure_verify();
            }
            let room = pool.ok_or("Expertenpool ohne Größe")?(&e)?;
            e.pool = Some(experts::Pool::new(d, &m.offload.as_ref().unwrap().arena, &z, rows_max, room)?);
            // Nur neben der Copy-Engine und den Zeilenkernen, also unter `xmx_from` Zeilen.
            if e.pool.as_ref().unwrap().ready.is_some() && let Some(c) = workers::Workers::from_env(d, rows_max.min(e.xmx_from as usize), z.top as usize, z.h as usize)? {
                let arena = &m.offload.as_ref().unwrap().arena;
                for i in 0..z.layers {
                    let w = &m.catalog.layers[i].moe;
                    let form = workers::flash(w.gate_exps.ty, w.up_exps.ty, w.down_exps.ty).ok_or("IKARUS_CPU_WORKERS: Format der Experten")?;
                    if !workers::fits(form, arena, i) { return Err("IKARUS_CPU_WORKERS: Form der Experten".into()); }
                }
                e.pool.as_mut().unwrap().cpu = Some(c);
            }
            // Der längste Abschnitt muss sich seinen Speicher leihen können: jetzt prüfen, nicht beim ersten langen Prompt.
            {
                let need = Self::loan(d, z, rows_max, ctx_max, None).1;
                let p = e.pool.as_mut().unwrap();
                p.slots.lend(p.mem.p.size, need, rows_max >= experts::STAGE_ROWS)?;
                p.slots.unlend();
                // So weit darf wachsender KV den Pool verkleinern: Der längste Abschnitt passt weiterhin.
                let share = std::env::var("IKARUS_POOL_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(POOL_MIN);
                let mut n = p.most;
                while n > share.max(1) && p.slots.lend((n - 1) * p.slots.stride(), need, rows_max >= experts::STAGE_ROWS).is_ok() { n -= 1; p.slots.unlend(); }
                p.slots.unlend();
                p.least = n;
                p.learn()?;
            }
            if let Some(f) = &mut e.xmx.flash { f.table = e.pool.as_ref().unwrap().rows.table(); }
            e.reset()?;
            return Ok(e);
        }
        // Zeilenkernel von Flash Next für die dichten Gewichte im Decode, auf der B70 3 bis 8 % schneller bei gleicher Güte (decode-grenze/README.md). `=0` schaltet ab.
        if std::env::var("IKARUS_DENSE_ESIMD").map_or(true, |v| v != "0") {
            e.row_dense = Some(RowDense::load(d)?);
            eprintln!("Dichte Zeilenkernel im Decode: an");
        }
        // HC up und Shared Expert (Q8_0), auf der B70 im ganzen Decode 2,5 % schneller mit 3 und 3,7 % mit 6 Entwürfen. `=0` schaltet ab.
        if std::env::var("IKARUS_Q8_ESIMD").map_or(true, |v| v != "0") {
            e.row_q8 = Some(RowQ8::load(d)?);
            eprintln!("Q8_0-Zeilenkernel im Decode: an");
        }
        if ikarus_prefill::decode_switch("IKARUS_P2_Q6K_PLANAR") {
            let mut ts: Vec<&Tensor> = Vec::new();
            ts.push(&m.catalog.output);
            for ly in m.catalog.layers.iter().take(40) {
                match &ly.mixer {
                    Mixer::Gdn(g) => { ts.push(&g.qkv_gate); ts.push(&g.out); }
                    Mixer::Qsa(q) => { ts.push(&q.q); ts.push(&q.k); ts.push(&q.v); ts.push(&q.out); }
                }
            }
            let mut total = 0usize;
            for t in ts {
                let (k, n) = (t.dims[0] as u32, t.dims[1] as u32);
                if t.ty != Ty::Q6K || !k.is_multiple_of(2048) || n < 2048 || e.row_kernel(t, n, k, 1).is_some() { continue; }
                let bytes = n as usize * (k as usize / 256) * 210;
                let pl = Buf::new(d, bytes);
                e.proj.q6_k_to_planar(&e.l, e.w(t), pl.ptr(), n, k)?;
                e.planar_w.insert(t.file_offset, pl);
                total += bytes;
            }
            e.l.sync()?;
            eprintln!("Q6_K planar: {} matrices, {total} extra bytes", e.planar_w.len());
        }
        if mode == Mode::Fast {
            e.repack_w4(staged)?;
            if std::env::var("IKARUS_W8").map_or(true, |v| v != "0") { e.repack_w8()?; }
        }
        e.reset()?;
        Ok(e)
    }

    /// Experten einmalig ins 4-Bit-DPAS-B-Format (Neon #167). Option B, wenn das Modell mit
    /// `releasable_experts` geladen ist: alle 40 Schichten, danach GGUF-Experten freigeben (Experten
    /// dann nur noch über W4, Exact nicht mehr möglich). Sonst Option A: `IKARUS_W4_LAYERS` (Vorgabe 32),
    /// GGUF-Experten bleiben für Exact/Decode.
    fn repack_w4(&mut self, staged: bool) -> Result<(), E> {
        let releasable = self.m.weights.vm.is_some();
        let n_layers: usize = std::env::var("IKARUS_W4_LAYERS").ok().and_then(|v| v.parse().ok())
            .unwrap_or(if releasable { 40 } else { 32 }).min(40);
        // Never partially release a fallback model. Validate the entire set first.
        let stream = staged && releasable && n_layers == 40 && self.m.catalog.layers.iter().take(40).all(|ly| {
            let mw = &ly.moe;
            let g = w4_expert_is_odd4(mw.gate_exps.ty);
            g.is_some() && g == w4_expert_is_odd4(mw.up_exps.ty) && w4_expert_is_odd4(mw.down_exps.ty).is_some()
        });
        let t0 = std::time::Instant::now();
        let lut = self.lut.ptr();
        let mut freed = 0;
        let mut done = 0;
        for i in 0..40 {
            let mw = &self.m.catalog.layers[i].moe;
            let ts = [&mw.gate_exps, &mw.up_exps, &mw.down_exps];
            let odd: Vec<_> = ts.iter().map(|t| w4_expert_is_odd4(t.ty)).collect();
            if i >= n_layers || odd.iter().any(|o| o.is_none()) || odd[0] != odd[1] {
                self.w4.push(None);
                continue;
            }
            let mut ws = Vec::new();
            for (t, o) in ts.iter().zip(&odd) {
                let (n, k) = (t.dims[1] as u32, t.dims[0] as u32);
                let (wb, sb) = w4_expert_sizes(256, n, k);
                let (bw, bs) = (Buf::new(self.d, wb), Buf::new(self.d, sb));
                unsafe { self.xmx.repack_expert_w4(&self.l, t.ty, 256, n, k, self.w(t), lut, bw.ptr(), bs.ptr())? };
                ws.push(W4ExpertWeight { w4: bw.ptr(), sc: bs.ptr(), odd4: o.unwrap(), n, k });
                self._w4_bufs.push(bw);
                self._w4_bufs.push(bs);
            }
            self.w4.push(Some([ws[0], ws[1], ws[2]]));
            done += 1;
            if stream && done % 4 == 0 {
                self.l.sync()?;
                freed += self.release_packed(done - 4..done)?;
            }
        }
        self.l.sync()?;
        if releasable && done == 40 {
            if !stream { freed = self.release_packed(0..40)?; }
            self.experts_released = true;
        }
        eprintln!("W4A8-Experten: {done} Schichten umgepackt in {:.2} s, GGUF-Experten freigegeben: {:.2} GiB",
            t0.elapsed().as_secs_f64(), freed as f64 / (1u64 << 30) as f64);
        Ok(())
    }

    fn release_packed(&self, layers: std::ops::Range<usize>) -> Result<usize, E> {
        self._lease.begin_release()?;
        let mut freed = 0;
        for i in layers {
            assert!(i < 40 && self.w4[i].is_some());
            let mw = &self.m.catalog.layers[i].moe;
            for t in [&mw.gate_exps, &mw.up_exps, &mw.down_exps] {
                // SAFETY: conversion completed and synchronized, MTP layer 40 is excluded.
                freed += unsafe { self.m.release(t)? };
            }
        }
        Ok(freed)
    }

    /// Heiße dichte Projektionen (Neon #171: qkv_gate, ssm_out, attn_q, attn_out, hc_down/up, shexp)
    /// einmalig ins 8-Bit-DPAS-B-Format; die GGUF-Gewichte bleiben (Decode, kleine Abschnitte).
    fn repack_w8(&mut self) -> Result<(), E> {
        let t0 = std::time::Instant::now();
        let mut ts: Vec<&Tensor> = Vec::new();
        let mut sc32_extra: std::collections::HashSet<u64> = std::collections::HashSet::new();
        for ly in self.m.catalog.layers.iter().take(40) {
            for hc in [&ly.hc_attn, &ly.hc_ffn] { ts.push(&hc.down_inject); ts.push(&hc.up); }
            match &ly.mixer {
                Mixer::Gdn(g) => {
                    ts.push(&g.qkv_gate);
                    ts.push(&g.out);
                    if self.w8_all > 0 {
                        ts.push(&g.beta_alpha);
                        if self.w8_all == 3 { sc32_extra.insert(g.beta_alpha.file_offset); }
                    }
                }
                Mixer::Qsa(q) => {
                    ts.push(&q.q);
                    ts.push(&q.out);
                    if self.w8_all > 0 {
                        ts.push(&q.k);
                        ts.push(&q.v);
                        ts.push(&q.indexer.q_proj);
                        ts.push(&q.indexer.k_proj);
                    }
                }
            }
            ts.extend([&ly.moe.gate_sh, &ly.moe.up_sh, &ly.moe.down_sh]);
            if self.w8_all > 0 {
                ts.push(&ly.moe.router);
                if self.w8_all >= 2 { sc32_extra.insert(ly.moe.router.file_offset); }
            }
        }
        let hcd: std::collections::HashSet<u64> = self.m.catalog.layers.iter().take(40)
            .flat_map(|ly| [ly.hc_attn.down_inject.file_offset, ly.hc_ffn.down_inject.file_offset]).collect();
        let hc_ok = std::env::var("IKARUS_W8_HCDOWN").map_or(true, |v| v != "0")
            && self.m.catalog.layers.iter().take(40).all(|ly| ly.hc_attn.down_inject.ty == Ty::Q8_0 && ly.hc_ffn.down_inject.ty == Ty::Q8_0);
        let mut bytes = 0;
        for t in ts {
            let (k, n) = (t.dims[0] as u32, t.dims[1] as u32);
            let is_hcd = hcd.contains(&t.file_offset);
            let sc32 = is_hcd || sc32_extra.contains(&t.file_offset);
            // hc_down nur verlustfrei (Q8_0 mit per-32 Scales), sonst bleibt es beim FP16-xn-Weg.
            if is_hcd && !hc_ok { continue; }
            if !sc32 && (!k.is_multiple_of(128) || k > 8192) { continue; }
            let (wb, sb) = if sc32 { w8_dense_sc32_sizes(n, k) } else { w8_dense_sizes(n, k) };
            let (bw, bs) = (Buf::new(self.d, wb), Buf::new(self.d, sb));
            unsafe {
                if sc32 { self.xmx.repack_dense_w8_sc32(&self.l, t.ty, n, k, self.w(t), bw.ptr(), bs.ptr())? }
                else { self.xmx.repack_dense_w8(&self.l, t.ty, n, k, self.w(t), bw.ptr(), bs.ptr())? }
            }
            self.w8.insert(t.file_offset, (W8DenseWeight { w8: bw.ptr(), sc: bs.ptr(), n, k }, sc32));
            bytes += wb + sb;
            self._w4_bufs.push(bw);
            self._w4_bufs.push(bs);
        }
        self.l.sync()?;
        self.w8_hc_down = hc_ok;
        eprintln!("W8A8-Dicht (hc_down per-32: {hc_ok}): {} Matrizen umgepackt in {:.2} s, {:.2} GiB", self.w8.len(), t0.elapsed().as_secs_f64(),
            bytes as f64 / (1u64 << 30) as f64);
        Ok(())
    }

    /// Neue Sequenz: alle Zustände auf null.
    pub fn reset(&mut self) -> Result<(), E> {
        let l = &self.l;
        let z = |b: &Buf| unsafe { l.zero(b.p.ptr, b.p.size) };
        for b in self.st.gdn.iter().chain(&self.st.kv_tokens).chain(&self.st.kv_status).chain(&self.st.index_keys) { z(b)?; }
        z(&self.st.small)?;
        l.sync()?;
        if let Some(t) = &mut self.mtp { t.pend = None; }
        (self.pos, self.shift) = (0, 0);
        self.previous.clear();
        Ok(())
    }

    /// Fortsetzen nach einem bestätigten Präfix: Position `pos` und Tokenhistorie (`tail`, die letzten Token vor
    /// `pos`, für den PLE-Hash zählen die letzten 2) setzen. Die Gerätezustände (KV, Index, GDN, Faltungen, PLE-Faltung)
    /// stellt der Aufrufer vorher passend zu `pos` her; die Engine prüft das nicht.
    /// `shift`: Abstand von Position zu Zelle an dieser Stelle, ohne Bilder 0.
    pub fn resume_at(&mut self, pos: usize, tail: &[u32], shift: i32) -> Result<(), E> {
        if pos > self.st.kv_tokens[0].p.size / KV_TOKEN { return Err(format!("Position {pos} > {}", self.ctx_max).into()); }
        if tail.len() > pos { return Err("tail länger als pos".into()); }
        if tail.len() < pos.min(2) { return Err("tail braucht die letzten min(pos, 2) Token".into()); }
        (self.pos, self.shift) = (pos, shift);
        self.previous = tail[tail.len().saturating_sub(3)..].to_vec();
        Ok(())
    }

    /// MTP einschalten (M3): Block 40 als Draft. Ab dann rechnen Schritte Schicht 39 für alle Zeilen und schreiben die
    /// MTP-KV der Zellen mit; `draft` liefert Entwürfe. Vor dem ersten Schritt aufrufen (oder nach `reset`).
    pub fn mtp_enable(&mut self) -> Result<(), E> {
        if self.m.catalog.layers.get(self.z.layers).is_none_or(|l| l.nextn.is_none()) { return Err("Modell ohne MTP-Block".into()); }
        if self.pos != 0 { return Err("mtp_enable nur vor dem ersten Schritt".into()); }
        if self.mtp.is_some() { return Ok(()); }
        let (d, r, c) = (self.d, self.rows_max, self.ctx_max);
        let chunk = r.min(MTP_CHUNK).max(VERIFY_MAX);
        let f = |n: usize| Buf::new(d, n * 4);
        let (h, sw) = (self.z.h as usize, self.z.s() as usize);
        // Flash-Next: Einbettungen (f32) statt IDs, denn token_embd liegt im RAM. Nur die Entwürfe schreiben sie, je Slot eine Zeile.
        let ids = if self.z.flash { VERIFY_MAX * h * 4 } else { r * 4 };
        self.mtp = Some(Mtp { kv_tokens: grow::buffer(d, c, |n| n * KV_TOKEN, self.kv_budget.is_some())?, kv_status: grow::buffer(d, c, |n| n * 4, self.kv_budget.is_some())?,
            x: f(chunk * 8 * h), rm: f(chunk * sw), rin: f(chunk * sw), vr: f(VERIFY_MAX * sw),
            pend_r: f(sw), pend: None, drafts: f(32 + 64), ids: [host(d, ids), host(d, ids)], ids_slot: 0, back: host(d, 128), dhead: None, probs: Vec::new() });
        let v = mtp_vocab_default(self.m.offload.as_ref().and_then(|o| o.mtp_head.as_deref()))?;
        self.mtp_draft_vocab(v.as_deref())
    }

    /// Token im Draft-Kopf (`None`: ganzes Vokabular).
    pub fn mtp_draft_rows(&self) -> Option<u32> { self.mtp.as_ref()?.dhead.as_ref().map(|h| h.2) }

    /// Draft-Kopf nur über die Token `ids` (z. B. XeStrata `draft_vocab.bin`): Entwürfe außerhalb sind dann unmöglich,
    /// der Kopf liest entsprechend weniger Gewichte. `None` = ganzes Vokabular. Nach `mtp_enable`.
    pub fn mtp_draft_vocab(&mut self, ids: Option<&[u32]>) -> Result<(), E> {
        let out = &self.m.catalog.output;
        let d = self.d;
        let (src_w, is_planar) = match self.planar_w.get(&out.file_offset) {
            Some(pl) => (pl.ptr(), true),
            None => (self.w(out), false),
        };
        let t = self.mtp.as_mut().ok_or("mtp_draft_vocab ohne mtp_enable")?;
        let Some(ids) = ids else { t.dhead = None; return Ok(()) };
        if ids.is_empty() || ids.iter().any(|&i| i >= VOCAB) { return Err("draft_vocab: IDs".into()); }
        let row = out.bytes as usize / VOCAB as usize;
        if !row.is_multiple_of(4) || row * VOCAB as usize != out.bytes as usize { return Err("draft_vocab: Zeilenlänge".into()); }
        let n = ids.len();
        let (rows, table) = (Buf::new(d, n * row + ikarus_prefill::row_dense::OVERREAD), Buf::new(d, n * 4));
        table.put(&self.l, ids);
        self.glue.gather_rows(&self.l, src_w, table.ptr(), rows.ptr(), (row / 4) as u32, n as u32)?;
        self.l.sync()?;
        self.mtp.as_mut().unwrap().dhead = Some((rows, table, n as u32, is_planar));
        Ok(())
    }

    /// Schreibt die MTP-Zellen zu den angenommenen Zeilen `src` eines Prüfschritts mit den Token `ids` ab `first`. Nur einreihen.
    fn mtp_feed(&mut self, src: P, ids: &[u32], first: usize) -> Result<(), E> {
        // Flash-Next: Die Einbettungen stehen noch vom Schritt selbst im Host-Puffer des Pools, Zeile j = ids[j]. Der nächste
        // Schritt überschreibt ihn, deshalb wartet `accept` dort auf das Gerät. Qwen4 wechselt zwischen zwei Puffern.
        let ids_d = if let Some(p) = &self.pool { p.embd.ptr as P } else {
            let plain: Vec<u32> = ids.iter().map(|&id| self.text_id(id)).collect();
            let t = self.mtp.as_mut().unwrap();
            t.ids_slot ^= 1;
            let b = &mut t.ids[t.ids_slot];
            for (o, id) in b.as_mut_slice().as_chunks_mut::<4>().0.iter_mut().zip(plain) { *o = id.to_le_bytes(); }
            b.ptr as P
        };
        self.mtp_feed_rows(src, ids_d, ids.len(), first)
    }

    /// Statt `mtp_feed_rows`, wenn der Entwurfskopf diese Zeilen nicht mehr liest. Die Zellen werden null: Setzt nach einem Abbruch
    /// doch jemand hier auf, sieht der Kopf leere Zellen statt alter. Das trifft nur Entwürfe, die das Hauptmodell prüft.
    fn mtp_skip(&mut self, first: usize, rows: usize) -> Result<(), E> {
        let Some(t) = self.mtp.as_mut() else { return Ok(()) };
        let from = t.pend.take().map_or(first, |(p, _)| p.min(first));
        for (b, n) in [(&t.kv_tokens, KV_TOKEN), (&t.kv_status, 4)] {
            unsafe { self.l.zero(b.ptr().wrapping_byte_add(from * n) as *mut c_void, (first + rows - from) * n)? };
        }
        Ok(())
    }

    /// Schreibt die MTP-Zellen (nur KV) zu `n` aufeinanderfolgenden Zeilen der gewählten Folge: `src` R nach der letzten Schicht
    /// [n][S], `ids` Token-IDs oder Einbettungen je Zeile (`mtp_ids`), unverändert bis zum nächsten Warten. Zelle j braucht Token
    /// j+1: Die letzte Zeile wartet als `pend` auf das nächste Token. Bildzeilen gelten als Bildtoken; das trifft nur Entwürfe.
    pub(crate) fn mtp_feed_rows(&mut self, src: P, ids: P, n: usize, first: usize) -> Result<(), E> {
        let (row, unit) = (self.z.s() as usize * 4, self.mtp_ids().1);
        let (pend, pend_r, rin) = { let t = self.mtp.as_ref().ok_or("Zellen ohne MTP")?; (t.pend, t.pend_r.ptr(), t.rin.ptr()) };
        if let Some((at, false)) = pend { self.mtp_core(pend_r, ids, 1, at as u32, None)?; }
        for at in (0..n - 1).step_by(MTP_CHUNK) {
            let rows = (n - 1 - at).min(MTP_CHUNK);
            unsafe { self.l.copy(rin as *mut c_void, src.wrapping_byte_add(at * row), rows * row, None)? };
            self.mtp_core(rin, ids.wrapping_byte_add((at + 1) * unit), rows as u32, (first + at) as u32, None)?;
        }
        unsafe { self.l.copy(pend_r as *mut c_void, src.wrapping_byte_add((n - 1) * row), row, None)? };
        self.mtp.as_mut().unwrap().pend = Some((first + n - 1, false));
        Ok(())
    }

    /// Block 40 für `rows` Zellen ab Position `first`: Eingang R (`r_src`, [Zeilen][S]) und Token (`ids_d`, Gerät).
    /// Schreibt immer die MTP-KV. Mit `full = Some(slot)` (nur eine Zeile) zusätzlich Attention, MoE, Kopf und argmax
    /// nach drafts[slot]; das neue R liegt dann in `rm`. Läuft mit den Decode-Pfaden (GGUF-Gewichte).
    fn mtp_core(&mut self, r_src: P, ids_d: P, rows: u32, first: u32, full: Option<usize>) -> Result<(), E> {
        let saved = self.mode;
        let saved_ind = self.proj.independent;
        let saved_hc8 = self.hc8_off;
        if full.is_some() || rows <= 8 {
            self.mode = Mode::Decode;
        } else {
            // Block 40 ist nicht in `self.w8` umgepackt; XMX-DPAS Path::F16 statt Decode-GEMV nutzen.
            self.hc8_off = true;
        }
        self.proj.independent = false;
        let r = self.mtp_core_inner(r_src, ids_d, rows, first, full, None);
        self.hc8_off = saved_hc8;
        self.proj.independent = saved_ind;
        self.mode = saved;
        r
    }

    /// `cells`: Jede Zeile gehört zu einem anderen Slot; Ergebnisse ab drafts[slot], Tabellen im Bereich
    /// der QSA-Schicht `.1`. Sonst sind die Zeilen aufeinanderfolgende Zellen der gewählten Folge.
    fn mtp_core_inner(&mut self, r_src: P, ids_d: P, rows: u32, first: u32, full: Option<usize>, cells: Option<(&[MtpCell], usize)>) -> Result<(), E> {
        let m = self.m;
        let z = self.z;
        let ly = &m.catalog.layers[z.layers];
        let nx = ly.nextn.as_ref().unwrap();
        let Mixer::Qsa(qw) = &ly.mixer else { return Err("Block 40 ist keine QSA-Schicht".into()) };
        let t = self.mtp.as_ref().unwrap();
        let (xin, rm, tok, stat, drafts) = (t.x.ptr(), t.rm.ptr(), t.kv_tokens.ptr(), t.kv_status.ptr(), t.drafts.ptr());
        if let Some(ep) = &nx.e_proj {
            // XeStrata mtp.cpp: R = fc_hidden(rms(R)·hnorm) je Strom + fc_embedding(rms(e)·enorm). `ids_d` zeigt auf Einbettungen.
            let (en, e2, hn) = (xin, xin.wrapping_byte_add((rows * z.h * 4) as usize), xin.wrapping_byte_add((rows * 2 * z.h * 4) as usize));
            // rmsnorm schreibt an dieselbe Stelle je Zeile; die Einbettung liegt im Host-Speicher und wird nur gelesen.
            self.glue.rmsnorm(&self.l, ids_d, self.w(&nx.enorm), en, rows, 1, z.h, z.h, z.h, 0)?;
            if self.mtp_hnorm_stream { self.glue.rmsnorm(&self.l, r_src, self.w(&nx.hnorm), hn, rows, 4, z.h, z.s(), z.h, z.h)?; }
            else { self.glue.rmsnorm(&self.l, r_src, self.w(&nx.hnorm), hn, rows, 1, z.s(), z.s(), z.s(), 0)?; }
            self.tick("m:eh_in")?;
            self.mm(ep, en, e2, rows)?;
            self.mm(&nx.eh_proj, hn, rm, 4 * rows)?;
            self.glue.add_streams(&self.l, e2, rm, rows, z.h)?;
            self.launches += 2;
        } else {
            self.glue.mtp_eh_in(&self.l, self.w(&m.catalog.token_embd), ids_d, r_src, self.w(&nx.enorm), self.w(&nx.hnorm), xin, rows, z.h)?;
            self.tick("m:eh_in")?;
            // Vier Zeilen je Zelle. Im Decode höchstens acht je Start: Nur so weit rechnen die Zeilenkernel (`row_kernel`), und eine Zelle
            // muss allein und neben anderen bitgleich sein.
            let step = if self.mode == Mode::Decode { 8 } else { 4 * rows };
            let (from, to) = (nx.eh_proj.dims[0] as usize * 4, nx.eh_proj.dims[1] as usize * 4);
            for at in (0..4 * rows).step_by(step as usize) {
                let i = at as usize;
                self.mm(&nx.eh_proj, xin.wrapping_byte_add(i * from), rm.wrapping_byte_add(i * to), step.min(4 * rows - at))?;
            }
        }
        self.mix(&ly.hc_attn, rm, rows, false)?;
        let s = &self.s;
        let (x, q, k, v, att, y, groups, counts) = (s.x.ptr(), s.q.ptr(), s.k.ptr(), s.v.ptr(), s.o.ptr(), s.y.ptr(), s.groups.ptr(), s.counts.ptr());
        self.mm(&qw.k, x, k, rows)?;
        self.mm(&qw.v, x, v, rows)?;
        let one = [MtpCell { tok, stat, first, rope: self.rope_at(first) }];
        let (spans, width) = cells.map_or((&one[..], rows), |c| (c.0, 1));
        if cells.is_some() && spans.len() != rows as usize { return Err("MTP: Zellen je Slot".into()); }
        for (i, c) in spans.iter().enumerate() {
            let key = k.wrapping_byte_add(i * 512 * 4);
            self.glue.norm_rope(&self.l, key, self.w(&qw.k_norm), width, 2, 256, 512, 256, c.rope)?;
            let pk = &self.pack;
            pk.ptr(0, key)?; pk.ptr(1, v.wrapping_byte_add(i * 512 * 4))?;
            pk.ptr(2, c.tok.wrapping_byte_add(c.first as usize * KV_TOKEN))?;
            pk.ptr(3, c.stat.wrapping_byte_add(c.first as usize * 4))?;
            self.l.launch(pk, [width, 1, 1])?;
        }
        self.tick("m:norm_rope_pack")?;
        self.launches += 4;
        let Some(slot) = full else { return Ok(()) };
        if width != 1 { return Err("MTP: volle Zelle nur mit einer Zeile".into()); }
        self.mm(&qw.q, x, q, rows)?;
        for (i, c) in spans.iter().enumerate() {
            let f = |p: P, w: usize| p.wrapping_byte_add(i * w * 4);
            self.glue.norm_rope(&self.l, f(q, 512 * z.q as usize), self.w(&qw.q_norm), 1, z.q, 256, 512 * z.q, 512, c.rope)?;
            self.glue.groups_recent(&self.l, f(groups, 512), f(counts, 1), 1, c.first)?;
        }
        let pool = Pool { tokens: tok, status: stat, groups, counts };
        if let Some((cells, region)) = cells {
            let sl: Vec<_> = cells.iter().map(|c| QsaSlot { tok: c.tok, stat: c.stat, keys: None, first: c.first }).collect();
            let (hist, stat, _, firsts) = self.qsa_table(region, &sl)?;
            unsafe { self.xmx.attention_decode_split_batch(&self.l, rows, q, att, hist, firsts, groups, counts, stat)? };
        } else if first as usize >= self.att_split_from {
            unsafe { self.xmx.attention_decode_split(&self.l, first, rows, q, att, pool)? };
        } else {
            unsafe { self.xmx.attention_f32(&self.l, first, rows, q, att, pool)? };
        }
        self.tick("m:attention")?;
        self.mm(&qw.out, att, y, rows)?;
        self.hc_update(rm, rows, Some(false), Some(self.w(&ly.hc_ffn.norm)))?;
        self.mix(&ly.hc_ffn, rm, rows, true)?;
        let combined = self.moe(z.layers, rows)?;
        self.tick("m:moe_rest")?;
        self.hc_update(rm, rows, Some(!combined), Some(self.w(&nx.hc_head_norm)))?;
        self.tick("m:hc_glue")?;
        let s = &self.s;
        let (xn, p, lo, inj, g, hid, lg) = (s.xn.ptr(), s.p.ptr(), s.lo.ptr(), s.inj.ptr(), s.g.ptr(), s.hidden.ptr(), s.out_logits.ptr());
        self.mm(&nx.hc_head_down, xn, p, rows)?;
        self.glue.hc_pre(&self.l, p, lo, inj, rows, z.rank, z.rank)?;
        self.mm(&nx.hc_head_up, lo, g, rows)?;
        self.glue.hc_mix(&self.l, xn, g, hid, rows, z.h)?;
        let (id_d, val_d) = (drafts.wrapping_byte_add(slot * 4), drafts.wrapping_byte_add(32 + slot * 4));
        let (prob_d, part) = (drafts.wrapping_byte_add(96 + slot * 4), drafts.wrapping_byte_add(128));
        if let Some((w, table, n, is_planar)) = &self.mtp.as_ref().unwrap().dhead {
            // Teilmengen-Kopf: Row-Planar Q6_K GEMV (wenn aktiv) über n Zeilen, argmax → Index → Token-ID.
            let (w, table, n, is_planar, out) = (w.ptr(), table.ptr(), *n, *is_planar, &m.catalog.output);
            let idx = drafts.wrapping_byte_add(64 + slot * 4);
            if is_planar {
                self.proj.q6_k_planar_gemv(&self.l, w, hid, lg, rows, n, z.h)?;
            } else {
                match self.row_dense.as_ref().filter(|_| RowDense::supports(out.ty, n, z.h)) {
                    Some(d) => { unsafe { d.mm(&self.l, out.ty, w, hid, lg, self.lut.ptr(), rows, n, z.h)? }; }
                    None => self.proj.mm(&self.l, out.ty, w, hid, lg, rows, n, z.h)?,
                }
            }
            self.tick("lm_head")?;
            unsafe { self.xmx.argmax_f32(&self.l, lg, idx, val_d, rows, n)? };
            for i in 0..rows as usize { self.glue.map_id(&self.l, idx.wrapping_byte_add(i * 4), table, id_d.wrapping_byte_add(i * 4))?; }
            self.mtp_probs(rows, lg, val_d, part, prob_d, n)?;
            self.launches += 3;
        } else if let Some(n) = self.mtp_prefix {
            let out = &m.catalog.output;
            if let Some(pl) = self.planar_w.get(&out.file_offset) {
                self.proj.q6_k_planar_gemv(&self.l, pl.ptr(), hid, lg, rows, n, z.h)?;
            } else {
                match self.row_kernel(out, n, z.h, rows) {
                    Some(d) => { unsafe { d.mm(&self.l, out.ty, self.w(out), hid, lg, self.lut.ptr(), rows, n, z.h)? }; }
                    None => self.proj.mm(&self.l, out.ty, self.w(out), hid, lg, rows, n, z.h)?,
                }
            }
            self.tick("lm_head")?;
            unsafe { self.xmx.argmax_f32(&self.l, lg, id_d, val_d, rows, n)? };
            self.mtp_probs(rows, lg, val_d, part, prob_d, n)?;
            self.launches += 2;
        } else {
            self.mm(&m.catalog.output, hid, lg, rows)?;
            unsafe { self.xmx.argmax_f32(&self.l, lg, id_d, val_d, rows, VOCAB)? };
            self.mtp_probs(rows, lg, val_d, part, prob_d, VOCAB)?;
            self.launches += 1;
        }
        self.tick("m:argmax")?;
        self.launches += 8;
        Ok(())
    }

    /// Wahrscheinlichkeit des Maximums je Zeile, falls gebraucht.
    fn mtp_probs(&mut self, rows: u32, lg: P, val: P, part: P, prob: P, n: u32) -> Result<(), E> {
        if self.mtp_skip_softmax { return Ok(()); }
        for i in 0..rows as usize {
            self.glue.softmax_top(&self.l, lg.wrapping_byte_add(i * n as usize * 4), val.wrapping_byte_add(i * 4), part, prob.wrapping_byte_add(i * 4), n)?;
        }
        self.launches += rows as usize;
        Ok(())
    }

    /// K Entwürfe (1 ≤ K ≤ 7) nach dem bestätigten Token `t` (nächste Eingabe des Hauptmodells): Zelle der letzten
    /// Hauptmodell-Zeile mit `t`, danach Block 40 auf seinem eigenen R mit dem eigenen Entwurf. Ein Host-Sync am Ende.
    /// Liefert (ID, Logit) je Entwurf. Die Zellen ab der zweiten sind vorläufig und werden nach `accept` neu geschrieben.
    pub fn draft(&mut self, t: u32, k: usize) -> Result<Vec<(u32, f32)>, E> {
        if k == 0 || k >= VERIFY_MAX { return Err("draft: K".into()); }
        let ctx = self.ctx_max;
        if let Some((pp, false)) = self.mtp.as_ref().and_then(|m| m.pend) { self.fit_kv(pp + k, false)?; }
        let mt = self.mtp.as_mut().ok_or("draft ohne mtp_enable")?;
        let Some((pp, false)) = mt.pend else { return Err("draft: keine offene Zelle (erst einen Schritt rechnen)".into()) };
        if pp + k > ctx { return Err("draft: Kontext".into()); }
        mt.ids_slot ^= 1;
        if self.z.flash || self.mtp_stop { mt.pend = Some((pp, true)); return self.draft_host(t, pp, k); }
        mt.ids[mt.ids_slot].as_mut_slice()[..4].copy_from_slice(&t.to_le_bytes());
        let (pend_r, ids_d, rm, drafts) = (mt.pend_r.ptr(), mt.ids[mt.ids_slot].ptr as P, mt.rm.ptr(), mt.drafts.ptr());
        mt.pend = Some((pp, true));
        if self.profile.is_some() { self.l.sync()?; self.mark = Some(std::time::Instant::now()); }
        self.mtp_core(pend_r, ids_d, 1, pp as u32, Some(0))?;
        for j in 1..k {
            self.mtp_core(rm, drafts.wrapping_byte_add((j - 1) * 4), 1, (pp + j) as u32, Some(j))?;
        }
        let back = self.mtp.as_ref().unwrap().back.ptr as *mut c_void;
        unsafe { self.l.copy(back, drafts, 128, None)? };
        self.l.sync()?;
        let mt = self.mtp.as_mut().unwrap();
        let b = mt.back.as_slice();
        let w = |i: usize| <[u8; 4]>::try_from(&b[4 * i..4 * i + 4]).unwrap();
        let probs: Vec<f32> = (0..k).map(|j| f32::from_le_bytes(w(24 + j))).collect();
        let out = (0..k).map(|j| (u32::from_le_bytes(w(j)), f32::from_le_bytes(w(8 + j)))).collect();
        mt.probs = probs;
        Ok(out)
    }

    /// Eingabe der nächsten Entwürfe: IDs, bei Flash-Next die Einbettungen aus dem RAM.
    fn draft_input(&mut self, ids: &[u32]) -> Result<(), E> {
        let m = self.m;
        let mt = self.mtp.as_mut().unwrap();
        let to = mt.ids[mt.ids_slot].as_mut_slice();
        if self.z.flash {
            let embd = &m.offload.as_ref().ok_or("draft ohne RAM-Einbettung")?.embd;
            unpack_embedding(&m.catalog.token_embd, embd, ids, to)?;
        } else {
            for (b, id) in to.chunks_exact_mut(4).zip(ids) { b.copy_from_slice(&id.to_le_bytes()); }
        }
        Ok(())
    }

    /// `draft`, bei dem der Host jeden Entwurf zurückliest: Flash-Next braucht das für die Einbettung, Qwen4 mit `mtp_stop`. Er hört
    /// auf, sobald der Kopf unsicher ist (`mtp_min_p`, XeStrata `--spec-min-p`): Der unsichere Entwurf wird nicht mehr geprüft.
    /// Auf der B70 mit Qwen4, bis 6 Entwürfe: 4 bis 15 % schneller, als alle zu rechnen und danach zu kürzen.
    fn draft_host(&mut self, t: u32, pp: usize, k: usize) -> Result<Vec<(u32, f32)>, E> {
        let mt = self.mtp.as_mut().unwrap();
        mt.probs.clear();
        let (pend_r, e, rm, drafts, back) = (mt.pend_r.ptr(), mt.ids[mt.ids_slot].ptr as P, mt.rm.ptr(), mt.drafts.ptr(), mt.back.ptr as *mut c_void);
        if self.profile.is_some() { self.l.sync()?; self.mark = Some(std::time::Instant::now()); }
        // Die letzte `accept`-Zelle liest den Puffer nicht: Flash-Next wartet in `accept`, Qwen4 wechselt je Runde den Puffer.
        let (mut id, mut out) = (t, Vec::new());
        for j in 0..k {
            self.draft_input(&[id])?;
            self.mtp_core(if j == 0 { pend_r } else { rm }, e, 1, (pp + j) as u32, Some(j))?;
            unsafe { self.l.copy(back, drafts, 128, None)? };
            self.l.sync()?;
            let mt = self.mtp.as_mut().unwrap();
            let w = |i: usize| <[u8; 4]>::try_from(&mt.back.as_slice()[4 * i..4 * i + 4]).unwrap();
            let (next, logit, p) = (u32::from_le_bytes(w(j)), f32::from_le_bytes(w(8 + j)), f32::from_le_bytes(w(24 + j)));
            if p < self.mtp_min_p && !(self.mtp_skip_softmax) { break; }
            id = next;
            out.push((next, logit));
            mt.probs.push(p);
        }
        Ok(out)
    }

    /// Was der Entwurfskopf sagt, wenn der Text mit `ids` weitergeht: je Tiefe Token und Logit aller Zeilen des Kopfs, nach
    /// ids[0..=j]. Zum Messen, `draft` nimmt stattdessen den eigenen Vorschlag als nächste Eingabe. Danach wie nach `draft`.
    pub fn draft_along(&mut self, ids: &[u32]) -> Result<Vec<Vec<(u32, f32)>>, E> {
        if ids.is_empty() || ids.len() >= VERIFY_MAX { return Err("draft_along: K".into()); }
        let d = self.d;
        let mt = self.mtp.as_mut().ok_or("draft_along ohne mtp_enable")?;
        let Some((pp, false)) = mt.pend else { return Err("draft_along: keine offene Zelle".into()) };
        let Some((_, table, n, _)) = &mt.dhead else { return Err("draft_along: nur mit Teilmengen-Kopf".into()) };
        if pp + ids.len() > self.ctx_max { return Err("draft_along: Kontext".into()); }
        let (n, table) = (*n as usize, table.ptr());
        mt.ids_slot ^= 1;
        mt.pend = Some((pp, true));
        let (pend_r, e, rm, names, logits) = (mt.pend_r.ptr(), mt.ids[mt.ids_slot].ptr as P, mt.rm.ptr(), host(d, n * 4), host(d, n * 4));
        unsafe { self.l.copy(names.ptr as *mut c_void, table, n * 4, None)? };
        let word = |b: &HostBuf, i: usize| <[u8; 4]>::try_from(&b.as_slice()[4 * i..4 * i + 4]).unwrap();
        let mut out = Vec::new();
        for (j, &id) in ids.iter().enumerate() {
            self.draft_input(&[id])?;
            self.mtp_core(if j == 0 { pend_r } else { rm }, e, 1, (pp + j) as u32, Some(j))?;
            unsafe { self.l.copy(logits.ptr as *mut c_void, self.s.out_logits.ptr(), n * 4, None)? };
            self.l.sync()?;
            out.push((0..n).map(|i| (u32::from_le_bytes(word(&names, i)), f32::from_le_bytes(word(&logits, i)))).collect());
        }
        Ok(out)
    }

    fn ensure_verify(&mut self) {
        if self.vf.is_none() {
            let d = self.d;
            let f = |n: usize| Buf::new(d, n * 4);
            let (vm, z) = (VERIFY_MAX, self.z);
            self.vf = Some(Verify { on: false, first: 0, rows: 0, previous: Vec::new(), ids: Vec::new(),
                alt_gdn: (0..z.gdn()).map(|_| f(z.v as usize * 128 * 128)).collect(), snap: f(z.small()),
                qkvz: (0..z.gdn()).map(|_| f(vm * z.qkvz() as usize)).collect(), packed: (0..z.gdn()).map(|_| f(vm * z.packed() as usize)).collect(),
                iraw: (0..z.qsa()).map(|_| f(vm * 128)).collect(), pn: f(vm * z.s() as usize), out: f(vm * z.inner() as usize),
                top: Vec::new(), logits: Vec::new(), vlog: None });
        }
    }

    /// Touch lazy device buffers before sampling free VRAM for further slots.
    /// Only valid during cold construction, before the first request.
    pub fn prepare_memory(&mut self, verify: bool) -> Result<(), E> {
        if self.pos != 0 || self.verify_open() { return Err("memory preparation requires idle engine".into()); }
        if verify { self.ensure_verify(); }
        let zero = |b: &Buf| unsafe { self.l.zero(b.p.ptr, b.p.size) };
        for s in self.lanes.iter().chain([&self.s]) { for b in [
            &s.hc, &s.xn, &s.xn16, &s.xn8, &s.xsc, &s.x8, &s.x8sc,
            &s.inv, &s.p, &s.lo, &s.inj, &s.g, &s.x, &s.y,
            &s.qkvz, &s.ab, &s.packed, &s.o, &s.o2, &s.q, &s.k,
            &s.v, &s.groups, &s.counts, &s.part, &s.logits, &s.top_ids, &s.top_w,
            &s.shared_w, &s.perm, &s.offset, &s.mid, &s.eo, &s.sg, &s.su,
            &s.so, &s.pe, &s.pk, &s.pv, &s.pq, &s.gated, &s.pn,
            &s.iraw, &s.iq, &s.iscores, &s.itopk, &s.qtab, &s.gtab, &s.out_logits,
            &s.hidden, &s.head,
        ] { zero(b)?; } }
        if let Some(t) = &self.mtp {
            for b in [&t.kv_tokens, &t.kv_status, &t.pend_r, &t.x, &t.rm, &t.rin, &t.vr, &t.drafts] { zero(b)?; }
        }
        if let Some(v) = &self.vf {
            for b in v.alt_gdn.iter().chain(&v.qkvz).chain(&v.packed).chain(&v.iraw)
                .chain([&v.snap, &v.pn, &v.out]) { zero(b)?; }
        }
        self.l.sync()?;
        Ok(())
    }

    /// MTP-Prüfschritt (M2): rechnet `ids` (letztes bestätigtes Token + Entwürfe, höchstens `VERIFY_MAX`) wie einen
    /// Schritt, liefert Top-1 (ID, Logit) **jeder** Zeile und hält den Zustand davor fest. Danach muss `accept(n)`
    /// folgen: Es setzt Position und Zustände so, als wären nur die ersten n Zeilen gerechnet worden.
    pub fn verify(&mut self, ring: &mut PleUring, ids: &[u32]) -> Result<Vec<(u32, f32)>, E> {
        let t = ids.len();
        if t == 0 || t > VERIFY_MAX || t > self.rows_max { return Err("verify: Zeilen".into()); }
        if self.mode != Mode::Decode { return Err("verify nur im Decode-Modus".into()); }
        if self.vf.as_ref().is_some_and(|v| v.on) { return Err("verify: accept fehlt".into()); }
        self.fit_kv(self.pos + t, false)?;
        self.ensure_verify();
        // Zustand vor dem Prüfschritt sichern (Gerät, in Reihenfolge vor dem Schritt).
        let t_snap = std::time::Instant::now();
        if self.profile.is_some() { self.l.sync()?; }
        let t_snap = if self.profile.is_some() { std::time::Instant::now() } else { t_snap };
        {
            let v = self.vf.as_ref().unwrap();
            let cp = |l: &CmdList, dst: &Buf, src: &Buf, n: usize| unsafe { l.copy(dst.ptr() as *mut c_void, src.ptr(), n, None) };
            cp(&self.l, &v.snap, &self.st.small, self.z.small() * 4)?;
        }
        if self.replay { self.l.sync()?; }
        if let Some(p) = &mut self.profile { self.l.sync()?; *p.entry("v:sicherung").or_default() += t_snap.elapsed().as_secs_f64(); }
        let (first, previous) = (self.pos, self.previous.clone());
        {
            let v = self.vf.as_mut().unwrap();
            (v.on, v.first, v.rows, v.previous, v.ids) = (true, first, t, previous, ids.to_vec());
        }
        let r = self.step_next(ring, ids, None, true);
        if r.is_err() {
            // Schritt fehlgeschlagen: Zustand zurück auf vorher.
            self.accept_rows(0)?;
            r?;
        }
        Ok(self.vf.as_ref().unwrap().top.clone())
    }

    /// Softmax-Wahrscheinlichkeit jedes Entwurfs des letzten `draft` (über den benutzten Kopf).
    pub fn draft_probs(&self) -> &[f32] { self.mtp.as_ref().map_or(&[], |t| &t.probs) }

    /// Logits aller Zeilen des letzten `verify` (nur mit `verify_logits`).
    pub fn verify_logits_last(&self) -> &[f32] { self.vf.as_ref().map_or(&[], |v| &v.logits) }

    /// Übernimmt die ersten `n` Zeilen (1 ≤ n ≤ Zeilen) des letzten `verify`. Bei n < Zeilen werden GDN-Zustände,
    /// Faltungen, Indexer-Rest und PLE-Faltung aus dem gesicherten Stand mit den gespeicherten Eingaben der ersten n
    /// Zeilen neu fortgeschrieben (dieselben Kernel wie im Schritt); KV-Einträge dahinter werden später überschrieben.
    pub fn accept(&mut self, n: usize) -> Result<(), E> {
        let t0 = std::time::Instant::now();
        let r = self.accept_inner(n);
        if let Some(p) = &mut self.profile { *p.entry("v:accept").or_default() += t0.elapsed().as_secs_f64(); }
        r
    }

    /// Verwirft den offenen Prüfschritt: Zustand, Position und Tokenhistorie wie vor `verify`. Eine schon vom
    /// `draft` gerechnete MTP-Zelle zum Anker bleibt gültig, wird aber wieder als offen markiert, damit ein neuer
    /// `draft` (z. B. mit anderem Anker nach Abbruch) sie neu schreibt.
    pub fn verify_abort(&mut self) -> Result<(), E> {
        if !self.verify_open() { return Err("abort ohne verify".into()); }
        self.accept_rows(0)?;
        if let Some(t) = &mut self.mtp { if let Some((pp, true)) = t.pend { t.pend = Some((pp, false)); } }
        Ok(())
    }

    /// Ob ein `verify` auf `accept`/`verify_abort` wartet.
    pub fn verify_open(&self) -> bool { self.vf.as_ref().is_some_and(|v| v.on) }

    /// Nach accept wartet der Host nicht: die Arbeit steht in derselben Liste vor dem nächsten Schritt oder Entwurf, die
    /// Host-Puffer, die sie liest (MTP-IDs), wechseln. Mit Aufzeichnung (`replay`, eigene Queue) oder IKARUS_ACCEPT_SYNC=1
    /// doch warten.
    fn accept_sync(&self) -> Result<(), E> {
        if self.replay || (self.z.flash && self.mtp.is_some()) || std::env::var_os("IKARUS_ACCEPT_SYNC").is_some() { self.l.sync()?; }
        Ok(())
    }

    fn accept_inner(&mut self, n: usize) -> Result<(), E> {
        let v = self.vf.as_ref().ok_or("accept ohne verify")?;
        if !v.on { return Err("accept ohne verify".into()); }
        if n == 0 || n > v.rows { return Err("accept: n".into()); }
        if n == v.rows {
            // Volle Annahme: der neue GDN-Zustand liegt in alt_gdn, Puffer tauschen.
            let v = self.vf.as_mut().unwrap();
            std::mem::swap(&mut self.st.gdn, &mut v.alt_gdn);
            v.on = false;
            let (first, ids) = (v.first, v.ids.clone());
            self.pos = first + n;
            let mut prev = std::mem::take(&mut v.previous);
            prev.extend_from_slice(&ids);
            let keep = prev.len().saturating_sub(3);
            prev.drain(..keep);
            self.previous = prev;
            if let Some(t) = &self.mtp { let vr = t.vr.ptr(); self.mtp_feed(vr, &ids, first)?; self.accept_sync()?; }
            return Ok(());
        }
        self.accept_rows(n)
    }

    fn accept_rows(&mut self, n: usize) -> Result<(), E> {
        let v = self.vf.as_ref().unwrap();
        let (first, nn) = (v.first, n as u32);
        let cp = |l: &CmdList, dst: &Buf, src: &Buf, b: usize| unsafe { l.copy(dst.ptr() as *mut c_void, src.ptr(), b, None) };
        // GDN: st.gdn ist dank gdn_io unverändert (Stand vor verify).
        cp(&self.l, &self.st.small, &v.snap, self.z.small() * 4)?;
        if n > 0 {
            let z = self.z;
            for i in 0..z.gdn() {
                let g = self.st.gdn[i].ptr();
                unsafe { self.xmx.gdn_io(&self.l, nn, g, g as P, v.packed[i].ptr(), v.out.ptr())? };
                self.glue.conv_state(&self.l, 1, v.qkvz[i].ptr(), z.qkvz(), self.st.gdn_conv(i), z.conv(), nn)?;
            }
            for i in 0..z.qsa() { self.glue.index_tail(&self.l, v.iraw[i].ptr(), self.st.index_tail(i), first as u32, nn)?; }
            self.glue.conv_state(&self.l, 3, v.pn.ptr(), z.s(), self.st.ple_conv(), z.s(), nn)?;
            if let Some(t) = &self.mtp { let (vr, ids) = (t.vr.ptr(), v.ids[..n].to_vec()); self.mtp_feed(vr, &ids, first)?; }
        }
        self.accept_sync()?;
        let v = self.vf.as_mut().unwrap();
        v.on = false;
        self.pos = first + n;
        let mut prev = v.previous.clone();
        prev.extend_from_slice(&v.ids[..n]);
        let keep = prev.len().saturating_sub(3);
        prev.drain(..keep);
        self.previous = prev;
        Ok(())
    }

    /// HC-Zustand (4 × 2048) der letzten Zeile des letzten Schritts mit `last`, nach Schicht 39 (Eingang `R` des MTP-Blocks).
    /// Synchronisiert das Gerät; nur für Prüfungen (MTP M0b).
    pub fn hc_last_row(&mut self, rows: usize) -> Result<Vec<f32>, E> {
        if rows > self.s.rows { return Err("hc_last_row: Der Speicher dieses Abschnitts ist schon zurückgegeben".into()); }
        let n = self.z.s() as usize * 4;
        if self.probe_host.as_ref().is_none_or(|h| h.size < n) { self.probe_host = Some(host(self.d, n.max(self.rows_max * S as usize * 4))); }
        let hb = self.probe_host.as_ref().unwrap();
        let src = self.s.hc.ptr().wrapping_byte_add((rows - 1) * n);
        unsafe { self.l.copy(hb.ptr as *mut c_void, src, n, None)? };
        self.l.sync()?;
        Ok(hb.as_slice()[..n].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
    }

    /// Sonde: Gerät synchronisieren, `bytes` ab `p` zurücklesen und als Prüfsumme ablegen (nur Fehlersuche).
    fn probe(&mut self, layer: usize, tag: &'static str, p: P, bytes: usize) -> Result<(), E> {
        if self.probe.is_none() { return Ok(()); }
        if self.probe_host.as_ref().is_none_or(|h| h.size < bytes) { self.probe_host = Some(host(self.d, bytes.max(self.rows_max * S as usize * 4))); }
        let hb = self.probe_host.as_ref().unwrap();
        unsafe { self.l.copy(hb.ptr as *mut c_void, p, bytes, None)? };
        self.l.sync()?;
        // Zum Vergleich mit der CPU-Referenz (`flash_reference`): Rohwerte je Schicht anhängen.
        // IKARUS_PROBE_TAG=attention legt nur Werte ab, deren Name so beginnt.
        if let Some(dir) = std::env::var_os("IKARUS_PROBE_DIR").filter(|_| std::env::var("IKARUS_PROBE_TAG").map_or(true, |t| tag.starts_with(&t))) {
            let f = std::path::Path::new(&dir).join(format!("{tag}-{layer}.bin"));
            std::io::Write::write_all(&mut std::fs::File::options().create(true).append(true).open(f)?, &hb.as_slice()[..bytes])?;
        }
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for w in hb.as_slice()[..bytes].as_chunks::<8>().0 { h = (h ^ u64::from_le_bytes(*w)).wrapping_mul(0x0100_0000_01b3).rotate_left(5); }
        let pos = self.pos;
        self.probe.as_mut().unwrap().push((pos, layer, tag, h));
        Ok(())
    }

    /// Messmodus: bisherige Arbeit der Kategorie `cat` zuschreiben.
    fn tick(&mut self, cat: &'static str) -> Result<(), E> {
        if let Some(p) = &mut self.profile {
            self.l.sync()?;
            let now = std::time::Instant::now();
            let dt = self.mark.map_or(0.0, |m| (now - m).as_secs_f64());
            *p.entry(cat).or_default() += dt;
            self.mark = Some(now);
        }
        Ok(())
    }

    fn w(&self, t: &Tensor) -> P { self.m.device_ptr(t).expect("Tensor nicht im VRAM") as P }

    /// Dichte Projektion out[R][n] = W·x.
    fn mm(&mut self, t: &Tensor, x: P, out: P, rows: u32) -> Result<(), E> { self.mm_any(t, x, out, rows, false) }

    /// Dichte Zeilenkernel für `t`, falls sie hier rechnen. Qwen4: nur Decode bis acht Zeilen, der Prefill bleibt gleich. Sie lesen bis
    /// `OVERREAD` Bytes hinter die Matrix, und dort kann eine freigegebene Expertenseite liegen: Dann rechnet diese Matrix wie bisher.
    fn row_kernel(&self, t: &Tensor, n: u32, k: u32, rows: u32) -> Option<&RowDense> {
        // K, V und die Index-Anfrage von Qwen4 rechnet je nach Zeilenzahl auch `bf16_qsa4_gemv` (`qsa4_ok`), bitgleich nur zu `mm_ks`.
        // Der gemeinsame Start spart mehr (0,195 ms bei acht Zeilen) als der Zeilenkernel hier (0,013 ms bei vier).
        if !self.z.flash && t.ty == Ty::BF16 && (n, k) == (512, 2048) { return None; }
        let d = self.row_dense.as_ref().filter(|_| RowDense::supports(t.ty, n, k))?;
        (self.z.flash || rows <= 8 && tail_in_page(self.w(t) as usize + t.bytes as usize)).then_some(d)
    }

    /// Q8_0-Zeilenkernel, falls sie hier rechnen: wie `row_kernel` nur bis acht Zeilen. Die Aufrufer prüfen Decode und Format.
    fn q8_kernel(&self, rows: u32) -> Option<&RowQ8> { self.row_q8.as_ref().filter(|_| rows <= row_q8::ROWS) }

    /// XMX statt Zeilenkernel?
    fn on_xmx(&self, rows: u32) -> bool { self.wide && self.z.flash || rows >= self.xmx_from }

    /// Weg langer Abschnitte: ab `from` Zeilen, bei Prompts immer.
    fn long(&self, rows: u32, from: u32) -> bool { self.wide || rows >= from }

    /// Getrennte HC-Kernel: wenige Zeilen, oder kurze Abschnitte neben dem Decode (`joint_short`, bei Flash-Next immer gesetzt).
    fn split_hc(&self, rows: u32) -> bool { rows < FUSE_ROWS && !self.wide || (self.joint_short && !self.z.flash) }

    /// Fast-Modus ab 64 Zeilen: xn liegt als FP16 im XMX-A-Format vor (ik_hc_update), ohne pack_a. Flash-Next auf seinem XMX-Weg ebenso.
    fn packed(&self, rows: u32) -> bool { self.z.flash && (self.wide || rows >= FUSE_ROWS.max(self.xmx_from)) && self.fp32_steps & 1 == 0 || !self.joint_short && self.mode == Mode::Fast && self.long(rows, 64) && !self.w8_hc_down }
    /// Fast ab 64 Zeilen mit hc_down über per-32 W8A8: xn liegt als INT8 im A-Format vor (ik_hc_update, ohne Packer).
    fn packed8(&self, rows: u32) -> bool { !self.joint_short && self.mode == Mode::Fast && self.long(rows, 64) && self.w8_hc_down && !self.hc8_off }

    /// eo und g als FP16 (Neon #163), Vorgabe für Qwen4: 32K rund 1,5 % schneller, NLL bestanden. `IKARUS_F16_EO_G=0` schaltet ab.
    fn f16_eo_g(&self, rows: u32) -> bool {
        self.f16_eo_g && !self.joint_short && self.mode == Mode::Fast && self.long(rows, FUSE_ROWS)
    }

    /// Flash-Next: Die Kacheln schreiben die Expertenausgaben in FP16 (KL gegen FP32 +0,0008 ± 0,0016). Bit 32 schaltet ab.
    fn pool_eo16(&self, rows: u32) -> bool { self.pool.is_some() && (self.wide || rows >= self.xmx_from.max(FUSE_ROWS)) && self.fp32_steps & 40 == 0 }

    /// `a16`: x ist FP16 im XMX-A-Format (`Xmx::mm_packed_f16`).
    fn mm_any(&mut self, t: &Tensor, x: P, out: P, rows: u32, a16: bool) -> Result<(), E> {
        let (k, n) = (t.dims[0] as u32, t.dims[1] as u32);
        self.launches += 1;
        self.tick("zwischen")?;
        // Decode (unter 64 Zeilen), nur mit IKARUS_DECODE_W8=shexp|all: hc_down (per-32, Gewichte exakt wie Q8_0), hc_up
        // und Shared Expert (per-128, neu quantisiert) über Neons mm_decode_w8 (7bd1d21) statt GGUF-GEMV + split_sum.
        // Never use the small-row kernel for sequence prefill or a per-slot QSA.
        let m8 = self.mode == Mode::Decode && self.proj.independent
            && (4..=8).contains(&rows) && !a16 && match self.decode_m8 {
                DecodeM8::Off => false,
                DecodeM8::Qkv => (n,k) == (12288,2048),
                DecodeM8::HcDown => (n,k) == (260,8192),
                DecodeM8::Large => matches!((n,k), (12288,2048) | (260,8192)),
                DecodeM8::All => true,
            };
        if !m8 && self.mode == Mode::Decode && rows < 64 && !a16 && decode_w8_kind(&t.name, self.decode_w8)
            && let Some(&(w, sc32)) = self.w8.get(&t.file_offset) {
            unsafe { self.xmx.mm_decode_w8(&self.l, w, sc32, x, out, rows)? };
            let kind = if sc32 { "d:hc_down" } else if t.name.contains("shexp") { "d:shexp" } else { "d:hc_up" };
            return self.tick(kind);
        }
        // Flash-Next: hc_up_mix hat x schon in FP16-Kacheln abgelegt.
        let (x, a16) = if self.z.flash && !a16 && self.x_f16_rows == rows && x == self.s.x.ptr() { (self.xmx.flash_x(rows, k)?[0], true) } else { (x, a16) };
        if self.x_fehlt && x == self.s.x.ptr() && !(self.long(rows, 64) && self.x8_rows == rows
            && (self.w8.get(&t.file_offset).is_some_and(|&(_, sc32)| !sc32) || self.x_f16_rows == rows) && k == H) {
            return Err(format!("{}: x liegt nur gepackt vor", t.name).into());
        }
        let w8 = if m8 || (!self.joint_short && self.mode == Mode::Fast && self.long(rows, 64) && !a16) { self.w8.get(&t.file_offset).copied() } else { None };
        if let Some((w, sc32)) = w8 {
            if m8 { self.m8_calls += 1; }
            unsafe {
                if sc32 { self.xmx.mm_w8a8_sc32_layout(&self.l, rows, x, w, out, false, false)? }
                else if x == self.s.x.ptr() && self.x8_rows == rows && w.k == H {
                    self.xmx.mm_w8a8_packed(&self.l, rows, self.s.x8.ptr(), self.s.x8sc.ptr(), w, out, false)?
                } else { self.xmx.mm_w8a8(&self.l, rows, x, w, out, false)? }
            }
        } else if self.z.flash && (a16 || self.on_xmx(rows) && self.fp32_steps & 1 == 0) {
            let p = Product { ty: t.ty, w: self.w(t), x, out, n, k };
            // Mehrere Produkte lesen dasselbe x: Es wird nur einmal gepackt.
            let held = x == self.s.x.ptr() && self.x16_rows == rows;
            unsafe { self.xmx.product(&self.l, rows, p, if a16 { Input::Packed } else if held { Input::Held } else { Input::Plain })? };
            if !a16 { self.x16_rows = if x == self.s.x.ptr() { rows } else { 0 }; }
        } else if a16 {
            // Qwen4 mit IKARUS_W8=0: hc_update packt xn16 ins OpenCL-XMX-A-Format (nicht FlashGemm::product).
            let w = self.w(t);
            for at in (0..rows).step_by(PART_ROWS as usize) {
                let (r, at) = ((rows - at).min(PART_ROWS), at as usize);
                let out = out.wrapping_byte_add(at * n as usize * 4);
                let x = x.wrapping_byte_add(at * k as usize * 2);
                unsafe { self.xmx.mm_packed_f16(&self.l, r, Product { ty: t.ty, w, x, out, n, k })? };
            }
        } else if let Some(d) = self.row_kernel(t, n, k, rows).filter(|_| self.fp32_steps & 16 == 0 && (self.z.flash || self.mode == Mode::Decode)) {
            self.launches += unsafe { d.mm(&self.l, t.ty, self.w(t), x, out, self.lut.ptr(), rows, n, k)? } - 1;
        } else { match self.mode {
            Mode::Exact | Mode::Decode => {
                // Wenige Zeilen: so viele K-Teile, dass ~256 Workgroups arbeiten (Teile × n ≤ 16·2048).
                let wgs = n.div_ceil(8);
                let blk = t.ty.block().0 as u32;
                let split = if self.proj.splits(t.ty) && (rows as usize) <= SPLIT_ROWS && wgs < 256 {
                    (256 / wgs).clamp(1, 16).min((16 * 2048) / n).min(k / blk.max(16)).max(1)
                } else { 1 };
                let (p2_q4k, p2_q5k, p2_iq4xs) = if self.mode == Mode::Decode {
                    (self.p2_q4k, self.p2_q5k, self.p2_iq4xs)
                } else { (false, false, false) };
                if self.mode == Mode::Decode && split == 1 && rows <= 8 && k.is_multiple_of(2048) {
                    if let Some(pl) = self.planar_w.get(&t.file_offset) {
                        self.proj.q6_k_planar_gemv(&self.l, pl.ptr(), x, out, rows, n, k)?;
                        return self.tick(if n == VOCAB { "lm_head" } else { "d:planar" });
                    }
                }
                if split > 1 {
                    let use_ks = self.p1_gemv && self.mode == Mode::Decode && split <= 16 && match t.ty {
                        Ty::Q8_0 => k.is_multiple_of(32),
                        Ty::F32 | Ty::BF16 => true,
                        _ => false,
                    };
                    if use_ks {
                        self.proj.mm_ks(&self.l, t.ty, self.w(t), x, out, rows, n, k, split)?;
                    } else {
                        let part = self.s.part.ptr();
                        self.proj.mm_split_p2(&self.l, t.ty, self.w(t), x, part, rows, n, k, split, p2_q4k, p2_q5k, p2_iq4xs)?;
                        self.glue.split_sum(&self.l, part, out, split, rows * n)?;
                        self.launches += 1;
                    }
                } else {
                    self.proj.mm_split_p2(&self.l, t.ty, self.w(t), x, out, rows, n, k, 1, p2_q4k, p2_q5k, p2_iq4xs)?;
                }
            }
            Mode::Fast if x == self.s.x.ptr() && self.x_f16_rows == rows && self.x8_rows == rows && k == H =>
                unsafe { self.xmx.mm_packed_f16(&self.l, rows, Product { ty: t.ty, w: self.w(t), x: self.s.x16.ptr(), out, n, k })? },
            Mode::Fast => unsafe { self.xmx.mm_layout(&self.l, Path::F16, rows, Product { ty: t.ty, w: self.w(t), x, out, n, k }, false)? },
        } }
        let kind: &'static str = match t.name.rsplit('.').nth(1).unwrap_or("") {
            _ if self.z.flash && !["ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"].iter().any(|s| t.name.contains(s)) => match (n, k) { (10240, _) => "d:n10240", (_, 10240) => "d:k10240", (_, 2560) if n > 4096 => "d:qkvz", _ => match t.name.rsplit('.').nth(1).unwrap_or("") { "ssm_out" => "d:ssm_out", "ffn_gate_inp" => "d:router", "ssm_beta_alpha" => "d:beta_alpha", "attn_output" | "attn_q" | "attn_k" | "attn_v" => "d:attn", _ => "d:klein" } },
            "attn_qkv_gate" => "d:qkv_gate", "ssm_out" => "d:ssm_out", "attn_q" => "d:attn_q", "attn_output" => "d:attn_out",
            "attn_k" | "attn_v" => "d:attn_kv", "ssm_beta_alpha" => "d:beta_alpha",
            "hc_attn_down_inject" | "hc_ffn_down_inject" => "d:hc_down", "hc_attn_up" | "hc_ffn_up" => "d:hc_up",
            "ffn_gate_shexp" | "ffn_up_shexp" | "ffn_down_shexp" => "d:shexp", "ffn_gate_inp" => "d:router",
            "ple_key" | "ple_value" => "d:ple", _ => if n == VOCAB { "lm_head" } else { "d:sonst" },
        };
        self.tick(kind)
    }

    /// HC-Schritt über hc: Scatter (mit Combine) und/oder Norm für den nächsten Mix (`nw`).
    fn hc_update(&mut self, hc: P, rows: u32, scatter: Option<bool>, nw: Option<P>) -> Result<(), E> {
        let atomic_y = std::mem::take(&mut self.atomic_y_ready);
        let s = &self.s;
        let null = std::ptr::null();
        let (y, eo, tw, sw) = match scatter {
            Some(true) if atomic_y => (s.so.ptr(), s.y.ptr(), null, s.shared_w.ptr()),
            Some(true) => (s.so.ptr(), s.eo.ptr(), s.top_w.ptr(), s.shared_w.ptr()),
            _ => (s.y.ptr(), null, null, null),
        };
        if self.split_hc(rows) {
            // Wenige Zeilen (Decode): eine Workgroup je Zeile wäre zu schmal, getrennte Kernel über mehr Gruppen.
            if let Some(c) = scatter {
                if c { self.glue.moe_combine(&self.l, eo, tw, s.so.ptr(), sw, s.y.ptr(), rows, self.z.h)?; }
                self.launches += c as usize;
                if let (Some(nw), true) = (nw, self.hc_norm_fuse) {
                    // Scatter + Norm in einem Start (bitgleich, D3).
                    self.glue.hc_scatter_norm(&self.l, hc, s.y.ptr(), s.inj.ptr(), nw, s.xn.ptr(), rows)?;
                    self.launches += 1;
                    return Ok(());
                }
                self.glue.hc_scatter(&self.l, hc, s.y.ptr(), s.inj.ptr(), rows, self.z.h)?;
                self.launches += 1;
            }
            if let Some(nw) = nw {
                self.glue.rmsnorm(&self.l, hc, nw, s.xn.ptr(), rows, 4, self.z.h, self.z.s(), self.z.h, self.z.h)?;
                self.launches += 1;
            }
            return Ok(());
        }
        let eo16 = !atomic_y && scatter == Some(true) && (self.f16_eo_g(rows) || self.pool_eo16(rows));
        let flags = scatter.map_or(0, |c| 1 | if c && !atomic_y { 2 } else { 0 }) | if nw.is_some() { 4 } else { 0 } | if eo16 { 8 } else { 0 } | if atomic_y && scatter == Some(true) { 16 } else { 0 } | match self.hc_fmt_live { 1 => 32, 2 => 64, _ => 0 }
            | match self.hc_defer { Some(false) => 128, Some(true) => 256, None => 0 };
        let (xn, xn16, a8, asc) = if self.packed(rows) { (null, s.xn16.ptr(), null, null) }
            else if self.packed8(rows) && nw.is_some() { (null, if self.hc_mix_f16 { s.xn16.ptr() } else { null }, s.xn8.ptr(), s.xsc.ptr()) }
            else if self.hc_fmt_live != 0 { (null, null, null, null) }
            else { (s.xn.ptr(), null, null, null) };
        if self.z.flash && self.packed(rows) {
            unsafe { self.xmx.hc_step(&self.l, [hc, y, s.inj.ptr(), eo, tw, sw, nw.unwrap_or(null), xn16, s.inv.ptr(), s.y.ptr(), s.inj0.ptr()], flags, rows)? };
            self.launches += 1;
            return self.tick(if scatter == Some(true) { "z:hc_ffn" } else { "z:hc_attn" });
        }
        self.glue.hc_update(&self.l, hc, y, s.inj.ptr(), eo, tw, sw, nw.unwrap_or(null), xn, xn16,
            s.inv.ptr(), flags, rows, a8, asc, s.y.ptr(), s.inj0.ptr())?;
        self.launches += 1;
        self.tick(match scatter { Some(true) => "z:hc_ffn", _ => "z:hc_attn" })?;
        Ok(())
    }

    /// Läuft hc_up samt Mix in einem Start (`Xmx::hc_up_mix_w8a8`)?
    fn fused_up_mix(&self, hc_part: &Hc, rows: u32) -> bool {
        self.hc_up_mix && self.mode == Mode::Fast && self.long(rows, ikarus_prefill::FAST_PROFILE_FROM)
            && self.w8.get(&hc_part.up.file_offset).is_some_and(|&(w, sc32)| !sc32 && w.n == 8192 && w.k == 256)
    }

    /// HC vor Mischer/FFN (forward.rs `mix`): hc [R][8192] → x [R][2048], inj [R][4].
    /// `normed`: xn/inv hat der vorige HC-Schritt schon geschrieben.
    fn mix(&mut self, hc_part: &Hc, hc: P, rows: u32, normed: bool) -> Result<(), E> {
        let nw = self.w(&hc_part.norm);
        let (h, rank) = (self.z.h, self.z.rank);
        self.x_fehlt = false;
        self.x_f16_rows = 0; // nur hc_up_mix schreibt die Kacheln, jeder andere Weg macht sie ungültig
        if !normed { self.hc_update(hc, rows, None, Some(nw))?; }
        let s = &self.s;
        let (xn, p, lo, inj, g, x, inv) = (s.xn.ptr(), s.p.ptr(), s.lo.ptr(), s.inj.ptr(), s.g.ptr(), s.x.ptr(), s.inv.ptr());
        let fused_hc_down = self.p1_hc_fuse && self.mode == Mode::Decode
            && !self.packed(rows) && !self.packed8(rows)
            && (rows as usize) <= SPLIT_ROWS
            && hc_part.down_inject.ty == Ty::Q8_0
            && self.decode_w8 == DecodeW8::Off
            && self.decode_m8 == DecodeM8::Off;
        if fused_hc_down {
            self.launches += 1;
            self.tick("zwischen")?;
            self.proj.q8_0_hc_down_pre_ks(&self.l, self.w(&hc_part.down_inject), xn, lo, inj, rows, rank + 4, rank, 4 * h, 7)?;
            self.tick("d:hc_down")?;
        } else {
            if self.packed(rows) {
                let xn16 = self.s.xn16.ptr();
                self.mm_any(&hc_part.down_inject, xn16, p, rows, true)?;
                self.glue.hc_pre(&self.l, p, lo, inj, rows, rank + 4, rank)?;
            } else if self.packed8(rows) {
                let (w, _) = self.w8[&hc_part.down_inject.file_offset];
                let (a8, asc) = (self.s.xn8.ptr(), self.s.xsc.ptr());
                self.launches += 1;
                self.tick("zwischen")?;
                if self.hc_down_pre && rows > 8 && w.n == 260 {
                    unsafe { self.xmx.hc_down_pre_sc32_packed(&self.l, rows, a8, asc, w, lo, inj)? };
                    self.tick("d:hc_down")?;
                } else {
                    unsafe { self.xmx.mm_w8a8_sc32_packed_layout(&self.l, rows, a8, asc, w, p, false, false)? };
                    self.tick("d:hc_down")?;
                    self.glue.hc_pre(&self.l, p, lo, inj, rows, rank + 4, rank)?;
                }
            } else {
                self.mm(&hc_part.down_inject, xn, p, rows)?;
                self.glue.hc_pre(&self.l, p, lo, inj, rows, rank + 4, rank)?;
            }
        }
        if self.fused_up_mix(hc_part, rows) {
            let (w, _) = self.w8[&hc_part.up.file_offset];
            let a8 = !self.x8_off && !self.w8.is_empty();
            let (p8, s8) = if a8 { (self.s.x8.ptr(), self.s.x8sc.ptr()) } else { (std::ptr::null(), std::ptr::null()) };
            let p16 = if self.x16_direkt && rows <= 4096 { self.s.x16.ptr() } else { std::ptr::null() };
            // Vor dem Mischer lesen alle Produkte x aus den gepackten Fassungen, der FP32-Schreibgang entfällt.
            self.x_fehlt = a8 && (self.mix_skip_x || self.mix_vor_mischer && !p16.is_null() && self.probe.is_none());
            let x_dst = if self.x_fehlt { std::ptr::null() } else { x };
            self.launches += 1;
            self.tick("zwischen")?;
            let (src, scale, fmt) = if self.hc_mix_i8 && self.packed8(rows) { (self.s.xn8.ptr(), self.s.xsc.ptr(), 3) }
                else if self.hc_mix_f16 && self.packed8(rows) { (self.s.xn16.ptr(), inv, 4) } else { (hc, inv, self.hc_fmt_live) };
            unsafe { self.xmx.hc_up_mix_w8a8(&self.l, rows, lo, w, src, nw, scale, x_dst, p8, s8, p16, fmt)? };
            self.tick("d:hc_up")?;
            self.x8_rows = if a8 { rows } else { 0 };
            self.x_f16_rows = if p16.is_null() { 0 } else { rows };
            self.launches += 1;
            return Ok(());
        }
        if self.f16_eo_g(rows) {
            // g als FP16 direkt aus dem W8A8-ESIMD-Epilog (oder Fallback mm_out_f16);
            // `hc` bleibt voll in FP32, `x8`/`x8sc` bleiben für nachfolgende W8-Projektionen aktiv.
            self.launches += 1;
            self.tick("zwischen")?;
            if let Some(&(w, _)) = self.w8.get(&hc_part.up.file_offset) {
                unsafe { self.xmx.mm_w8a8(&self.l, rows, lo, w, g, true)? };
            } else {
                let (k, n) = (hc_part.up.dims[0] as u32, hc_part.up.dims[1] as u32);
                let (ty, w) = (hc_part.up.ty, self.w(&hc_part.up));
                unsafe { self.xmx.mm_out_f16(&self.l, rows, Product { ty, w, x: lo, out: g, n, k })? };
            }
            self.tick("d:hc_up")?;
            self.x8_rows = 0;
            let a8 = !self.joint_short && self.mode == Mode::Fast && self.long(rows, 64) && !self.x8_off && !self.w8.is_empty();
            let (p8, s8) = if a8 { (self.s.x8.ptr(), self.s.x8sc.ptr()) } else { (std::ptr::null(), std::ptr::null()) };
            self.glue.hc_mix_inv8(&self.l, hc, nw, inv, g, x, rows, true, p8, s8)?;
            if a8 { self.x8_rows = rows; }
        } else if self.p1_hc_fuse && self.mode == Mode::Decode
            && (self.joint_short || rows < FUSE_ROWS)
            && hc_part.up.ty == Ty::Q8_0
            && self.decode_w8 == DecodeW8::Off
            && self.decode_m8 == DecodeM8::Off
        {
            self.launches += 1;
            self.tick("zwischen")?;
            match self.q8_kernel(rows) {
                Some(q) => unsafe { q.hc_up(&self.l, self.w(&hc_part.up), lo, xn, x, rows)? },
                None => self.proj.q8_0_hc_up_mix(&self.l, self.w(&hc_part.up), lo, xn, x, rows, h)?,
            }
            self.tick("d:hc_up")?;
            self.x8_rows = 0;
        } else if self.packed(rows) && self.z.flash {
            self.launches += 1;
            self.tick("zwischen")?;
            let up = Product { ty: hc_part.up.ty, w: self.w(&hc_part.up), x: lo, out: g, n: 4 * h, k: rank };
            let [xa, xr] = self.xmx.flash_x(rows, h)?;
            // Vor dem Mischer lesen nur Produkte x, danach auch der Router (FP32) und die Experten (zeilenweise).
            self.x_fehlt = self.mix_vor_mischer && self.probe.is_none();
            let to = if self.x_fehlt { [std::ptr::null(), xa, std::ptr::null()] } else { [x, xa, xr] };
            unsafe { self.xmx.hc_up_mix(&self.l, rows, lo, up, self.s.xn16.ptr(), to)? };
            self.tick("d:hc_up_mix")?;
            self.x_f16_rows = rows;
        } else {
            self.mm(&hc_part.up, lo, g, rows)?;
            self.x8_rows = 0;
            if self.split_hc(rows) { self.glue.hc_mix(&self.l, xn, g, x, rows, h)?; } else {
                // Fast ab 64 Zeilen: x zusätzlich als INT8-A für die W8-Projektionen (qkv_gate, attn_q, shexp gate/up).
                let a8 = !self.joint_short && self.mode == Mode::Fast && self.long(rows, 64) && !self.x8_off && !self.w8.is_empty();
                let (p8, s8) = if a8 { (self.s.x8.ptr(), self.s.x8sc.ptr()) } else { (std::ptr::null(), std::ptr::null()) };
                self.glue.hc_mix_inv8(&self.l, hc, nw, inv, g, x, rows, false, p8, s8)?;
                self.tick("z:hc_mix")?;
                if a8 { self.x8_rows = rows; }
            }
        }
        self.x16_rows = 0;
        self.launches += 2;
        Ok(())
    }

    fn gdn(&mut self, layer: usize, slot: usize, rows: u32, spans: &[Span]) -> Result<(), E> {
        let m = self.m;
        let Mixer::Gdn(gw) = &m.catalog.layers[layer].mixer else { unreachable!() };
        let s = &self.s;
        let z = self.z;
        // Gate: hinter q/k/v in derselben Zeile, bei getrennten Tensoren in einem eigenen Bereich mit eigenem Typ.
        let gate = s.qkvz.ptr().wrapping_byte_add(self.s.rows * z.conv() as usize * 4);
        let (x, mut qkvz, ab, mut packed, o, o2, y) = (s.x.ptr(), s.qkvz.ptr(), s.ab.ptr(), s.packed.ptr(), s.o.ptr(), s.o2.ptr(), s.y.ptr());
        if let Some(v) = self.vf.as_ref().filter(|v| v.on) { (qkvz, packed) = (v.qkvz[slot].ptr(), v.packed[slot].ptr()); }
        // FP16 nur, wenn beide Leser (Vorbereitung und Gate) den Puffer als FP16 annehmen.
        let q16 = self.f16_qkv && !self.joint_short && self.mode == Mode::Fast && self.long(rows, ikarus_prefill::FAST_PROFILE_FROM) && self.gdn_prefill_fuse
            && self.norm_gate_i8 && gw.gate.is_none() && spans.len() == 1 && self.probe.is_none() && !self.vf.as_ref().is_some_and(|v| v.on)
            && matches!(self.w8.get(&gw.out.file_offset), Some((_, false))) && self.x8_rows == rows;
        match self.w8.get(&gw.qkv_gate.file_offset).copied() {
            Some((w, false)) if q16 && w.k == H => {
                self.launches += 1;
                self.tick("zwischen")?;
                unsafe { self.xmx.mm_w8a8_packed(&self.l, rows, self.s.x8.ptr(), self.s.x8sc.ptr(), w, qkvz, true)? };
                self.tick("d:qkv_gate")?;
            }
            _ if q16 => return Err("IKARUS_F16_QKV: qkv_gate liegt nicht als W8A8 vor".into()),
            _ => self.mm(&gw.qkv_gate, x, qkvz, rows)?,
        }
        let (gate, gate_row) = match &gw.gate {
            Some(t) => { self.mm(t, x, gate, rows)?; (gate, z.inner()) }
            None => (qkvz.wrapping_byte_add(z.conv() as usize * if q16 { 2 } else { 4 }), z.qkvz()),
        };
        self.mm(&gw.beta_alpha, x, ab, rows)?;
        let (conv, a, dt, bf16) = (self.w(&gw.conv1d), self.w(&gw.a), self.w(&gw.dt_bias), gw.conv1d.ty == Ty::BF16);
        for s in spans {
            let (cv, q, ab, p) = (s.st.gdn(slot).1, s.at(qkvz, z.qkvz()), s.at(ab, 2 * z.v), s.at(packed, z.packed()));
            if (self.joint_short && !self.z.flash) || s.rows < FUSE_ROWS {
                // Decode und kleine Abschnitte: Neons fusionierter Kernel (Faltung + Zustand + Vorbereitung, 2387188), bitgleich.
                unsafe { self.xmx.gdn_decode_prep(&self.l, q, cv, conv, bf16, ab, a, dt, p, s.rows)? };
                self.launches -= 2;
            } else if self.gdn_prefill_fuse {
                // Neon-2: Fusionierte Prefill-GDN-Vorbereitung (Conv4+SiLU + L2-Norm + beta/decay in 1 Start, 0 DRAM-Roundtrip).
                self.glue.gdn_prefill_prep(&self.l, q, cv, conv, bf16, ab, a, dt, p, s.rows, q16, (z.conv(), z.qkvz()))?;
                self.launches -= 1;
            } else {
                self.glue.conv4_silu(&self.l, 1, q, z.qkvz(), cv, conv, bf16, p, z.packed(), std::ptr::null(), false, z.conv(), s.rows)?;
                self.tick("z:conv")?;
                self.glue.gdn_prep(&self.l, p, ab, a, dt, s.rows)?;
                self.tick("z:gdn_prep")?;
            }
            self.launches += 3;
        }
        let st = spans[0].st.gdn(slot).0;
        self.tick("zwischen")?;
        // Ein langer Abschnitt allein: Norm, Gate und INT8-Packen gleich im Scan, `o` entfällt.
        if spans.len() == 1 && self.mode == Mode::Fast && !self.joint_short && self.norm_gate_i8 && !q16 && self.xmx.has_gdn_norm(rows)
            && self.probe.is_none() && !self.vf.as_ref().is_some_and(|v| v.on)
            && let Some(&(w, false)) = self.w8.get(&gw.out.file_offset)
        {
            self.x16_rows = 0;
            let (a8, asc) = unsafe { self.xmx.gdn_norm(&self.l, rows, st, packed, self.w(&gw.norm), gate, gate_row)? };
            self.tick("gdn_rekurrenz")?;
            unsafe { self.xmx.mm_w8a8_packed(&self.l, rows, a8, asc, w, y, false)? };
            self.tick("d:ssm_out")?;
            self.launches += 1;
            return Ok(());
        }
        if let Some(v) = self.vf.as_ref().filter(|v| v.on) {
            // Prüfschritt: alter Zustand bleibt, neuer nach alt_gdn (Neon gdn_io, bitgleich).
            unsafe { self.xmx.gdn_io(&self.l, rows, st, v.alt_gdn[slot].ptr() as P, packed, o)? };
        } else {
            if self.probe.is_some() {
                // Dieselbe Eingabe und derselbe Zustand über den FP32-Kernel, als Vergleich für die XMX-Fassung.
                let copy = Buf::new(self.d, self.st.gdn[slot].p.size);
                let out = Buf::new(self.d, rows as usize * z.inner() as usize * 4); // o2 teilt sich den Platz mit packed
                unsafe {
                    self.l.copy(copy.ptr() as *mut c_void, st, self.st.gdn[slot].p.size, None)?;
                    self.xmx.gdn(&self.l, false, rows, copy.ptr(), packed, out.ptr())?;
                }
                self.probe(layer, "gdn_f32", out.ptr(), rows as usize * z.inner() as usize * 4)?;
                self.probe(layer, "gdnst_f32", copy.ptr(), copy.p.size)?;
            }
            self.x16_rows = 0; // der Scan benutzt denselben Puffer
            let scan = self.mode == Mode::Fast || self.on_xmx(rows) && self.fp32_steps & 2 == 0;
            for s in spans { unsafe { self.xmx.gdn(&self.l, scan, s.rows, s.st.gdn(slot).0, s.at(packed, z.packed()), s.at(o, z.inner()))? }; }
        }
        self.tick("gdn_rekurrenz")?;
        if self.probe.is_some() {
            self.probe(layer, "gdn", o, rows as usize * z.inner() as usize * 4)?;
            self.probe(layer, "gdnst", st, self.st.gdn[slot].p.size)?;
        }
        if self.norm_gate_i8 && !self.joint_short && self.mode == Mode::Fast && self.long(rows, 64)
            && let Some(&(w, false)) = self.w8.get(&gw.out.file_offset)
        {
            // Neon-2: 0-ULP Inline-Pack fuer ssm_out (K=4096, sc=128) direkt in Xmx-Scratch (ohne o2-Roundtrip + pack_dense_a_w8a8).
            let (a8, asc) = self.xmx.dense_a_scratch();
            self.glue.norm_gate_i8(&self.l, o, self.w(&gw.norm), gate, a8, asc, rows, z.v, z.inner(), gate_row, q16)?;
            self.launches += 1;
            self.tick("zwischen")?;
            unsafe { self.xmx.mm_w8a8_packed(&self.l, rows, a8, asc, w, y, false)? };
            self.tick("d:ssm_out")?;
        } else if self.packed(rows) && z.flash && self.probe.is_none() {
            self.glue.norm_gate_a16(&self.l, o, self.w(&gw.norm), gate, o2, rows, z.v, z.inner(), gate_row)?;
            self.tick("z:norm_gate")?;
            self.mm_any(&gw.out, o2, y, rows, true)?;
        } else {
            self.glue.norm_gate(&self.l, o, self.w(&gw.norm), gate, o2, rows, z.v, 128, z.inner(), gate_row)?;
            self.tick("z:norm_gate")?;
            self.mm(&gw.out, o2, y, rows)?;
        }
        self.launches += 1;
        Ok(())
    }

    /// Gemeinsame Zeilen mehrerer Slots: Ausgang des Gates und Zeilenabstand. Bei getrennten Tensoren (Flash-Next) rechnet es
    /// hier in den Bereich hinter q/k/v, sonst steht es schon in derselben Zeile von `qkvz`.
    fn gate_rows(&mut self, gw: &ikarus_loader::catalog::Gdn, x: P, qkvz: P, rows: u32) -> Result<(P, u32), E> {
        let z = self.z;
        let Some(t) = &gw.gate else { return Ok((qkvz.wrapping_byte_add(z.conv() as usize * 4), z.qkvz())) };
        let gate = self.s.qkvz.ptr().wrapping_byte_add(self.s.rows * z.conv() as usize * 4);
        self.mm(t, x, gate, rows)?;
        Ok((gate, z.inner()))
    }
    /// Flash-Next: Einbettungen der Zeilen aus dem RAM in den Host-Puffer. Er gehört bis zum nächsten Warten dem Gerät.
    fn unpack_rows(&mut self, ids: &[u32]) -> Result<(), E> {
        let (Some(p), Some(o)) = (&mut self.pool, &self.m.offload) else { return Ok(()) };
        unpack_embedding(&self.m.catalog.token_embd, &o.embd, ids, p.embd.as_mut_slice())
    }
    /// Einbettung der Zeilen aus `s.ids` oder, nach `unpack_rows`, aus dem Host-Puffer.
    fn embed_rows(&self, hc: P, rows: u32) -> Result<(), E> {
        match &self.pool {
            Some(p) => self.glue.embed_f32(&self.l, p.embd.ptr as P, hc, rows, self.z.h),
            None => self.glue.embed_bf16(&self.l, self.w(&self.m.catalog.token_embd), self.s.ids.ptr as P, hc, rows, self.z.h),
        }
    }
    /// Eingang von Block 40 für die Zeilen des letzten gemeinsamen Schritts und Bytes je Zeile: Token-IDs oder Einbettungen.
    fn mtp_ids(&self) -> (P, usize) {
        self.pool.as_ref().map_or((self.s.ids.ptr as P, 4), |p| (p.embd.ptr as P, self.z.h as usize * 4))
    }

    /// Attention-Schicht: Projektionen für alle Zeilen, dazwischen je Abschnitt, was an der Folge hängt. `store`: nur KV und Index.
    fn qsa(&mut self, layer: usize, slot: usize, rows: u32, spans: &[Span], store: bool) -> Result<(), E> {
        // Der Indexer braucht idx.q erst ab 512 Gruppen.
        self.qsa_proj(layer, slot, rows, !store && spans.iter().any(Span::indexed), !store)?;
        for s in spans { self.qsa_span(layer, slot, s, store)?; }
        if store { Ok(()) } else { self.qsa_out(layer, rows) }
    }

    /// Projektionen einer QSA-Schicht für `n` Zeilen (je Zeile bitgleich zu einer allein), ohne `q` nur Schlüssel und Werte,
    /// ohne `index` keine Anfrage an den Indexer. Danach je Folge `qsa_span` oder die gemeinsamen Starts, am Ende `qsa_out`.
    pub(crate) fn qsa_proj(&mut self, layer: usize, slot: usize, n: u32, index: bool, query: bool) -> Result<(), E> {
        let Mixer::Qsa(qw) = &self.m.catalog.layers[layer].mixer else { unreachable!() };
        let idx = &qw.indexer;
        let s = &self.s;
        let (x, q, k, v, iraw, iq) = (s.x.ptr(), s.q.ptr(), s.k.ptr(), s.v.ptr(), self.iraw(slot), s.iq.ptr());
        if index && self.qsa4_ok(qw, n) {
            self.proj.bf16_qsa4_gemv(&self.l, self.w(&idx.k_proj), self.w(&qw.k), self.w(&qw.v), self.w(&idx.q_proj),
                x, iraw, k, v, iq, n)?;
            self.launches += 1;
        } else {
            self.mm(&idx.k_proj, x, iraw, n)?;
            self.mm(&qw.k, x, k, n)?;
            self.mm(&qw.v, x, v, n)?;
            if index { self.mm(&idx.q_proj, x, iq, n)?; }
        }
        if query { self.mm(&qw.q, x, q, n)?; }
        Ok(())
    }
    /// Rohe Indexschlüssel der Zeilen. Der Prüfschritt hebt sie je Schicht auf.
    fn iraw(&self, slot: usize) -> P { self.vf.as_ref().filter(|v| v.on).map_or(self.s.iraw.ptr(), |v| v.iraw[slot].ptr()) }

    /// Gemeinsamer Start für idx.k, K, V und idx.q. Nur wo `mm_any` dieselben Teilungen (16/4/4/4) über `mm_ks` rechnet,
    /// also höchstens `SPLIT_ROWS` Zeilen. Für 2..4 Zeilen hat der Kernel keine schmale Fassung und bliebe langsamer.
    fn qsa4_ok(&self, qw: &ikarus_loader::catalog::Qsa, rows: u32) -> bool {
        let idx = &qw.indexer;
        self.w6_qsa4 && self.p1_gemv && self.mode == Mode::Decode && matches!(self.decode_m8, DecodeM8::Off)
            && self.decode_w8 == DecodeW8::Off
            && rows as usize <= SPLIT_ROWS && !(2..=4).contains(&rows)
            && [(&idx.k_proj, 128), (&qw.k, 512), (&qw.v, 512), (&idx.q_proj, 512)].iter()
                .all(|(t, n)| t.ty == Ty::BF16 && t.dims == [2048, *n])
    }

    /// Ausgangsprojektion der QSA-Schicht für alle `n` Zeilen.
    pub(crate) fn qsa_out(&mut self, layer: usize, n: u32) -> Result<(), E> {
        let Mixer::Qsa(qw) = &self.m.catalog.layers[layer].mixer else { unreachable!() };
        let (att, y) = (self.s.o.ptr(), self.s.y.ptr());
        self.mm(&qw.out, att, y, n)?;
        Ok(())
    }

    /// Gemeinsame QSA-Starts sind möglich: Decode-Modus und Split-Attention für alle Positionen (sonst `qsa_span`).
    pub(crate) fn qsa_slots_ok(&self, firsts: impl Iterator<Item = usize>, n: usize) -> bool {
        self.mode == Mode::Decode && n <= 64 && !std::env::var("IKARUS_QSA_SLOTS").is_ok_and(|v| v == "0")
            && firsts.into_iter().all(|f| f >= self.att_split_from)
    }

    /// Batched QSA-Prep + Finish über die vorab hochgeladene `qtab` (je Schicht `QTAB` B).
    /// Ersetzt ~40–56 serielle Einzelstarts pro QSA-Schicht durch 5–6 Batch-Starts (0 ULP bitgleich).
    pub(crate) fn qsa_slots_batch_all(&mut self, layer: usize, qs: usize, n: usize, max_stride: Option<u32>) -> Result<(), E> {
        let m = self.m;
        let Mixer::Qsa(qw) = &m.catalog.layers[layer].mixer else { unreachable!() };
        let idx = &qw.indexer;
        let s = &self.s;
        let r = n as u32;
        let (iraw, iq, q, k, v, att, groups, counts, iscores, itopk) = (
            s.iraw.ptr(), s.iq.ptr(), s.q.ptr(), s.k.ptr(), s.v.ptr(),
            s.o.ptr(), s.groups.ptr(), s.counts.ptr(), s.iscores.ptr(), s.itopk.ptr(),
        );
        let tab = s.qtab.ptr().wrapping_byte_add(qs * QTAB);
        let hist = tab;
        let stat = tab.wrapping_byte_add(512);
        let keys = tab.wrapping_byte_add(1024);
        let firsts = tab.wrapping_byte_add(1536);
        let (ropes, starts) = (tab.wrapping_byte_add(1792), tab.wrapping_byte_add(3072));
        let ikeys_all = tab.wrapping_byte_add(2048);
        let itail_ptrs = tab.wrapping_byte_add(2560);

        self.glue.index_step_batch(&self.l, iraw, itail_ptrs, self.w(&idx.k_norm), ikeys_all, firsts, starts, r)?;
        self.glue.norm_rope_batch(&self.l, k, self.w(&qw.k_norm), r, 2, 256, 512, 256, ropes, std::ptr::null())?;
        self.glue.pack_kv4_batch(&self.l, k, v, hist, stat, firsts, r)?;
        self.glue.norm_rope_batch(&self.l, q, self.w(&qw.q_norm), r, self.z.q, 256, 512 * self.z.q, 512, ropes, std::ptr::null())?;
        self.launches += 4;
        if let Some(out_stride) = max_stride {
            self.glue.norm_rope_batch(&self.l, iq, self.w(&idx.q_norm), r, 4, 128, 512, 128, ropes, keys)?;
            if n * out_stride as usize * 4 > self.s.iscores.p.size {
                return Err("qsa_slots: Scores-Puffer".into());
            }
            self.indexer.scores_batch(&self.l, keys, iq, iscores, firsts, r, out_stride)?;
            if self.indexer.topk_batch_ok() {
                self.indexer.topk_batch(&self.l, iscores, groups, counts, firsts, out_stride, r, itopk)?;
                self.launches += 3;
            } else {
                return Err("qsa_slots_batch_all requires topk_batch_ok".into());
            }
        } else {
            self.glue.groups_all_batch(&self.l, groups, counts, firsts, r)?;
            self.launches += 1;
        }
        self.tick("indexer")?;
        unsafe { self.xmx.attention_decode_split_batch(&self.l, r, q, att, hist, firsts, groups, counts, stat)? };
        self.launches += 2;
        self.tick("attention")?;
        Ok(())
    }

    /// Slotgebundener Teil einer QSA-Schicht für `rows` Zeilen ab Zeile `row` (Token ab `first`) nach `qsa_proj`, ohne
    /// Indexer-Scores, Top-k und Attention: Indexschlüssel, K/V ablegen, RoPE. Hängt je Zeile einen Eintrag an `sl` an.
    pub(crate) fn qsa_slot_prep(&mut self, layer: usize, slot: usize, first: u32, rows: u32, row: usize, sl: &mut Vec<QsaSlot>) -> Result<(), E> {
        let m = self.m;
        let Mixer::Qsa(qw) = &m.catalog.layers[layer].mixer else { unreachable!() };
        let idx = &qw.indexer;
        let s = &self.s;
        let f = |p: P, w: usize| p.wrapping_byte_add(row * w * 4);
        let (iraw, iq, q, k, v) = (f(s.iraw.ptr(), 128), f(s.iq.ptr(), 512), f(s.q.ptr(), 512 * self.z.q as usize), f(s.k.ptr(), 512), f(s.v.ptr(), 512));
        let (ikeys, itail) = (self.st.index_keys[slot].ptr(), self.st.index_tail(slot));
        if (first + rows) / 4 > first / 4 { self.glue.index_group(&self.l, iraw, itail, self.w(&idx.k_norm), ikeys, first, rows, self.rope_at(first))?; }
        if !(first + rows).is_multiple_of(4) { self.glue.index_tail(&self.l, iraw, itail, first, rows)?; }
        self.glue.norm_rope(&self.l, k, self.w(&qw.k_norm), rows, 2, 256, 512, 256, self.rope_at(first))?;
        let (tok, stat) = (self.st.kv_tokens[slot].ptr(), self.st.kv_status[slot].ptr());
        let pk = &self.pack;
        pk.ptr(0, k)?; pk.ptr(1, v)?;
        pk.ptr(2, tok.wrapping_byte_add(first as usize * KV_TOKEN))?;
        pk.ptr(3, stat.wrapping_byte_add(first as usize * 4))?;
        self.l.launch(pk, [rows, 1, 1])?;
        self.glue.norm_rope(&self.l, q, self.w(&qw.q_norm), rows, self.z.q, 256, 512 * self.z.q, 512, self.rope_at(first))?;
        // Gruppen der Slots ohne Indexer schreibt `qsa_slots_finish` (gemeinsamer Top-k oder `groups_all`).
        let indexed = (first + rows) / 4 > 512;
        if indexed { self.glue.norm_rope(&self.l, iq, self.w(&idx.q_norm), rows, 4, 128, 512, 128, self.rope_at(first))?; }
        self.launches += 5 + indexed as usize;
        sl.extend((first..first + rows).map(|first| QsaSlot { tok, stat, keys: ((first + 1) / 4 > 512).then_some(ikeys), first }));
        Ok(())
    }

    /// Zeigertabellen im Bereich der Schicht `qs`: history [64] u64, status [64] u64, keys [64] u64, firsts [64] u32.
    /// Der Host-Bereich gehört bis zum nächsten Warten dem Gerät.
    fn qsa_table(&mut self, qs: usize, sl: &[QsaSlot]) -> Result<(P, P, P, P), E> {
        let off = qs * QTAB;
        let h = &mut self.s.qtab_h.as_mut_slice()[off..off + QTAB];
        for (r, t) in sl.iter().enumerate() {
            h[r * 8..r * 8 + 8].copy_from_slice(&(t.tok as u64).to_le_bytes());
            h[512 + r * 8..512 + r * 8 + 8].copy_from_slice(&(t.stat as u64).to_le_bytes());
            h[1024 + r * 8..1024 + r * 8 + 8].copy_from_slice(&(t.keys.map_or(0, |p| p as u64)).to_le_bytes());
            h[1536 + r * 4..1536 + r * 4 + 4].copy_from_slice(&t.first.to_le_bytes());
        }
        let tab = self.s.qtab.ptr().wrapping_byte_add(off);
        unsafe { self.l.copy(tab as *mut c_void, self.s.qtab_h.ptr.wrapping_add(off) as P, QTAB, None)? };
        Ok((tab, tab.wrapping_byte_add(512), tab.wrapping_byte_add(1024), tab.wrapping_byte_add(1536)))
    }

    /// Gemeinsamer Teil einer QSA-Schicht für alle Slots (`sl[r]` gehört zu Zeile r): Indexer-Scores in einem Start,
    /// Top-k je Slot, Attention in einem Start (Neon c307a6f). Danach `qsa_out`. Je Zeile bitgleich zu `qsa_span`.
    pub(crate) fn qsa_slots_finish(&mut self, qs: usize, sl: &[QsaSlot]) -> Result<(), E> {
        let n = sl.len();
        let (hist, stat, keys, firsts) = self.qsa_table(qs, sl)?;
        let s = &self.s;
        let (q, iq, att, groups, counts, iscores, itopk) = (s.q.ptr(), s.iq.ptr(), s.o.ptr(), s.groups.ptr(), s.counts.ptr(), s.iscores.ptr(), s.itopk.ptr());
        let stride = |f: u32| ((f + 1) / 4).next_multiple_of(16);
        if let Some(out_stride) = sl.iter().filter(|t| t.keys.is_some()).map(|t| stride(t.first)).max() {
            if n * out_stride as usize * 4 > self.s.iscores.p.size { return Err("qsa_slots: Scores-Puffer".into()); }
            self.indexer.scores_batch(&self.l, keys, iq, iscores, firsts, n as u32, out_stride)?;
            if self.indexer.topk_batch_ok() {
                // Stufe 3b (#533/#534): alle Slots in einem Top-k, Slots ohne Indexer erhalten 0..n wie groups_all.
                self.indexer.topk_batch(&self.l, iscores, groups, counts, firsts, out_stride, n as u32, itopk)?;
                self.launches += 2;
            } else {
                for (r, t) in sl.iter().enumerate() {
                    let f = |p: P, w: usize| p.wrapping_byte_add(r * w * 4);
                    if t.keys.is_some() {
                        self.indexer.topk(&self.l, iscores.wrapping_byte_add(r * out_stride as usize * 4), f(groups, 512),
                            f(counts, 1), t.first, stride(t.first), 1, itopk)?;
                    } else {
                        self.glue.groups_all(&self.l, f(groups, 512), f(counts, 1), 1, t.first)?;
                    }
                    self.launches += 1;
                }
                self.launches += 1;
            }
        } else {
            for (r, t) in sl.iter().enumerate() {
                let f = |p: P, w: usize| p.wrapping_byte_add(r * w * 4);
                self.glue.groups_all(&self.l, f(groups, 512), f(counts, 1), 1, t.first)?;
            }
            self.launches += n;
        }
        self.tick("indexer")?;
        unsafe { self.xmx.attention_decode_split_batch(&self.l, n as u32, q, att, hist, firsts, groups, counts, stat)? };
        self.launches += 2;
        self.tick("attention")?;
        Ok(())
    }

    /// Was in einer QSA-Schicht an der Folge hängt: Indexschlüssel, K/V ablegen, RoPE, Gruppenwahl, Attention. Die
    /// Zwischenspeicher der Gruppenwahl benutzen alle Abschnitte nacheinander. `store`: nur KV und Index.
    fn qsa_span(&mut self, layer: usize, slot: usize, sp: &Span, store: bool) -> Result<(), E> {
        let m = self.m;
        let Mixer::Qsa(qw) = &m.catalog.layers[layer].mixer else { unreachable!() };
        let (idx, s, zq, rows, first) = (&qw.indexer, &self.s, self.z.q, sp.rows, sp.first);
        let (groups, counts, iscores, itopk, score_bytes) = (s.groups.ptr(), s.counts.ptr(), s.iscores.ptr(), s.itopk.ptr(), s.iscores.p.size);
        let (iraw, iq, q, k, v, att) = (sp.at(self.iraw(slot), 128), sp.at(s.iq.ptr(), 512), sp.at(s.q.ptr(), 512 * zq),
            sp.at(s.k.ptr(), 512), sp.at(s.v.ptr(), 512), sp.at(s.o.ptr(), 256 * zq));
        let (ikeys, itail) = sp.st.index(slot);
        if (first + rows) / 4 > first / 4 {
            self.glue.index_group(&self.l, iraw, itail, self.w(&idx.k_norm), ikeys, first, rows, sp.rope())?;
            self.launches += 1;
        }
        if !(first + rows).is_multiple_of(4) {
            self.glue.index_tail(&self.l, iraw, itail, first, rows)?;
            self.launches += 1;
        }
        self.norm_rope(k, self.w(&qw.k_norm), sp, 2, 256, 512, 256)?;
        let (tok, stat) = (sp.st.tokens[slot], sp.st.status[slot]);
        let pk = &self.pack;
        pk.ptr(0, k)?; pk.ptr(1, v)?;
        pk.ptr(2, tok.wrapping_byte_add(first as usize * KV_TOKEN))?;
        pk.ptr(3, stat.wrapping_byte_add(first as usize * 4))?;
        self.l.launch(pk, [rows, 1, 1])?;
        if store { self.launches += 2; return Ok(()); }
        self.norm_rope(q, self.w(&qw.q_norm), sp, zq, 256, 512 * zq, 512)?;
        if self.probe.is_some() {
            let r = rows as usize;
            self.probe(layer, "q", q, r * 512 * self.z.q as usize * 4)?;
            self.probe(layer, "kv_neu", tok.wrapping_byte_add(first as usize * KV_TOKEN), r * KV_TOKEN)?;
            self.probe(layer, "kv_status", stat, (first as usize + r) * 4)?;
            // The last group is strided across an entire tile.
            let tiles = ((first as usize + r) / 4).next_multiple_of(16);
            if tiles > 0 { self.probe(layer, "index_keys", ikeys, tiles * INDEX_KEY_BYTES)?; }
        }
        let mut extra: usize = 4; // norm_rope k, pack, norm_rope q, attention
        if sp.indexed() {
            self.norm_rope(iq, self.w(&idx.q_norm), sp, 4, 128, 512, 128)?;
            extra += 1;
            let stride = ((first + rows) / 4).next_multiple_of(16);
            let total = rows as usize;
            self.tick("zwischen")?;
            let mut b = 0;
            while b < total {
                // Flash-Next: Auf der Karte nicht gemessen, darum bleibt es beim bisherigen Weg.
                let n = if self.z.flash { 0 } else { self.indexer.fused_rows(first + b as u32, (total - b) as u32, score_bytes) };
                if n == 0 { break; }
                let (qp, ip, cp, at) = (iq.wrapping_byte_add(b * 2048), groups.wrapping_byte_add(b * 2048), counts.wrapping_byte_add(b * 4), first + b as u32);
                let (mut mark, mut spent) = (self.profile.is_some().then(std::time::Instant::now), Vec::new());
                let mut after = |name| -> Result<(), E> {
                    if let Some(m) = &mut mark { self.l.sync()?; spent.push((name, m.elapsed().as_secs_f64())); *m = std::time::Instant::now(); }
                    Ok(())
                };
                self.indexer.fused(&self.l, ikeys, qp, iscores, score_bytes, itopk, ip, cp, at, n, &mut after)?;
                if self.probe.is_some() {
                    let mut c = vec![0u32; n as usize];
                    unsafe { self.l.copy(c.as_mut_ptr().cast(), cp, c.len() * 4, None)? };
                    self.l.sync()?;
                    eprintln!("[index] Schicht {layer} ab {at}: {} von {n} Zeilen auf dem Rückweg", c.iter().filter(|c| **c == crate::indexer::REDO).count());
                }
                let again = self.indexer.redo(&self.l, ikeys, qp, iscores, score_bytes, ip, cp, at, n)?;
                if let Some(m) = &mut mark { self.l.sync()?; spent.push(("  davon Rückweg", m.elapsed().as_secs_f64())); }
                if let Some(p) = &mut self.profile { for (name, t) in spent { *p.entry(name).or_default() += t; } }
                extra += 4 + again;
                b += n as usize;
            }
            for b in (b..total).step_by(SCORE_ROWS) {
                let nb = (total - b).min(SCORE_ROWS) as u32;
                let qp = iq.wrapping_byte_add(b * 512 * 4);
                let ip = groups.wrapping_byte_add(b * 512 * 4);
                let cp = counts.wrapping_byte_add(b * 4);
                self.indexer.scores(&self.l, ikeys, qp, iscores, first + b as u32, nb, stride)?;
                self.indexer.topk(&self.l, iscores, ip, cp, first + b as u32, stride, nb, itopk)?;
                extra += 2;
            }
            self.tick("indexer")?;
        } else {
            self.glue.groups_all(&self.l, groups, counts, rows, first)?;
            extra += 1;
        }
        self.tick("zwischen")?;
        if self.probe.is_some() {
            let r = rows as usize;
            self.probe(layer, "groups", groups, r * 512 * 4)?;
            self.probe(layer, "counts", counts, r * 4)?;
            // Nur die genutzten Plätze groups[r][0..counts[r]] (der Rest ist alter Inhalt).
            let hb = self.probe_host.as_ref().unwrap();
            unsafe { self.l.copy(hb.ptr as *mut c_void, counts, r * 4, None)? };
            self.l.sync()?;
            let cnt: Vec<u32> = hb.as_slice()[..r * 4].as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
            unsafe { self.l.copy(hb.ptr as *mut c_void, groups, r * 512 * 4, None)? };
            self.l.sync()?;
            let g = hb.as_slice();
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for (row, &c) in cnt.iter().enumerate() {
                for j in 0..(c as usize).min(512) {
                    let o = (row * 512 + j) * 4;
                    h = (h ^ u32::from_le_bytes(g[o..o + 4].try_into().unwrap()) as u64).wrapping_mul(0x0100_0000_01b3).rotate_left(5);
                }
            }
            let pos = self.pos;
            self.probe.as_mut().unwrap().push((pos, layer, "groups_genutzt", h));
        }
        if self.mode == Mode::Fast || self.on_xmx(rows) && self.fp32_steps & 4 == 0 {
            for at in (0..rows).step_by(PART_ROWS as usize) {
                let f = |p: P, w: usize| p.wrapping_byte_add(at as usize * w * 4);
                let nq = self.z.q as usize;
                unsafe { self.xmx.attention(&self.l, first + at, (rows - at).min(PART_ROWS), f(q, 512 * nq), f(att, 256 * nq),
                    Pool { tokens: tok, status: stat, groups: f(groups, 512), counts: f(counts, 1) })? };
            }
        } else if self.mode == Mode::Decode && rows <= 64 && first as usize >= self.att_split_from {
            unsafe { self.xmx.attention_decode_split(&self.l, first, rows, q, att, Pool { tokens: tok, status: stat, groups, counts })? };
        } else {
            // Exact/Decode: FP32-Attention für alle Zeilenzahlen (Neon #157).
            unsafe { self.xmx.attention_f32(&self.l, first, rows, q, att, Pool { tokens: tok, status: stat, groups, counts })? };
        }
        self.tick("attention")?;
        if self.probe.is_some() {
            self.probe(layer, "attention", att, rows as usize * 256 * self.z.q as usize * 4)?;
            // Dieselbe Eingabe über den FP32-Kernel, als Vergleich für die XMX-Fassung.
            {
                let out = Buf::new(self.d, rows as usize * 256 * self.z.q as usize * 4); // o2 teilt sich den Platz mit q
                let o2 = out.ptr();
                unsafe { self.xmx.attention_f32(&self.l, first, rows, q, o2, Pool { tokens: tok, status: stat, groups, counts })? };
                self.probe(layer, "attention_f32", o2, rows as usize * 256 * self.z.q as usize * 4)?;
            }
            // Gleiche Eingaben, zweite Rechnung in o2: weicht sie ab, ist der Kernel selbst nicht deterministisch.
            if self.mode == Mode::Fast {
                let att2 = self.s.o2.ptr();
                unsafe { self.xmx.attention(&self.l, first, rows, q, att2, Pool { tokens: tok, status: stat, groups, counts })? };
                self.probe(layer, "attention_wdh", att2, rows as usize * 256 * self.z.q as usize * 4)?;
                let n = self.probe.as_ref().unwrap().len();
                let pr = self.probe.as_ref().unwrap();
                if pr[n - 1].3 != pr[n - 2].3 {
                    let k = rows as usize * 256 * self.z.q as usize;
                    let rd = |e: &Self, p: P| -> Result<Vec<f32>, E> {
                        let hb = e.probe_host.as_ref().unwrap();
                        unsafe { e.l.copy(hb.ptr as *mut c_void, p, k * 4, None)? };
                        e.l.sync()?;
                        Ok(hb.as_slice()[..k * 4].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
                    };
                    let (a1, a2) = (rd(self, att)?, rd(self, att2)?);
                    let (mut mx, mut nd, mut rws) = (0f32, 0usize, std::collections::BTreeSet::new());
                    for i in 0..k { let d = (a1[i] - a2[i]).abs(); if a1[i].to_bits() != a2[i].to_bits() { nd += 1; rws.insert(i / (256 * self.z.q as usize)); } mx = mx.max(d); }
                    let rv: Vec<_> = rws.iter().take(6).collect();
                    eprintln!("Attention nicht deterministisch: Position {first}, Schicht {layer}: {nd} Werte in {} Zeilen verschieden (z. B. {rv:?}), max |Δ| {mx:.3e}", rws.len());
                }
            }
        }
        self.launches += extra;
        Ok(())
    }

    /// Experten + Shared Expert. Rückgabe `true`: y enthält schon das Combine (der HC-Schritt streut nur noch).
    fn moe(&mut self, layer: usize, rows: u32) -> Result<bool, E> {
        let m = self.m;
        let mw = &m.catalog.layers[layer].moe;
        let s = &self.s;
        let (x, lg, ti, tw, sw, perm, off, mid, eo, so, y) = (s.x.ptr(), s.logits.ptr(), s.top_ids.ptr(), s.top_w.ptr(),
            s.shared_w.ptr(), s.perm.ptr(), s.offset.ptr(), s.mid.ptr(), s.eo.ptr(), s.so.ptr(), s.y.ptr());
        self.tick("zwischen")?;
        if self.moe_beside(layer, rows)? { return Ok(false); }
        self.mm(&mw.router, x, lg, rows)?;
        if let Some(d) = self.row_dense.as_ref().filter(|_| !self.on_xmx(rows) && (self.z.h, self.z.experts, self.z.top) == (2560, 512, 10)) {
            unsafe { d.route(&self.l, lg, x, self.w(&mw.shared_router), ti, tw, sw, rows)? };
        } else if self.unfused_glue { self.glue.router_top8(&self.l, lg, x, self.w(&mw.shared_router), ti, tw, sw, rows, self.z.h)?; }
        else if self.p1_router { self.glue.router_top8_rank_v4(&self.l, lg, x, self.w(&mw.shared_router), ti, tw, sw, rows, self.z.h)?; }
        else { self.glue.router_top8_rank(&self.l, lg, x, self.w(&mw.shared_router), ti, tw, sw, rows, self.z.h)?; }
        self.tick("z:router")?;
        let path = if self.mode == Mode::Fast { Path::F16 } else { Path::F32 };
        let r = Routes { rows, perm, offset: off };
        let lut = self.lut.ptr();
        self.tick("zwischen")?;
        let mut shared = false;
        let w4 = self.w4.get(layer).copied().flatten();
        if self.experts_released && self.mode == Mode::Exact { return Err("GGUF-Experten freigegeben: Exact nicht möglich".into()); }
        if let (true, Some([g, u, dn])) = (self.experts_released && !(self.mode == Mode::Fast && self.long(rows, 32)), w4) {
            // Option B, Decode und kleine Abschnitte: Neons fusionierte W4-GEMV (2387188). Shared Expert zuerst, dann
            // gate+up+SwiGLU in einem Start und down mit Combine direkt nach y (kein eo, kein moe_combine), bitgleich.
            self.tick("experten")?;
            self.shared_expert(mw, rows)?;
            self.tick("zwischen")?;
            unsafe {
                self.xmx.moe_gemv_w4_gu_swiglu(&self.l, g, u, x, ti, mid, rows)?;
                self.xmx.moe_gemv_w4_down_combine(&self.l, dn, mid, ti, tw, so, sw, y, rows)?;
            }
            self.tick("experten")?;
            self.launches += 3; // router_top8 + gate/up + down
            return Ok(true);
        } else if self.pool.is_some() && layer < self.z.layers {
            shared = self.pooled_experts(layer, rows)?;
        } else if self.mode == Mode::Decode {
            // Je Slot ein Experte, Ausgabe direkt in Slot-Reihenfolge; up vorübergehend in eo.
            let z = self.z;
            let eb = |t: &Tensor| t.bytes / z.experts as u64;
            self.proj.experts(&self.l, mw.gate_exps.ty, self.w(&mw.gate_exps), eb(&mw.gate_exps), x, ti, lut, mid, rows, z.ff, z.h, false)?;
            self.proj.experts(&self.l, mw.up_exps.ty, self.w(&mw.up_exps), eb(&mw.up_exps), x, ti, lut, eo, rows, z.ff, z.h, false)?;
            self.glue.swiglu(&self.l, mid, eo, mid, rows * z.top, z.ff)?;
            self.proj.experts(&self.l, mw.down_exps.ty, self.w(&mw.down_exps), eb(&mw.down_exps), mid, ti, lut, eo, rows, z.h, z.ff, true)?;
        } else {
            let w4 = if self.mode == Mode::Fast && self.long(rows, 32) { self.w4.get(layer).copied().flatten() } else { None };
            if let Some([g, u, dn]) = w4 {
                unsafe {
                    self.xmx.group(&self.l, ti, r)?;
                    if self.moe_atomic_y && !self.joint_short && self.long(rows, FUSE_ROWS) {
                        self.xmx.moe_ffn_w4a8_atomic(&self.l, r, x, g, u, dn, y, tw)?;
                        self.atomic_y_ready = true;
                    } else {
                        self.xmx.moe_ffn_w4a8(&self.l, r, x, g, u, dn, eo, self.f16_eo_g(rows))?;
                    }
                }
            } else if self.f16_eo_g(rows) { unsafe {
                // Fast ab 64 Zeilen: eo als FP16 [R][8][2048] (Neon #163).
                self.xmx.group(&self.l, ti, r)?;
                self.xmx.moe_ffn_out_f16(&self.l, r, Product { ty: mw.gate_exps.ty, w: self.w(&mw.gate_exps), x, out: mid, n: 512, k: 2048 },
                    self.w(&mw.up_exps), Product { ty: mw.down_exps.ty, w: self.w(&mw.down_exps), x: mid, out: eo, n: 2048, k: 512 }, lut)?;
            } } else { unsafe {
                self.xmx.group(&self.l, ti, r)?;
                // Fast ab 256 Zeilen: mid nur gepackt FP16 (Neon moe_ffn), sonst gate_up + down über mid.
                self.xmx.moe_ffn(&self.l, path, r, Product { ty: mw.gate_exps.ty, w: self.w(&mw.gate_exps), x, out: mid, n: 512, k: 2048 },
                    self.w(&mw.up_exps), Product { ty: mw.down_exps.ty, w: self.w(&mw.down_exps), x: mid, out: eo, n: 2048, k: 512 }, lut)?;
            } }
        }
        self.tick("experten")?;
        if !shared { self.shared_expert(mw, rows)?; }
        // Combine übernimmt der folgende HC-Schritt (ik_hc_update flags 2).
        let _ = (tw, sw, y);
        self.launches += 4;
        Ok(false)
    }

    /// Experten aus dem VRAM-Pool: Router-IDs zum Host, fehlende Experten aus der Arena nachladen, dann rechnen.
    /// Passen die Experten aller Zeilen nicht gleichzeitig in die Plätze der Schicht, läuft der Abschnitt in Teilen.
    /// Liefert, ob der Shared Expert schon gerechnet ist.
    fn pooled_experts(&mut self, layer: usize, rows: u32) -> Result<bool, E> {
        let (m, z) = (self.m, self.z);
        let mw = &m.catalog.layers[layer].moe;
        let (top, h, ff) = (z.top as usize, z.h as usize, z.ff as usize);
        let n = rows as usize * top;
        let (x, ti, mid, eo) = (self.s.x.ptr(), self.s.top_ids.ptr(), self.s.mid.ptr(), self.s.eo.ptr());
        // Wenige Zeilen: Der Shared Expert rechnet, während der Host die IDs liest und Kopien anstößt. Danach rechnen die
        // vorhandenen Experten neben den Kopien der fehlenden (wie XeStrata, session.cpp `hits`).
        let tiles = self.on_xmx(rows) && self.fp32_steps & 8 == 0;
        let early = !self.on_xmx(rows) && self.pool.as_ref().unwrap().ready.is_some();
        let pool = self.pool.as_mut().unwrap();
        if early {
            let ready = pool.ready.as_ref().unwrap();
            ready[0].reset()?;
            unsafe {
                self.l.copy(pool.ids.ptr as *mut c_void, ti, n * 4, None)?;
                if let Some(c) = pool.cpu.as_ref().filter(|c| rows as usize <= c.rows()) { self.l.copy(c.x.ptr as *mut c_void, x, rows as usize * h * 4, None)?; }
                self.l.barrier_on(Some(&ready[0]), None)?;
            }
            self.shared_expert(mw, rows)?;
            self.pool.as_ref().unwrap().ready.as_ref().unwrap()[0].wait()?;
        } else {
            unsafe { self.l.copy(pool.ids.ptr as *mut c_void, ti, n * 4, None)? };
            self.l.sync()?;
        }
        let pool = self.pool.as_mut().unwrap();
        let ids: Vec<u32> = pool.ids.as_slice()[..n * 4].as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
        if let Some(l) = &mut pool.log { l.push((layer, ids.clone())); }
        if let Some(e) = ids.iter().find(|&&e| e >= z.experts) { return Err(format!("Router: Experte {e} in Schicht {layer}").into()); }
        let part = pool.arena.shape(layer).part;
        let mem = pool.mem.ptr();
        let unit = ikarus_loader::offload::UNIT as u64;
        if tiles {
            let r = self.pooled_tiles(layer, rows, &ids);
            if r.is_err() {
                let pool = self.pool.as_mut().unwrap();
                pool.slots.forget(layer);
                // Angehängte Kopien warten nur auf angehängte Kernel, das endet also. Der erste Fehler wird gemeldet.
                if let Some((c, ..)) = &pool.copy { let _ = c.sync(); }
            }
            return r.map(|()| false);
        }
        let fast = pool.rows.supports(mw.gate_exps.ty, mw.up_exps.ty, mw.down_exps.ty);
        let mut a = 0;
        while a < rows as usize {
            let b = a + pool.slots.fit(layer, &ids[a * top..], top);
            // Reicht der Pool nicht für alle Zeilen, überschreiben Kopien Plätze des vorigen Starts: dann der Reihe nach.
            if early && fast && b - a == rows as usize {
                let late = pool.place(None, layer, top, a, b)?;
                // Die Eingaben kamen mit den IDs.
                let cpu = pool.cpu.as_ref().filter(|c| rows as usize <= c.rows() && !c.idle());
                let loaded = &pool.ready.as_ref().unwrap()[1];
                if late {
                    loaded.reset()?;
                    unsafe { pool.copy.as_ref().unwrap().0.barrier_on(Some(loaded), None)? };
                }
                let half = pool.route.size / 2;
                for part_of in 0..=late as usize {
                    unsafe {
                        if part_of == 1 { self.l.barrier_on(None, Some(loaded))?; }
                        self.l.copy(ti as *mut c_void, pool.route.ptr.wrapping_add(part_of * half) as P, n * 4, None)?;
                        pool.rows.gate_up(&self.l, mw.gate_exps.ty, mem, [part[0] as u32, part[1] as u32], x, ti, mid, rows)?;
                        pool.rows.down(&self.l, mw.down_exps.ty, mem, part[2] as u32, mid, ti, eo, rows)?;
                    }
                    if part_of == 0 && let Some(c) = cpu { c.start(workers::flash(mw.gate_exps.ty, mw.up_exps.ty, mw.down_exps.ty).unwrap(), pool.arena, layer); }
                }
                if let Some(c) = cpu {
                    let n = c.finish()?;
                    self.glue.put(&self.l, c.out.ptr as P, c.at.ptr as P, eo, n as u32, z.h)?;
                }
                break;
            }
            pool.place(Some(&self.l), layer, top, a, b)?;
            let route = ti.wrapping_byte_add(a * top * 4);
            unsafe { self.l.copy(route as *mut c_void, pool.route.ptr.wrapping_add(a * top * 4) as P, (b - a) * top * 4, None)? };
            let (r, xa) = ((b - a) as u32, x.wrapping_byte_add(a * h * 4));
            let (ma, ea) = (mid.wrapping_byte_add(a * top * ff * 4), eo.wrapping_byte_add(a * top * h * 4));
            let (lut, w) = (self.lut.ptr(), |i: usize| mem.wrapping_byte_add(part[i]));
            if fast {
                unsafe {
                    pool.rows.gate_up(&self.l, mw.gate_exps.ty, mem, [part[0] as u32, part[1] as u32], xa, route, ma, r)?;
                    pool.rows.down(&self.l, mw.down_exps.ty, mem, part[2] as u32, ma, route, ea, r)?;
                }
                a = b;
                continue;
            }
            self.proj.experts(&self.l, mw.gate_exps.ty, w(0), unit, xa, route, lut, ma, r, z.ff, z.h, false)?;
            self.proj.experts(&self.l, mw.up_exps.ty, w(1), unit, xa, route, lut, ea, r, z.ff, z.h, false)?;
            self.glue.swiglu(&self.l, ma, ea, ma, r * z.top, z.ff)?;
            self.proj.experts(&self.l, mw.down_exps.ty, w(2), unit, ma, route, lut, ea, r, z.h, z.ff, true)?;
            a = b;
        }
        Ok(early)
    }

    /// MoE von Flash Next für höchstens vier Zeilen: Router, Shared Expert und Experten nebeneinander statt nacheinander. Router und
    /// Shared Expert sind klein und lasten den Speicher nicht aus. Gleiche Kernel, gleiche Bits. Liefert, ob es hier ging.
    fn moe_beside(&mut self, layer: usize, rows: u32) -> Result<bool, E> {
        let z = self.z;
        if rows > 4 || self.on_xmx(rows) || layer >= z.layers || self.fp32_steps & 16 != 0 || self.profile.is_some() || self.pool.as_ref().is_none_or(|p| p.beside.is_none()) { return Ok(false); }
        let mw = &self.m.catalog.layers[layer].moe;
        let Some(d) = self.row_dense.as_ref() else { return Ok(false) };
        let (s, lut) = (&self.s, self.lut.ptr());
        let (x, lg, ti, tw, sw, mid, eo) = (s.x.ptr(), s.logits.ptr(), s.top_ids.ptr(), s.top_w.ptr(), s.shared_w.ptr(), s.mid.ptr(), s.eo.ptr());
        let (sg, su, so) = (s.sg.ptr(), s.su.ptr(), s.so.ptr());
        let w = |t: &Tensor| self.m.device_ptr(t).expect("Tensor nicht im VRAM") as P;
        let dims = |t: &Tensor| (t.dims[1] as u32, t.dims[0] as u32);
        if ![&mw.router, &mw.gate_sh, &mw.up_sh, &mw.down_sh].iter().all(|t| { let (n, k) = dims(t); RowDense::supports(t.ty, n, k) })
            || !self.pool.as_ref().unwrap().rows.supports(mw.gate_exps.ty, mw.up_exps.ty, mw.down_exps.ty) || (z.h, z.experts, z.top) != (2560, 512, 10) { return Ok(false); }
        let n = rows as usize * z.top as usize;
        let mm = |b: &Beside, after: &[Step], t: &Tensor, x: P, out: P| { let (n, k) = dims(t); b.step(after, |l| unsafe { d.mm(l, t.ty, w(t), x, out, lut, rows, n, k) }) };
        let pool = self.pool.as_mut().unwrap();
        let b = pool.beside.take().unwrap();
        let mut run = || -> Result<(), E> {
            let from = b.fork(&self.l)?;
            let given = match &pool.cpu { Some(c) => Some(b.step(&[from], |l| unsafe { l.copy(c.x.ptr as *mut c_void, x, rows as usize * z.h as usize * 4, None) })?), None => None };
            let router = mm(&b, &[from], &mw.router, x, lg)?;
            let (g, u) = (mm(&b, &[from], &mw.gate_sh, x, sg)?, mm(&b, &[from], &mw.up_sh, x, su)?);
            let routed = b.step(&[router], |l| unsafe { d.route(l, lg, x, w(&mw.shared_router), ti, tw, sw, rows) })?;
            pool.ids.as_mut_slice()[..n * 4].fill(0xFF);
            let ids = b.step(&[routed], |l| unsafe { l.copy(pool.ids.ptr as *mut c_void, ti, n * 4, None) })?;
            let act = b.step(&[g, u], |l| self.glue.swiglu(l, sg, su, sg, rows, z.ff))?;
            let shared = mm(&b, &[act], &mw.down_sh, sg, so)?;
            // Die IDs selbst abwarten: Das Ereignis meldet der Treiber dem Host mehrere Mikrosekunden später. Sie kommen byteweise an.
            // Vorher steht überall 0xFF, und IDs liegen unter 512: Nur beim unteren Byte ist 0xFF auch ein gültiger Wert, dann zählt
            // das Ereignis.
            let t = std::time::Instant::now();
            loop {
                // SAFETY: ausgerichtete Worte im Host-Speicher, in die nur die Karte schreibt.
                let (mut all, mut sure) = (true, true);
                for i in 0..n { let v = unsafe { (pool.ids.ptr as *const u32).add(i).read_volatile() }; all &= v < z.experts; sure &= v & 0xFF != 0xFF; }
                if all && sure { break; }
                if all || t.elapsed().as_millis() > 200 { b.event(ids).wait()?; break; }
                std::hint::spin_loop();
            }
            let got: Vec<u32> = pool.ids.as_slice()[..n * 4].as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
            if let Some(e) = got.iter().find(|&&e| e >= z.experts) { return Err(format!("Router: Experte {e} in Schicht {layer}").into()); }
            if let Some(l) = &mut pool.log { l.push((layer, got)); }
            let (part, mem, second) = (pool.arena.shape(layer).part, pool.mem.ptr(), pool.late.ptr());
            // Plätze zum Gerät: ohne Nachladen in der Rechenliste, sonst als Erstes auf der Copy-Engine.
            let ((here, late), missing) = pool.place_after(layer, z.top as usize, rows as usize, |missing, c, route, half| {
                let put = |l: &CmdList, to: P, from: *const u8| unsafe { l.copy(to as *mut c_void, from as P, n * 4, None) };
                if !missing { return Ok((b.step(&[ids], |l| put(l, ti, route))?, ids)); }
                Ok((b.step_on(c, &[], |l| put(l, ti, route))?, b.step_on(c, &[], |l| put(l, second, route.wrapping_add(half)))?))
            })?;
            let experts = |after: &[Step], route: P| -> Result<Step, E> {
                let m = b.step(after, |l| unsafe { pool.rows.gate_up(l, mw.gate_exps.ty, mem, [part[0] as u32, part[1] as u32], x, route, mid, rows) })?;
                b.step(&[m], |l| unsafe { pool.rows.down(l, mw.down_exps.ty, mem, part[2] as u32, mid, route, eo, rows) })
            };
            let mut all = vec![shared, experts(&[here], ti)?];
            let cpu = pool.cpu.as_ref().zip(given).filter(|c| !c.0.idle());
            if let Some((c, given)) = cpu {
                b.event(given).wait()?;
                c.start(workers::flash(mw.gate_exps.ty, mw.up_exps.ty, mw.down_exps.ty).unwrap(), pool.arena, layer);
            }
            if missing {
                let loaded = b.fork(&pool.copy.as_ref().ok_or("keine Copy-Engine")?.0)?;
                all.push(experts(&[late, loaded], second)?);
            }
            // Der Host wartet erst, wenn alles für die Karte angehängt ist. Diese Stellen in `eo` fasst sonst niemand an.
            if let Some((c, _)) = cpu {
                let n = c.finish()?;
                all.push(b.step(&[ids], |l| self.glue.put(l, c.out.ptr as P, c.at.ptr as P, eo, n as u32, z.h))?);
            }
            b.join(&self.l, &all)
        };
        let r = run();
        // Nach einem Fehler hängen vielleicht noch Schritte in der freien Liste, auf die niemand wartet.
        if r.is_err() { let _ = b.sync(); if let Some(c) = &self.pool.as_ref().unwrap().cpu { c.stop(); } }
        self.pool.as_mut().unwrap().beside = Some(b);
        r?;
        self.launches += 12;
        Ok(true)
    }

    /// Langer Abschnitt: Experten nach `Slots::plan` in Kacheln auf XMX.
    fn pooled_tiles(&mut self, layer: usize, rows: u32, ids: &[u32]) -> Result<(), E> {
        let half = self.pool_eo16(rows);
        let (m, z) = (self.m, self.z);
        let mw = &m.catalog.layers[layer].moe;
        let (x, eo) = (self.s.x.ptr(), self.s.eo.ptr());
        let pool = self.pool.as_mut().unwrap();
        let (part, mem, bytes) = (pool.arena.shape(layer).part, pool.mem.ptr(), pool.arena.shape(layer).bytes);
        let (mut nt, mut ns) = (0, 0);
        let xr = self.xmx.flash_x(rows, z.h)?[1];
        if self.x_f16_rows != rows { self.glue.f32_to_f16(&self.l, x, xr, rows * z.h)?; }
        debug_assert_eq!(ids.len(), rows as usize * z.top as usize);
        let staged = pool.slots.staged() == Some(layer);
        let (plan, promote) = pool.slots.plan(layer, ids, z.top as usize, self.xmx.tile_blocks(z.h, z.ff))?;
        // Der Puffer dieser Schicht wurde unter dem Ereignispaar der vorigen geladen.
        let mut filled = pool.stage_ev[(layer + 1) % 2].as_ref().filter(|_| staged);
        // Beide Listen sind hier leer: `pooled_experts` hat auf die Router-IDs gewartet und jede Kopie hatte einen Leser davor.
        if let Some((_, ev, _)) = &pool.copy { for e in ev[..plan.len()].iter().flatten() { e.reset()?; } }
        for (i, b) in plan.iter().enumerate() {
            if self.profile.is_some() {
                let t = std::time::Instant::now();
                self.l.sync()?;
                *self.profile.as_mut().unwrap().entry("  davon Rechnen").or_default() += t.elapsed().as_secs_f64();
            }
            let t = std::time::Instant::now();
            let ahead = pool.copy.as_ref().filter(|_| !b.load.is_empty());
            let list = ahead.map_or(&self.l, |c| &c.0);
            if let Some((c, ev, _)) = ahead && let Some(k) = b.after { unsafe { c.barrier_on(None, Some(&ev[k][1]))? }; }
            for &(e, at) in &b.load { unsafe { list.copy(mem.wrapping_byte_add(at) as *mut c_void, pool.arena.expert(layer, e), bytes, None)? }; }
            if self.profile.is_some() && !b.load.is_empty() {
                if let Some((c, ..)) = ahead { c.sync()?; }
                self.l.sync()?;
                *self.profile.as_mut().unwrap().entry("  davon Kopieren").or_default() += t.elapsed().as_secs_f64();
            }
            if let Some((c, ev, _)) = ahead { unsafe { c.barrier_on(Some(&ev[i][0]), None)?; self.l.barrier_on(None, Some(&ev[i][0]))?; } }
            if b.staged && let Some(e) = filled.take() { unsafe { self.l.barrier_on(None, Some(&e[1]))? }; }
            // Jeder Start hat eigene Bereiche: Die Host-Puffer liest die Karte erst später, frei sind sie nach dem nächsten Sync.
            let (tb, sb) = (b.tiles.len() * 16, b.slot.len() * 4);
            for (o, v) in pool.tiles_h.as_mut_slice()[nt..nt + tb].as_chunks_mut::<4>().0.iter_mut().zip(b.tiles.as_flattened()) { *o = v.to_le_bytes(); }
            for (o, v) in pool.slot_h.as_mut_slice()[ns..ns + sb].as_chunks_mut::<4>().0.iter_mut().zip(&b.slot) { *o = v.to_le_bytes(); }
            let (t, s) = (pool.tiles.ptr().wrapping_byte_add(nt), pool.slot.ptr().wrapping_byte_add(ns));
            unsafe {
                self.l.copy(t as *mut c_void, pool.tiles_h.ptr.wrapping_add(nt) as P, tb, None)?;
                self.l.copy(s as *mut c_void, pool.slot_h.ptr.wrapping_add(ns) as P, sb, None)?;
                self.xmx.flash_tiles(&self.l, (mw.gate_exps.ty, mw.down_exps.ty), part.map(|p| mem.wrapping_byte_add(p)), xr, eo,
                    (t, b.tiles.len() as u32), (s, (b.slot.len() / 8) as u32), (z.h, z.ff), half)?;
            }
            if let Some((_, ev, _)) = &pool.copy { unsafe { self.l.barrier_on(Some(&ev[i][1]), None)? }; }
            (nt, ns) = (nt + tb, ns + sb);
            self.launches += 3;
        }
        // Ohne Leser muss die Karte trotzdem warten: Die Kopien daraus und das nächste Laden kommen erst danach.
        if let Some(e) = filled { unsafe { self.l.barrier_on(None, Some(&e[1]))? }; }
        for (from, to, n) in promote { unsafe { self.l.copy(mem.wrapping_byte_add(to) as *mut c_void, mem.wrapping_byte_add(from), n, None)? }; }
        if rows as usize >= experts::STAGE_ROWS && layer + 1 < z.layers && pool.slots.has_stage() && let Some((c, ..)) = &pool.copy {
            // Zuletzt benutzt hat dieses Paar die vorletzte Schicht, und deren Kernel sind seit dem Warten auf die Router-IDs fertig.
            let ev = pool.stage_ev[layer % 2].as_ref().unwrap();
            for e in ev { e.reset()?; }
            unsafe {
                self.l.barrier_on(Some(&ev[0]), None)?;
                c.barrier_on(None, Some(&ev[0]))?;
                for (e, at) in pool.slots.stage(layer + 1) { c.copy(mem.wrapping_byte_add(at) as *mut c_void, pool.arena.expert(layer + 1, e), pool.arena.shape(layer + 1).bytes, None)?; }
                c.barrier_on(Some(&ev[1]), None)?;
            }
        }
        Ok(())
    }

    /// Shared Expert: so = down_sh(silu(gate_sh·x) · up_sh·x).
    fn shared_expert(&mut self, mw: &Moe, rows: u32) -> Result<(), E> {
        let s = &self.s;
        let (x, sg, su, so) = (s.x.ptr(), s.sg.ptr(), s.su.ptr(), s.so.ptr());
        if self.p1_gemv && self.mode == Mode::Decode && rows <= 64
            && mw.gate_sh.ty == Ty::Q8_0 && mw.up_sh.ty == Ty::Q8_0
        {
            let split = if (rows as usize) <= SPLIT_ROWS { 4 } else { 1 };
            self.tick("zwischen")?;
            if let Some(q) = self.q8_kernel(rows).filter(|_| mw.down_sh.ty == Ty::Q8_0) {
                unsafe {
                    q.gate_up(&self.l, self.w(&mw.gate_sh), self.w(&mw.up_sh), x, sg, rows)?;
                    q.down(&self.l, self.w(&mw.down_sh), sg, so, rows)?;
                }
                self.launches += 2;
                self.tick("d:shexp")?;
                return Ok(());
            }
            self.proj.q8_0_gu_swiglu_ks(&self.l, self.w(&mw.gate_sh), self.w(&mw.up_sh), x, sg, rows, 512, 2048, split)?;
            self.launches += 1;
            self.tick("d:shexp")?;
            self.mm(&mw.down_sh, sg, so, rows)?;
            return Ok(());
        }
        if !self.joint_short && self.mode == Mode::Fast && self.long(rows, 64)
            && self.x8_rows == rows
            && self.shexp_fuse
            && let (Some(&(wg, false)), Some(&(wu, false)), Some(&(wd, false))) = (
                self.w8.get(&mw.gate_sh.file_offset),
                self.w8.get(&mw.up_sh.file_offset),
                self.w8.get(&mw.down_sh.file_offset),
            )
        {
            let (a8, asc) = self.xmx.dense_a_scratch();
            unsafe {
                self.xmx.shexp_gu_swiglu_i8(
                    &self.l, rows, self.s.x8.ptr(), self.s.x8sc.ptr(), wg, wu, a8, asc,
                )?;
                self.xmx.mm_w8a8_packed(&self.l, rows, a8, asc, wd, so, false)?;
            }
            self.tick("d:shexp")?;
            return Ok(());
        }
        self.mm(&mw.gate_sh, x, sg, rows)?;
        self.mm(&mw.up_sh, x, su, rows)?;
        self.glue.swiglu(&self.l, sg, su, sg, rows, self.z.ff)?;
        self.mm(&mw.down_sh, sg, so, rows)?;
        self.launches += 1;
        Ok(())
    }

    /// PLE (forward.rs `ple`), Schicht 1. `pe` ist bereits geladen.
    fn ple(&mut self, rows: u32, spans: &[Span]) -> Result<(), E> {
        let m = self.m;
        let pw = m.catalog.layers[1].ple.as_ref().expect("PLE in Schicht 1");
        let s = &self.s;
        let (hc, pe, pk, pv, pq, gated, mut pn) = (s.hc.ptr(), s.pe.ptr(), s.pk.ptr(), s.pv.ptr(), s.pq.ptr(), s.gated.ptr(), s.pn.ptr());
        if let Some(v) = self.vf.as_ref().filter(|v| v.on) { pn = v.pn.ptr(); }
        self.mm(&pw.key, pe, pk, rows)?;
        self.mm(&pw.value, pe, pv, rows)?;
        self.glue.rmsnorm(&self.l, pk, self.w(&pw.norm_key), pk, rows, 4, self.z.h, self.z.s(), self.z.h, self.z.h)?;
        self.glue.rmsnorm(&self.l, hc, self.w(&pw.norm_query), pq, rows, 4, self.z.h, self.z.s(), self.z.h, self.z.h)?;
        self.glue.ple_gate(&self.l, pk, pq, pv, gated, rows, self.z.h)?;
        self.glue.rmsnorm(&self.l, gated, self.w(&pw.norm_conv), pn, rows, 4, self.z.h, self.z.s(), self.z.h, self.z.h)?;
        let wide = self.z.s();
        for s in spans {
            self.glue.conv4_silu(&self.l, 3, s.at(pn, wide), wide, s.st.ple(), self.w(&pw.conv1d), pw.conv1d.ty == Ty::BF16, s.at(hc, wide), wide,
                s.at(gated, wide), true, wide, s.rows)?;
        }
        self.launches += 5;
        Ok(())
    }

    /// q/k-Norm und RoPE für die Zeilen von `s`. Lange Textabschnitte nehmen cos/sin aus einer Tabelle, die alle Schichten teilen.
    #[allow(clippy::too_many_arguments)]
    fn norm_rope(&self, x: P, w: P, s: &Span, heads: u32, ndim: u32, row_stride: u32, head_stride: u32) -> Result<(), E> {
        if !self.s.rope_shared { return self.glue.norm_rope(&self.l, x, w, s.rows, heads, ndim, row_stride, head_stride, s.rope()); }
        self.glue.norm_rope_tab(&self.l, x, w, s.rows, heads, ndim, row_stride, head_stride, s.at(self.s.rope_tab.ptr(), 128))
    }

    /// Bilder annehmen: Kodierer und Verzeichnis. `pad`: Token, als das Bildzeilen im N-Gramm zählen.
    pub fn set_vision(&mut self, vit: Vit<'m>, images: Arc<Images>, pad: u32) -> Result<(), E> {
        if vit.dim != self.z.h as usize { return Err(format!("mmproj passt nicht zum Modell: Ausgabe {} statt {}", vit.dim, self.z.h).into()); }
        if pad >= VOCAB { return Err("Bildtoken".into()); }
        self.vision = Some(Vision { vit, images, pad, rows: None });
        Ok(())
    }
    /// Ob jede ID ein Token des Vokabulars oder eine bekannte Bildzeile ist.
    pub fn accepts(&self, ids: &[u32]) -> bool { ids.iter().all(|&id| id < VOCAB || self.vision.as_ref().is_some_and(|v| v.images.known(id))) }
    fn text_id(&self, id: u32) -> u32 { match &self.vision { Some(v) if is_image(id) => v.pad, _ => id } }
    /// Position der Zeilen ab Zelle `first`: laufend ab dem ersten Wert oder je Zeile aus der Tabelle.
    fn rope_at(&self, first: u32) -> (u32, P) {
        let table = self.rope_from.map_or(std::ptr::null(), |(f, t)| t.wrapping_byte_offset((first as isize - f as isize) * 12));
        (first.wrapping_add_signed(self.shift), table)
    }

    /// Fehlt noch ein kodiertes Bild aus `ids`?
    fn lacks_images(&self, ids: &[u32]) -> Result<bool, E> { Ok(match &self.vision { Some(v) => v.images.missing(ids)?.is_none_or(|m| !m.is_empty()), None => false }) }
    /// Kodiert die Bilder in `ids`, die noch nicht vorliegen. Vor dem Schritt aufrufen: Ein Fehler hier lässt die Folge unberührt.
    /// Der Kodierer leiht sich das Ende des Expertenpools; dessen Experten kommen danach bei Bedarf wieder aus dem RAM.
    /// Ohne Pool belegt er für diese Zeit eigenen Speicher.
    /// `false`: Ein Bild lässt sich nicht kodieren, oder seine Anfrage ist schon weg.
    pub fn encode_images(&mut self, ids: &[u32]) -> Result<bool, E> {
        let Some(v) = &self.vision else { return Ok(true) };
        let Some(todo) = v.images.missing(ids)? else { return Ok(false) };
        for (number, img) in todo {
            self.l.sync()?;
            let need = v.vit.bytes(img.rows * img.cols);
            let rows = if let Some(p) = &mut self.pool {
                let at = p.mem.p.size.checked_sub(need + 64).ok_or_else(|| format!("Bild braucht {} MB, der Expertenpool ist kleiner", need >> 20))? & !63;
                p.slots.vacate(at);
                unsafe { v.vit.encode(&self.l, (p.mem.ptr() as *mut c_void).wrapping_byte_add(at), &img)? }
            } else {
                // Der Server hält diesen Platz bei der Speicherplanung frei.
                let b = Buf::try_new(self.d, need)?;
                unsafe { v.vit.encode(&self.l, b.p.ptr, &img)? }
            };
            let Some(rows) = rows else { return Ok(false) };
            v.images.finish(number, rows);
        }
        Ok(true)
    }

    /// Token für die N-Gramme von `ids` samt der zwei davor. Bildzeilen zählen als Bildtoken, wie `input_ids` im Original.
    fn ple_ids(&self, prev: &[u32], ids: &[u32]) -> PlePart {
        let all: Vec<Option<u32>> = prev[prev.len().saturating_sub(2)..].iter().chain(ids).map(|&id| Some(self.text_id(id))).collect();
        let before = all.len() - ids.len();
        (all, before)
    }

    /// Wartet auf alles Eingereihte, auch nach einem abgebrochenen Schritt.
    pub(crate) fn idle(&self) -> Result<(), E> {
        if self.replaying { self.queue.sync()?; self.rec.sync()?; } else { self.l.sync()?; }
        Ok(())
    }

    /// Schritt abschließen: aufgezeichnete Liste schließen, ausführen, warten; sonst Liste synchronisieren.
    fn finish(&mut self) -> Result<(), E> {
        if self.replaying {
            if !self.submitted {
                self.l.close()?;
                self.queue.execute(&self.l)?;
            }
            self.submitted = false;
            self.queue.sync()?;
            std::mem::swap(&mut self.l, &mut self.rec);
            self.replaying = false;
        } else {
            self.l.sync()?;
        }
        Ok(())
    }

    pub fn device(&self) -> &Device { self.d }
}

// `accept` und jeder mit `?` abgebrochene Schritt hinterlassen laufende Arbeit. Erst warten, dann Felder freigeben.
impl Drop for Engine<'_> {
    fn drop(&mut self) {
        if let Err(e) = self.idle() {
            eprintln!("Engine-Drop: GPU-Arbeit nicht bestätigt beendet ({e}), Puffer bleiben belegt");
            crate::buf::keep_buffers();
        }
    }
}


/// Vorgabe des Draft-Kopfs (MTP-PLAN 3d): XeStratas `draft_vocab_en.bin` ∪ deutsche Ergänzung
/// (`tools/mtp/draft_vocab_de_add.txt`, eingebettet). `IKARUS_MTP_VOCAB=<Datei>` (int32-IDs) ersetzt die Vorgabe,
/// `IKARUS_MTP_VOCAB=voll` nimmt das ganze Vokabular; `IKARUS_MTP_VOCAB_EN` ändert den Pfad der en-Datei. Fehlt sie,
/// rechnet der Kopf über das ganze Vokabular (Hinweis auf stderr).
fn mtp_vocab_default(head: Option<&std::path::Path>) -> Result<Option<Vec<u32>>, E> {
    const EN: &str = "/path/to/draft_vocab_en.bin";
    const DE_ADD: &str = include_str!("../../../tools/mtp/draft_vocab_de_add.txt");
    let read = |f: &str| -> Result<Vec<u32>, E> {
        let b = std::fs::read(f).map_err(|e| format!("Draft-Vokabular {f}: {e}"))?;
        Ok(b.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect())
    };
    match std::env::var("IKARUS_MTP_VOCAB").ok().as_deref() {
        Some("voll") => return Ok(None),
        Some(f) => return read(f).map(Some),
        None => {}
    }
    // Ein eigener Kopf (Flash-Next) bringt seine Teilmenge mit.
    let en = std::env::var("IKARUS_MTP_VOCAB_EN").unwrap_or_else(|_| head.map_or(EN.into(), |p| p.join("draft_vocab.bin").to_string_lossy().into_owned()));
    let mut v = match read(&en) {
        Ok(v) => v,
        Err(e) => { eprintln!("MTP: {e}; Draft-Kopf über das ganze Vokabular"); return Ok(None); }
    };
    let line = DE_ADD.lines().find(|l| !l.starts_with('#') && !l.trim().is_empty()).unwrap_or("");
    v.extend(line.split(',').map(|x| x.trim().parse::<u32>()).collect::<Result<Vec<_>, _>>().map_err(|e| format!("de-Ergänzung: {e}"))?);
    v.sort_unstable();
    v.dedup();
    Ok(Some(v))
}

/// Standard für `att_split_from` (gemessen, siehe DECODE-PLAN.md).
const ATT_SPLIT_FROM: usize = 0;

/// Matrizen, die im Decode über `mm_decode_w8` laufen: hc_down, hc_up, Shared Expert (gate/up/down).
#[derive(Clone, Copy, PartialEq, Eq)]
enum DecodeW8 { Off, Shexp, All }

fn decode_w8_kind(name: &str, sel: DecodeW8) -> bool {
    let k = name.rsplit('.').nth(1).unwrap_or("");
    match sel {
        DecodeW8::Off => false,
        DecodeW8::Shexp => matches!(k, "ffn_gate_shexp" | "ffn_up_shexp" | "ffn_down_shexp"),
        DecodeW8::All => matches!(k, "hc_attn_down_inject" | "hc_ffn_down_inject" | "hc_attn_up" | "hc_ffn_up"
            | "ffn_gate_shexp" | "ffn_up_shexp" | "ffn_down_shexp"),
    }
}

/// Der Graph und seine Kernel sind auf genau diese Form zugeschnitten (Codex #106: moe_config.rs). Alles, was als Konstante
/// in Kerneln oder Puffergrößen steckt, muss hier stehen: Abweichungen ergäben sonst still falsche Werte oder Zugriffe
/// neben den Puffern.
fn check_shape(c: &ikarus_loader::catalog::Config, h: &ikarus_loader::ple::PleHash, ple_row: usize) -> Result<(), E> {
    let z = Shape::new(c.is_flash_next());
    let mut bad = Vec::new();
    let mut is = |what: &str, got: usize, want: usize| if got != want { bad.push(format!("{what} {got}, erwartet {want}")) };
    is("Hauptschichten", c.n_main(), z.layers);
    is("MTP-Schichten", c.n_nextn, usize::from(!z.flash));
    is("n_embd", c.n_embd, z.h as usize);
    is("n_vocab", c.n_vocab, VOCAB as usize);
    is("n_head", c.n_head, z.q as usize);
    is("n_head_kv", c.n_head_kv, 2);
    is("head_dim", c.head_dim, 256);
    is("n_expert", c.n_expert, z.experts as usize);
    is("n_expert_used", c.n_expert_used, z.top as usize);
    is("expert_ff", c.expert_ff, z.ff as usize);
    is("shared_ff", c.shared_ff, z.ff as usize);
    is("ssm_state", c.ssm_state, 128);
    is("ssm_inner", c.ssm_inner, z.inner() as usize);
    is("ssm_groups", c.ssm_groups, 16);
    is("ssm_heads", c.ssm_heads, z.v as usize);
    is("ssm_conv", c.ssm_conv, 4);
    is("hc_count", c.hc_count, 4);
    is("hc_rank", c.hc_rank, z.rank as usize);
    is("indexer.heads", c.idx_heads, 4);
    is("indexer.dim", c.idx_dim, 128);
    is("indexer.top_k", c.idx_top_k, 2048);
    is("rope_dims", c.rope_dims, 64);
    is("ple_dim", c.ple_dim, z.s() as usize);
    is("ple.ngram", h.ngram, 3);
    is("PLE-Bytes je Token", h.n_heads().saturating_mul(ple_row), if z.flash { 16 * 90 } else { 4096 });
    if c.rope_base != 1e7 { bad.push(format!("rope_base {}, erwartet 1e7", c.rope_base)); }
    if (c.rms_eps - 1e-6).abs() > 1e-9 { bad.push(format!("rms_eps {}, erwartet 1e-6", c.rms_eps)); }
    if c.ple_layers != [1] { bad.push(format!("ple.layers {:?}, erwartet [1]", c.ple_layers)); }
    // Jede vierte Hauptschicht ist QSA, der Rest GDN: Zustände, Zeigertabellen und `back` sind so bemessen. MTP ist QSA.
    let main = c.recurrent.iter().take(z.layers).enumerate().all(|(i, &r)| r == (i % 4 != 3));
    if !main || c.recurrent.iter().skip(z.layers).any(|&r| r) { bad.push("Folge der GDN- und QSA-Schichten, erwartet jede vierte QSA".into()); }
    if c.recurrent.iter().zip(&c.compress).take(z.layers).any(|(&r, &k)| !r && k != 4) { bad.push("compress_ratios der QSA-Schichten, erwartet 4".into()); }
    if bad.is_empty() { Ok(()) } else { Err(format!("Modellform nicht unterstützt: {}", bad.join("; ")).into()) }
}

/// Prüft, dass jede genutzte Projektion einen Kernel hat (vor dem ersten Lauf).
fn check_types(cat: &ikarus_loader::catalog::Catalog) -> Result<(), E> {
    let flash = cat.config.is_flash_next();
    // Zeilenkernel für IQ3_S, IQ4_NL und Q2_0 gibt es nur im Bau für Flash-Next.
    let more: &[Ty] = if flash { &[Ty::IQ3S, Ty::IQ4NL, Ty::Q2_0] } else { &[] };
    let dense = [Ty::Q8_0, Ty::Q4K, Ty::Q5K, Ty::Q6K, Ty::IQ4XS, Ty::BF16, Ty::F32].iter().chain(more).copied().collect::<Vec<_>>();
    let iq = [Ty::IQ3S, Ty::IQ2XXS, Ty::IQ2S, Ty::IQ2XS, Ty::IQ3XXS, Ty::IQ1M].iter().chain(&more[..if flash { 3 } else { 0 }]).copied().collect::<Vec<_>>();
    let mut bad = Vec::new();
    let mut want = |t: &Tensor, ok: &[Ty]| if !ok.contains(&t.ty) { bad.push(format!("{} {}", t.name, t.ty)) };
    // Diese Tensoren liest je ein fester Kernel ohne Typargument: Ein anderer Typ ergäbe still falsche Werte.
    let f32_only = [Ty::F32];
    want(&cat.token_embd, if flash { &[Ty::IQ3S] } else { &[Ty::BF16] });
    want(&cat.ple_table, if flash { &[Ty::IQ4NL] } else { &[Ty::BF16] });
    want(&cat.output_hc_norm, &f32_only);
    for t in [&cat.output, &cat.output_hc_up, &cat.output_hc_down] { want(t, &dense); }
    for ly in &cat.layers[..cat.config.n_main()] {
        for hc in [&ly.hc_attn, &ly.hc_ffn] { want(&hc.norm, &f32_only); want(&hc.up, &dense); want(&hc.down_inject, &dense); }
        match &ly.mixer {
            Mixer::Gdn(g) => { want(&g.qkv_gate, &dense); want(&g.beta_alpha, &dense); want(&g.out, &dense);
                if let Some(t) = &g.gate { want(t, &dense); }
                want(&g.conv1d, &[Ty::F32, Ty::BF16]);
                for t in [&g.a, &g.dt_bias, &g.norm] { want(t, &f32_only); }
            }
            Mixer::Qsa(q) => {
                for t in [&q.q, &q.k, &q.v, &q.out, &q.indexer.q_proj, &q.indexer.k_proj] { want(t, &dense); }
                for t in [&q.q_norm, &q.k_norm, &q.indexer.q_norm, &q.indexer.k_norm] { want(t, &f32_only); }
            }
        }
        let mo = &ly.moe;
        want(&mo.shared_router, &f32_only);
        for t in [&mo.router, &mo.gate_sh, &mo.up_sh, &mo.down_sh] { want(t, &dense); }
        for t in [&mo.gate_exps, &mo.up_exps, &mo.down_exps] { want(t, &iq); }
        if mo.gate_exps.ty != mo.up_exps.ty { want(&mo.up_exps, &[mo.gate_exps.ty]); }
        if let Some(p) = &ly.ple {
            want(&p.key, &dense); want(&p.value, &dense);
            want(&p.conv1d, &[Ty::F32, Ty::BF16]);
            for t in [&p.norm_conv, &p.norm_key, &p.norm_query] { want(t, &f32_only); }
        }
    }
    if bad.is_empty() { Ok(()) } else { Err(format!("ohne Kernel: {}", bad.join(", ")).into()) }
}

/// Entpackt die IQ3_S-Zeilen von `token_embd` für `ids` nach f32.
fn unpack_embedding(t: &Tensor, packed: &[u8], ids: &[u32], out: &mut [u8]) -> Result<(), E> {
    let row = t.dims[0] as usize;
    let bytes = row / 256 * 110;
    if ids.iter().any(|&id| (id as usize + 1) * bytes > packed.len()) { return Err("Token-ID außerhalb des Vokabulars".into()); }
    on_threads(&mut out[..ids.len() * row * 4], row * 4, 64, |at, out| for (&id, o) in ids[at..].iter().zip(out.chunks_exact_mut(row * 4)) {
        let w = &packed[id as usize * bytes..][..bytes];
        for (b, o) in w.as_chunks::<110>().0.iter().zip(o.chunks_exact_mut(1024)) {
            for (o, v) in o.as_chunks_mut::<4>().0.iter_mut().zip(ikarus_decode::reference::dequant_iq3_s_block(b)) { *o = v.to_le_bytes(); }
        }
    });
    Ok(())
}

fn put_rows(out: &mut [u8], rows: &[f32]) { for (o, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(rows) { *o = v.to_le_bytes(); } }

/// Hash-Kontext der PLE: die letzten 2 Token.
fn ple_tail(v: &[u32]) -> &[u32] { &v[v.len().saturating_sub(2)..] }

#[cfg(test)]
mod tests {
    use super::*;
    use ikarus_kv::Token;
    use ikarus_loader::model::LoadOptions;

    /// Nur Kopfdaten der echten Modelldatei, keine Karte. Ohne Datei übersprungen.
    #[test]
    fn unsupported_shapes_and_types_are_rejected() {
        let p = std::path::Path::new("/path/to/models/Qwen4-35B-A3B/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf");
        if !p.exists() { eprintln!("übersprungen: Modelldatei fehlt"); return; }
        let ds = ikarus_loader::Dataset::open(p).unwrap();
        let cat = ikarus_loader::catalog::Catalog::build(&ds).unwrap();
        let h = ikarus_loader::ple::PleHash::from_dataset(&ds).unwrap();
        check_shape(&cat.config, &h, 256).unwrap();
        check_types(&cat).unwrap();
        type C = ikarus_loader::catalog::Config;
        let edits: [(&str, fn(&mut C)); 9] = [("n_vocab", |c| c.n_vocab += 64), ("n_head", |c| c.n_head = 8), ("head_dim", |c| c.head_dim = 128),
            ("ssm_heads", |c| c.ssm_heads = 16), ("rope_base", |c| c.rope_base = 1e6), ("rms_eps", |c| c.rms_eps = 1e-5),
            ("GDN- und QSA-Schichten", |c| c.recurrent[0] = false), ("compress", |c| c.compress[3] = 8), ("ple.layers", |c| c.ple_layers = vec![2])];
        for (what, f) in edits {
            let mut c = cat.config.clone();
            f(&mut c);
            let e = check_shape(&c, &h, 256).expect_err(what).to_string();
            assert!(e.contains(what), "{what}: {e}");
        }
        assert!(check_shape(&cat.config, &h, 128).is_err(), "PLE-Zeilenlänge");
        let edits: [(&str, fn(&mut ikarus_loader::catalog::Catalog)); 4] = [("token_embd", |c| c.token_embd.ty = Ty::F16), ("per_layer_token_embd", |c| c.ple_table.ty = Ty::Q8_0),
            ("hc_attn_norm", |c| c.layers[0].hc_attn.norm.ty = Ty::BF16),
            ("ssm_conv1d", |c| if let Mixer::Gdn(g) = &mut c.layers[0].mixer { g.conv1d.ty = Ty::F16 })];
        for (what, f) in edits {
            let mut c = cat.clone();
            f(&mut c);
            let e = check_types(&c).expect_err(what).to_string();
            assert!(e.contains(what), "{what}: {e}");
        }
    }

    /// Codex' PREFILL_SYNTHETIC_PREFIX-Fall: 2048 synthetische KV-Zeilen und Indexschlüssel,
    /// GDN/Faltungen auf null. Die vier neuen Tokens überschreiten mit 513 Gruppen die
    /// 512er-Grenze und müssen die CPU-Referenz (evidence/sparse-b70.txt) treffen.
    #[test]
    #[ignore]
    fn synthetic_prefix_2048_exact() {
        let path = std::env::var("IKARUS_GGUF").unwrap_or_else(|_| {
            "/path/to/models/Qwen4-35B-A3B/\
             Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
                .into()
        });
        let m = Model::load(&LoadOptions::new(path)).expect("Modell laden");
        let mut e = Engine::new(&m, 4, 2052, Mode::Exact).expect("Engine");
        let prefix = 2048usize;
        let mut tokens = vec![0u8; prefix * KV_TOKEN];
        for (t, row) in tokens.as_chunks_mut::<KV_TOKEN>().0.iter_mut().enumerate() {
            let a: [[f32; 256]; 2] = std::array::from_fn(|h| {
                std::array::from_fn(|d| ((t * 13 + d * 17 + h) % 71) as f32 / 35. - 1.)
            });
            let token = Token::encode(&a, &a).unwrap();
            row.copy_from_slice(token.bytes());
        }
        // Nonzero fixture values are normal binary16 numbers in [1/26, 1] by magnitude.
        fn fixture_half(v: f32) -> u16 {
            if v == 0.0 { return 0; }
            assert!((0.03..=1.0).contains(&v.abs()));
            let bits = v.abs().to_bits();
            let rounded = bits + 0xfff + ((bits >> 13) & 1);
            ((v.to_bits() >> 16) as u16 & 0x8000) | ((rounded >> 13) - (112 << 10)) as u16
        }
        let mut packed = vec![0u16; 512 * 128];
        for g in 0..512 {
            for d in 0..128 {
                let v = ((g * 31 + d * 17) % 53) as f32 / 26. - 1.;
                packed[(g / 16) * 2048 + d * 16 + (g % 16)] = fixture_half(v);
            }
        }
        for slot in 0..10 {
            e.st.kv_tokens[slot].put(&e.l, &tokens);
            e.st.index_keys[slot].put(&e.l, &packed);
        }
        e.pos = prefix;
        e.previous = vec![16, 28];
        let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
        let ids = [16u32, 10, 16, 28];
        let t = std::time::Instant::now();
        let out = e.step(&mut ring, &ids, true).expect("step").expect("logits");
        println!("synthetic prefix 2048: {:.1} ms, {} Starts", t.elapsed().as_secs_f64() * 1e3, e.launches);
        let mut rank: Vec<usize> = (0..out.logits.len()).collect();
        rank.sort_unstable_by(|&a, &b| out.logits[b].total_cmp(&out.logits[a]));
        let top: Vec<(usize, f32)> = rank[..5].iter().map(|&i| (i, out.logits[i])).collect();
        println!("top5 {top:?}");
        let reference = [(10992usize, 17.192528f32), (17, 16.954205), (16, 15.956539),
            (18, 15.685108), (9616, 14.717284)];
        assert_eq!(top[0].0, 10992, "Top-1 {top:?}");
        let worst = reference.iter().map(|&(id, v)| (out.logits[id] - v).abs()).fold(0f32, f32::max);
        println!("max |Δ| über Referenz-Top5 {worst:.2e}");
        assert!(worst < 1e-5, "Logitabweichung {worst}");
    }
}
