//! Mistral 5 Nano (nemochonk): eigener Rechenweg, Expertenpool und Speicherwachstum wie bei Flash-Next.
//! Kernel: `ikarus-decode/kernels/nano.cl` (1 bis 8 Zeilen, FP32) und `ikarus-prefill/kernels/nano.cl` (Abschnitte, XMX).
//!
//! - Router und Experten lesen die Ströme vor dem Mixer derselben Schicht. Der Router läuft darum zuerst, und fehlende Experten
//!   lädt die Copy-Engine, während der Mixer rechnet.
//! - DeltaProduct: ein bestätigter Zustand je Folge und gemeinsame Plätze für die offenen Prüfzeilen.
//! - KV in 4 Bit, Index in FP16. Beide wachsen in Schritten von 4096 Token auf Kosten des Expertenpools.
use super::experts::{Pool, PoolStats};
use super::{grow, Shape, DRIVER_LATER, E, P};
use crate::{buf::Buf, images::{BAD_IMAGE, Images, is_image}};
use super::workers::Workers;
use ikarus_cpu::{nano::BYTES as MX, pool::Model as Form};
use ikarus_l0::{CmdList, Event, EventPool, HostBuf, Kernel, Module};
use ikarus_loader::{nano::{Mat, NanoModel}, nemochonk::{FfnKind, Mixer}, offload::UNIT};
use ikarus_prefill::{flash_gemm::FlashGemm, nano::{NanoKernels, TILE_ROWS}, pixtral::Pixtral};
use ikarus_sampler::Noise;
use std::{cell::{Cell, RefCell}, collections::{HashMap, VecDeque}, ffi::c_void, sync::Arc, time::Instant};

const H: usize = 3072;
const V: usize = 262_144;
const TOP: usize = 10;
/// Schwelle von `set_sure`: So viel Aussicht muss eine Kette haben. Eine weitere Zeile kostet rund ein Fünftel einer Runde.
const SURE: f32 = 0.22;
/// Zeilen des Kopfs, über die Vorschläge laufen: die häufigen Token aus Deutsch, Englisch und Code (`tools/mtp`), rund 98 % der Texte.
const PICK: usize = 65_536;
const PICKED: &[u8] = include_bytes!("../../../../tools/mtp/draft_vocab_nano.bin");
/// Kopf in zwei Stufen: Token je Abschnitt des Vokabulars, Zahl der Kandidaten daraus (mindestens, höchstens), Zahl der Werte im Ergebnis.
const SECTION: usize = 16_384;
const CUT: (usize, usize) = (256, 384);
pub const BEST: usize = 64;
/// So weit muss der letzte gebrauchte Wert über der Schwelle jedes Abschnitts liegen. Gemessen am 26.12.2026 auf der B70 über 16 000 Stellen
/// (4 Texte, `nano_check kopf` mit `NANO_MARGIN=-1e9`): größter einseitiger Top-2000-Fehler 1,695 (Median 0,855), bei `MARGIN = 1,5` 0 Verluste
/// und kleinster Puffer `gap - fehler_einseitig_2000` je durchgelassener Zeile 0,408 (höchster Verlust-`gap` ohne Schwelle: 0,355).
/// Entscheid operator (26.12.2026, #2097): 1,5 bleibt. Reicht der Abstand nicht, rechnet der ganze Kopf.
const MARGIN: f32 = 1.5;
/// Optionaler Schalter `NANO_MARGIN` für Auswertungen (Standard bleibt `MARGIN`, nicht-finite Werte ignoriert).
fn head_margin() -> f32 {
    static VAL: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| std::env::var("NANO_MARGIN").ok().and_then(|v| v.parse::<f32>().ok()).filter(|v| v.is_finite()).unwrap_or(MARGIN))
}
const EXPERTS: usize = 512;
const LATENT: usize = 768;
const FF: usize = 4096;
/// Spalten der verbundenen Projektionen: DeltaProduct, davon gefaltet; Attention.
const DP: usize = 18528;
const CONV: usize = 16896;
const AT: usize = 4752;
/// Zeilen des Indexers, die die Attention höchstens sieht.
const SEEN: usize = 2048;
const HISTORY: usize = 12 * CONV * 4;
const STATE: usize = 24 * 64 * 128 * 4;
/// Zeilen eines Prüffensters (bis LANES, 12-Einträge-Ring schützt pos-3..pos-1 bei vollem Abbruch).
pub const WINDOW: usize = 8;
/// Höchste Zahl an Folgen in einem gemeinsamen MTP-Entwurf (`nano_head_pick_1..4`).
const DRAFT_SLOTS: usize = 4;
/// Zeilen aller Fenster, die zusammen rechnen.
pub const LANES: usize = 8;
/// Zeilen eines kurzen Durchgangs.
pub const SHORT: usize = 512;

/// Fenster einer Folge: `rows` Token ab `pos`, in den gemeinsamen Puffern ab Zeile `at`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Win { s: usize, pos: usize, at: usize, rows: usize }
/// Ein Prefill-Durchgang über Abschnitte mehrerer Folgen. Er hält zwischen zwei Schichten an, damit die anderen Folgen weiter antworten.
struct Pass { ws: Vec<Win>, /** Logits der letzten Zeile gesucht. */ last: Vec<bool>, /** Nächste Schicht. */ layer: usize }
/// Ein Auftrag für `Nano::prefill`: Folge, Position, Token und ob die letzte Zeile Logits braucht.
pub type Job<'a> = (usize, usize, &'a [u32], bool);
/// Zeilen je Aufruf der Prefill-Kernel. Längere Abschnitte laufen in Teilen, nur die Experten rechnen am Stück.
const PART: usize = 2048;
/// So viele Experten je Schicht behält der Pool mindestens.
const POOL_MIN: usize = 150;

#[derive(Clone, Copy)]
enum A { P(P), U(usize), F(f32), /** Lokaler Speicher in Bytes. */ L(usize), /** Plätze der Experten. */ At([u64; 8]), /** Verbraucher von vier Experten. */ W([u32; 16]), /** Plätze von bis zu 16 Paaren und ihre Verbraucher. */ Pairs([u64; 16]), One([u32; 16]) }

/// Ausgabe von `gemv`: unverändert, gekappte ReLU² oder verschränkt für die Expertenkernel.
#[derive(Clone, Copy)]
enum Out { Plain = 0, Relu = 1, Turned = 2 }

/// `gemv` in Q8 für ein bis acht Zeilen.
const Q8: [&str; LANES] = ["nano_gemv_q8", "nano_gemv_q8_2", "nano_gemv_q8_3", "nano_gemv_q8_4", "nano_gemv_q8_5", "nano_gemv_q8_6", "nano_gemv_q8_7", "nano_gemv_q8_8"];
/// So viele Zeilen der großen Matrix laufen neben dem Router, das dauert etwa so lange wie er.
const FIRST: usize = 2048;
const MAIN: usize = 0;
const EXPERT: usize = 1;
/// Zwei Ketten in einer freien Liste. Jeder Befehl wartet auf den davor in seiner Kette und meldet sich selbst. Zwei geordnete Listen
/// tun das nicht: Dort wartet der Treiber auf alles, was auf der Engine läuft.
struct Chains {
    l: CmdList, events: Vec<Event>, _pool: EventPool,
    /// Das nächste Ereignis im Ring, je Kette das letzte, und die Kette für `Nano::run`.
    used: Cell<usize>, last: [Cell<usize>; 2], on: Cell<Option<usize>>,
}
impl Chains {
    /// Weit mehr als zwei Schritte brauchen: Ein Ereignis kommt erst wieder dran, wenn sein Schritt lange fertig ist.
    const MOST: u32 = 4096;
    fn new(d: &ikarus_l0::Device) -> Result<Self, E> {
        let pool = d.timed_event_pool(Self::MOST)?;
        let events = (0..Self::MOST).map(|i| pool.event(i)).collect::<Result<_, _>>()?;
        Ok(Chains { l: d.compute_list(false)?, events, _pool: pool, used: Cell::new(0), last: Default::default(), on: Cell::new(None) })
    }
    /// Das nächste freie Ereignis wird das letzte der Kette.
    fn next(&self, chain: usize) -> Result<&Event, E> {
        let i = self.used.get();
        self.used.set((i + 1) % self.events.len());
        self.last[chain].set(i);
        // Erst hier und nicht alle zu Beginn: So arbeitet die Karte währenddessen.
        self.events[i].reset()?;
        Ok(&self.events[i])
    }
    fn last(&self, chain: usize) -> &Event { &self.events[self.last[chain].get()] }
    fn launch(&self, chain: usize, k: &Kernel, groups: [u32; 3]) -> Result<(), E> {
        // SAFETY: Zurückgesetzt wird ein Ereignis erst nach einer Runde im Ring, Schritte davor sind dann synchronisiert.
        unsafe { self.l.after(self.last(chain)); self.l.signal(self.next(chain)?) };
        Ok(self.l.launch(k, groups)?)
    }
}
/// Ein Stück Arbeit der Expertenkette.
#[derive(Clone, Copy)]
enum Piece { Latent, /** Teil, zweite Hälfte. */ Mx(usize, bool) }
/// Teile der Experten im VRAM. Sie warten nicht aufeinander, dazwischen passen Schritte der Hauptkette.
const PARTS: usize = 3;
/// Ein Experte im VRAM mit bis zu vier Stellen, die ihn brauchen.
struct Entry { place: u32, who: [u32; 4] }
/// Zur Tabelle der gewählten Experten: zuerst `here` Einträge, die schon im VRAM lagen, dann `late`. `second`: Beginn der zweiten Matrix.
#[derive(Clone, Copy, Default)]
struct Picked { name: &'static str, here: usize, late: usize, second: usize, layer: usize, rows: usize }


#[derive(Clone, Copy)]
struct Hc { read: P, mix: P, write: P }
enum Mix { Dp { w: Mat, conv: P, dt: P, a: P, norm: P }, At { w: Mat, q: Option<Mat>, iq: Mat, qn: P, qb: P, kn: P, kb: P, kv: usize } }
struct MoeW { idx: usize, read: P, norm: P, router: Mat, bias: P, ld: Mat, lu: Mat, us: Mat, ds: Mat, lnorm: P }
enum Ff { None, Dense { up: Mat, down: Mat }, Moe(MoeW) }
struct Layer { norm: P, hc: Option<Hc>, mix: Mix, out: Mat, ffn_norm: P, ffn_hc: Option<Hc>, ffn: Ff }

/// Pro Folge bleibt eine Matrix bestätigt. Nur eine Gruppe mit insgesamt
/// höchstens LANES Zeilen darf gleichzeitig auf Annahme warten.
struct DpPlaces {
    current: Vec<usize>,
    spare: Vec<usize>,
}
impl DpPlaces {
    fn new(slots: usize) -> Self {
        let count = slots + LANES.min(slots * WINDOW);
        assert!(count <= 16);
        Self { current: (0..slots).collect(), spare: (slots..count).collect() }
    }
    fn stride(&self) -> usize { (self.current.len() + self.spare.len()) * STATE }
    // Vier Bits pro Ziel. Kurze Eingaben ohne Rücknahme bleiben an Ort und Stelle,
    // auch wenn andere Folgen ihre Prüfplätze noch benötigen.
    fn targets(&self, w: &Win, verify: bool) -> usize {
        (0..w.rows).fold(0, |word, j| {
            let dest = if verify { self.spare[w.at + j] } else { self.current[w.s] };
            word | (dest << (4 * j))
        })
    }
    fn accept(&mut self, w: &Win, keep: usize) {
        if keep > 0 {
            std::mem::swap(&mut self.current[w.s], &mut self.spare[w.at + keep - 1]);
        }
    }
}

/// Zustand einer Folge.
struct Seq<'m> {
    /// Je DeltaProduct-Schicht ein eigener Faltungsring.
    dp: Buf<'m>,
    /// Je Attention-Schicht (MTP zuletzt) K, V, Indexschlüssel.
    kv: Vec<[Buf<'m>; 3]>,
    /// Ausgang der letzten Zeile nach der Norm, Eingang des nächsten Vorschlags. Gültig ist Platz `side`, der andere nimmt den nächsten auf.
    h0: [Buf<'m>; 2],
    side: usize,
    pos: usize, cap: usize,
    /// So viele Zeilen des MTP-KV stimmen: `pos` - 1, oder `pos`, wenn der Vorschlag die letzte schon geschrieben hat.
    mtp: usize,
    /// Offenes Prüffenster.
    open: Option<Win>,
    /// Siehe `next_noise`.
    noise: Option<Noise>,
}

/// Abbild einer Folge im RAM.
pub struct Snapshot<'m> {
    d: &'m ikarus_l0::Device, data: HostBuf, pos: usize, full: bool,
    /// Die Übertragung schlug fehl: nie wieder benutzen und nicht freigeben, die Karte könnte noch schreiben.
    lost: bool,
}
impl Snapshot<'_> {
    pub fn bytes(&self) -> usize { self.data.size }
    pub fn data(&self) -> &[u8] { self.data.as_slice() }
}
impl Drop for Snapshot<'_> { fn drop(&mut self) { if !self.lost { let _ = unsafe { self.d.free(self.data.ptr as _) }; } } }

pub struct Nano<'m> {
    pub m: &'m NanoModel,
    /// Alles der Reihe nach.
    l: CmdList,
    /// Die Schichten im Decode: zwei Ketten nebeneinander.
    chains: Chains,
    k: HashMap<&'static str, Kernel>,
    gemm: FlashGemm, fast: NanoKernels,
    layers: Vec<Layer>,
    pool: Pool<'m>,
    seqs: Vec<Seq<'m>>,
    states: Buf<'m>,
    places: DpPlaces,
    room: grow::Budget,
    /// Je MoE-Schicht: Router fertig (Prefill), fehlende Experten kopiert.
    routed: Vec<Event>, loaded: Vec<Event>, _events: EventPool,
    /// Was die Expertenkette noch zu starten hat.
    workers: Option<Workers>,
    todo: RefCell<VecDeque<Piece>>, picked_now: Cell<Picked>, table: Vec<Entry>, /** Ereignis des ersten Stücks aus `open`, auf das der Mixer noch warten muss. */ first: Cell<Option<usize>>,
    /// Letztes Ereignis je Teil, `Piece::Latent` setzt alle.
    parts: Cell<[usize; PARTS]>,
    ctx: usize, rows: usize, i4: bool, /** Indexschlüssel in INT8 statt FP16 (`IKARUS_NANO_INDEX8=1`). */ ix8: bool, mtp: bool, sure: f32,
    eps: f32, leps: f32, scale: f32,
    /// Je Spur, kurz und lang, der angehaltene Durchgang und was er über die Pause behält: Ströme und Token. Während er rechnet, stehen
    /// sie in `x3` und `emb`.
    pass: [Option<Pass>; 2], own: [(Buf<'m>, HostBuf); 2],
    // Arbeitsspeicher, Decode und Prefill teilen ihn sich. Von Schicht zu Schicht bleiben nur `x3` und `emb`.
    x3: Buf<'m>, xs: Buf<'m>, x: Buf<'m>, xa: Buf<'m>, a: Buf<'m>, lat: Buf<'m>, gw: Buf<'m>, eo: Buf<'m>, h: Buf<'m>, w: Buf<'m>, pr: Buf<'m>, co: Buf<'m>, o: Buf<'m>,
    y: Buf<'m>, y2: Buf<'m>, z: Buf<'m>, sel: Buf<'m>, lo: Buf<'m>, best: Buf<'m>, pick: Buf<'m>, high: Buf<'m>, one: Buf<'m>, mid: Buf<'m>, y3: Buf<'m>,
    emb: HostBuf, ids_h: HostBuf, out_h: HostBuf,
    /// `IKARUS_SPANNEN=DATEI`: Zeitstempel der Karte für jede 16. Prüfung, je Zeile Runde, Zeilen, Liste, Start, Ende, angehängt (ns), Name.
    spans: Option<(std::fs::File, usize)>,
    /// Die `BEST` höchsten Logits je Zeile der offenen Prüffenster. Leer: `lo` hält alle.
    near: Vec<Vec<(u32, f32)>>,
    /// Gemessener Abstand `v[BEST - 1] - edge` je Zeile des letzten `head()`-Aufrufs (auch bei Rückfall).
    head_gaps: Vec<f32>,
    picked: Vec<u32>, used_w: usize, broken: bool,
    /// Bildkodierer, Verzeichnis der Bilder und das Token, das für eine Bildzeile steht.
    vision: Option<(Pixtral<'m>, Arc<Images>, u32)>,
    _m: Module,
}

const KERNELS: &[&str] = &["nano_embed", "nano_gemv_q8", "nano_gemv_q8_2", "nano_gemv_q8_3", "nano_gemv_q8_4", "nano_gemv_q8_5", "nano_gemv_q8_6", "nano_gemv_q8_7", "nano_gemv_q8_8",
    "nano_head_pick", "nano_head_pick_2", "nano_head_pick_3", "nano_head_pick_4", "nano_gemv_b16", "nano_gemv_b16_2", "nano_gemv_b16_3", "nano_gemv_b16_4", "nano_gemv_b16_5", "nano_gemv_b16_6", "nano_gemv_b16_7", "nano_gemv_b16_8",
    "nano_gemv_mx", "nano_gemv_mx_4", "nano_down_columns", "nano_rms", "nano_layernorm", "nano_hc_write", "nano_add", "nano_put",
    "nano_dp_step", "nano_dp_out", "nano_q_turn", "nano_attn_score", "nano_attn_out", "nano_ix_score", "nano_ix_top", "nano_route", "nano_top1", "nano_head_pack", "nano_head_high", "nano_head_high_2", "nano_head_high_3", "nano_head_high_4", "nano_head_high_5", "nano_head_high_6", "nano_head_high_7", "nano_head_high_8", "nano_head_cut", "nano_head_exact", "pre_unpack_q8", "pre_unpack_b16", "pre_norm", "pre_layernorm",
    "pre_pack", "pre_hc_write", "pre_dp_mix", "pre_dp_hist", "pre_dp_out", "pre_kv_put", "pre_ix_key", "pre_ix_score", "pre_pack_tiles"];

fn up(p: P, floats: usize) -> P { p.wrapping_byte_add(floats * 4) }
fn half(p: P, values: usize) -> P { p.wrapping_byte_add(values * 2) }
/// Zeilen aller Fenster.
fn lanes(ws: &[Win]) -> usize { ws.last().map_or(0, |w| w.at + w.rows) }
/// Die Fenster innerhalb der Zeilen `from..from + n`, `at` gezählt ab `from`.
fn within(ws: &[Win], from: usize, n: usize) -> impl Iterator<Item = Win> + '_ {
    ws.iter().filter_map(move |w| {
        let (a, b) = (w.at.max(from), (w.at + w.rows).min(from + n));
        (a < b).then(|| Win { s: w.s, pos: w.pos + a - w.at, at: a - from, rows: b - a })
    })
}

/// Bytes für K oder V von `n` Positionen.
fn kv_bytes(n: usize, i4: bool) -> usize { if i4 { n.div_ceil(16) * 2112 } else { n * 1024 } }
fn index_bytes(n: usize, ix8: bool) -> usize { n.div_ceil(16) * if ix8 { 2112 } else { 4096 } }

impl<'m> Nano<'m> {
    /// `rows`: längster Abschnitt. `room`: freier VRAM abzüglich Reserve. `i4` aus: KV in FP32, nur zum Prüfen gegen die Referenz.
    pub fn new(m: &'m NanoModel, rows: usize, ctx: usize, slots: usize, i4: bool, room: impl Fn() -> Result<usize, String> + Send + Sync + 'static) -> Result<Self, E> {
        let c = &m.catalog.config;
        let form = [c.n_embd, c.n_vocab, c.n_head, c.head_dim, c.n_expert, c.n_expert_used, c.latent, c.ssm_heads, c.ssm_state, c.ssm_inner, c.idx_heads, c.idx_dim, c.idx_top_k, c.hc_count];
        if form != [H, V, 16, 256, EXPERTS, TOP, LATENT, 24, 128, 1536, 4, 128, SEEN, 3] || c.n_nextn != 1 || !c.expert_norm { return Err(format!("Nano: Form {form:?} nicht unterstützt").into()); }
        if !(64..=16384).contains(&rows) || !rows.is_multiple_of(8) || ctx == 0 || ctx > 262_144 || !(1..=8).contains(&slots) { return Err("Nano: rows 64..16384 in Achterschritten, ctx bis 262144, slots 1..8".into()); }
        let d = &m.device;
        let ix8 = i4 && std::env::var("IKARUS_NANO_INDEX8").as_deref() == Ok("1");
        let module = d.module_native(if ix8 { include_bytes!(concat!(env!("OUT_DIR"), "/nano_i4_ix8.bin")) } else if i4 { include_bytes!(concat!(env!("OUT_DIR"), "/nano_i4.bin")) } else { include_bytes!(concat!(env!("OUT_DIR"), "/nano_f32.bin")) })?;
        let k = KERNELS.iter().map(|&n| Ok((n, module.kernel(n)?))).collect::<Result<HashMap<_, _>, E>>()?;
        let l = d.compute_list(true)?;
        let (mut kv, mut idx) = (0, 0);
        let layers: Vec<Layer> = m.catalog.layers.iter().map(|t| {
            let w = |n: &str| m.layer(t.index, n);
            let hc = |s: &str| Hc { read: w(&format!("{s}.read")).ptr, mix: w(&format!("{s}.mix")).ptr, write: w(&format!("{s}.write")).ptr };
            let mtp = t.nextn.is_some();
            let mix = match &t.mixer {
                Mixer::DeltaProduct(_) => Mix::Dp { w: w("dp"), conv: w("conv").ptr, dt: w("dt").ptr, a: w("a").ptr, norm: w("dp_norm").ptr },
                Mixer::Attention(_) => { kv += 1; Mix::At { w: w(if mtp { "kvi" } else { "at" }), q: mtp.then(|| w("q")), iq: w("iq"), qn: w("qn").ptr, qb: w("qb").ptr, kn: w("kn").ptr, kb: w("kb").ptr, kv: kv - 1 } }
            };
            let ffn = match t.ffn.as_ref().map(|f| &f.kind) {
                None => Ff::None,
                Some(FfnKind::Dense { .. }) => Ff::Dense { up: w("up"), down: w("down") },
                Some(FfnKind::Moe(_)) => { idx += 1; Ff::Moe(MoeW { idx: idx - 1, read: if mtp { std::ptr::null() } else { w("moe.read").ptr }, norm: w("moe.norm").ptr, router: w("router"), bias: w("bias").ptr, ld: w("ld"), lu: w("lu"), us: w("us"), ds: w("ds"), lnorm: w("lnorm").ptr }) }
            };
            let some = t.ffn.is_some();
            Layer { norm: w("mixer.norm").ptr, hc: (!mtp).then(|| hc("mixer")), mix, out: w("out"), ffn_norm: if some { w("ffn.norm").ptr } else { std::ptr::null() }, ffn_hc: (some && !mtp).then(|| hc("ffn")), ffn }
        }).collect();
        let part = rows.min(PART);
        let dev = |bytes: usize| Buf::try_new(d, bytes);
        let host = |bytes: usize| d.alloc_host(bytes, 4096);
        let dps = c.n_main() - (kv - 1);
        let start = ctx.min(grow::FLOOR);
        let places = DpPlaces::new(slots);
        let states = dev(dps * places.stride())?;
        let mut seqs = Vec::new();
        for _ in 0..slots {
            let kv = (0..kv).map(|_| Ok([Buf::prefix(d, kv_bytes(ctx, i4), kv_bytes(start, i4))?, Buf::prefix(d, kv_bytes(ctx, i4), kv_bytes(start, i4))?, Buf::prefix(d, index_bytes(ctx, ix8), index_bytes(start, ix8))?])).collect::<Result<Vec<_>, E>>()?;
            seqs.push(Seq { dp: dev(dps * HISTORY)?, kv, h0: [dev(H * 4)?, dev(H * 4)?], side: 0, pos: 0, cap: start, mtp: 0, open: None, noise: None });
        }
        let ev = d.event_pool(2 * idx as u32)?;
        let events = |from: usize| (0..idx).map(|i| ev.event((from + i) as u32)).collect::<Result<Vec<_>, _>>();
        let (routed, loaded) = (events(0)?, events(idx)?);
        let own = |rows: usize| Ok::<_, E>((dev(rows * 3 * H * 4)?, host(rows * H * 4)?));
        let own = [own(SHORT.min(rows))?, own(rows)?];
        let (x3, xs, lat, gw, eo, h) = (dev(LANES * 3 * H * 4)?, dev(rows * H * 4)?, dev(rows * 1280 * 4)?, dev(rows * TOP * 4)?, dev(rows * TOP * LATENT * 4)?, dev((rows + 1) * H * 4)?);
        let (x, xa, a, o) = (dev(part * H * 4)?, dev(part * H * 2)?, dev(part * 6144 * 2)?, dev(part * 1536 * 4)?);
        let (w, pr, co) = (dev(192 << 20)?, dev(part * DP * 4)?, dev((part * CONV * 4).max(64 << 20))?);
        let (y, y2, z, sel) = (dev(part * FF * 4)?, dev(part * FF * 4)?, dev(LANES * 12288 * 4)?, dev(part * SEEN * 4)?);
        let (lo, best, one, mid, y3) = (dev(LANES * V * 4)?, dev(LANES * 16)?, dev(64)?, dev(LANES * TOP * FF * 4)?, dev(LANES * H * 4)?);
        let (emb, ids_h, out_h) = (host(LANES * H * 4)?, host(idx * LANES * TOP * 4)?, host(LANES * V * 4)?);
        one.put(&l, &[1f32; 16]);
        let picked: Vec<u32> = (0..V as u32).filter(|&i| PICKED[i as usize / 8] >> (i % 8) & 1 == 1).collect();
        if picked.len() != PICK { return Err("Nano: Tokenliste der Vorschläge".into()); }
        let pick = dev(PICK * 4)?;
        pick.put(&l, &picked);
        let high = dev(V * H / 2)?;
        let pack = &k["nano_head_pack"];
        pack.group_size(64, 1, 1)?;
        pack.ptr(0, m.mat("head").ptr)?;
        pack.ptr(1, high.ptr())?;
        pack.arg(2, H as u32)?;
        l.launch(pack, [H as u32 / 128, V as u32, 1])?;
        l.sync()?;
        let z_ = Shape { h: H as u32, layers: idx, rank: 0, experts: EXPERTS as u32, top: TOP as u32, ff: FF as u32, v: 0, q: 0, flash: true };
        let bytes = room()?.checked_sub(DRIVER_LATER).ok_or("Nano: kein VRAM für Experten")?;
        let mut pool = Pool::new(d, &m.arena, &z_, rows, bytes)?;
        if pool.copy.is_none() { return Err("Nano: keine Copy-Engine".into()); }
        pool.least = POOL_MIN.min(pool.most);
        pool.slots.share();
        pool.slots.tile = TILE_ROWS;
        let workers = Workers::from_env(d, LANES, TOP, LATENT)?;
        if workers.is_some() && (0..idx).any(|i| m.arena.shape(i).bytes != 2 * MX || m.arena.shape(i).part[2] != MX) { return Err("Nano: Form der Experten für die CPU".into()); }
        pool.learn()?;
        Ok(Nano { m, l, workers, chains: Chains::new(d)?, k, gemm: FlashGemm::load(d)?, fast: NanoKernels::load(d, i4, m.columns)?, layers, pool, seqs, states, places, room: Box::new(room), routed, loaded, _events: ev, todo: Default::default(), picked_now: Default::default(), table: Vec::new(), first: Default::default(), parts: Default::default(), ctx, rows, i4, ix8, mtp: true, sure: SURE, eps: c.rms_eps as f32, leps: c.layer_eps as f32, scale: c.expert_scale as f32,
            pass: [None, None], own, x3, xs, x, xa, a, lat, gw, eo, h, w, pr, co, o, y, y2, z, sel, lo, best, pick, high, one, mid, y3, emb, ids_h, out_h, spans: std::env::var_os("IKARUS_SPANNEN").map(std::fs::File::create).transpose()?.map(|f| (f, 0)), near: Vec::new(), head_gaps: Vec::new(), picked, used_w: 0, broken: false, vision: None, _m: module })
    }

    pub fn shape(&self) -> (usize, usize, usize) { (self.seqs.len(), self.ctx, self.rows) }
    pub fn pool_slots(&self) -> usize { self.pool.slots.per_layer() }
    pub fn cpu_workers(&self) -> usize { self.workers.as_ref().map_or(0, Workers::count) }
    pub fn pool_stats(&self) -> PoolStats { self.pool.slots.stats }
    /// Live-Stand der Experten im VRAM für den Monitor: (je Schicht im VRAM, gesamt je Schicht, Schichten, Pool-Bytes, ausgelagert).
    pub fn expert_vram_info(&self) -> (usize, usize, usize, usize, bool) {
        let per = self.pool.slots.per_layer();
        (per, EXPERTS, self.pool.slots.layer_count(), per * self.pool.slots.stride(), true)
    }
    /// Experten im ganzen Modell samt MTP-Schicht: (im VRAM, gesamt).
    pub fn experts_overall(&self) -> (usize, usize) { (self.pool.slots.loaded(), EXPERTS * self.pool.slots.layer_count()) }
    pub fn position(&self, s: usize) -> usize { self.seqs[s].pos }
    /// Aus: Der MTP-Block bekommt keine Schlüssel mehr, `draft` geht erst nach einem Neubeginn wieder.
    /// Mindestwahrscheinlichkeit, mit der ein Vorschlag samt allen davor stimmt. Darunter wird er nicht geprüft.
    pub fn set_sure(&mut self, p: f32) { self.sure = p; }
    pub fn set_mtp(&mut self, on: bool) { self.mtp = on; }

    // ---- Starts ----

    fn run(&self, name: &str, wg: u32, groups: [usize; 2], args: &[A]) -> Result<(), E> {
        let k = &self.k[name];
        k.group_size(wg, 1, 1)?;
        for (i, a) in args.iter().enumerate() {
            let i = i as u32;
            match *a { A::P(p) => k.ptr(i, p)?, A::U(u) => k.arg(i, u as u32)?, A::F(f) => k.arg(i, f)?, A::L(n) => k.local(i, n)?, A::At(v) => k.arg(i, v)?, A::W(v) => k.arg(i, v)?, A::Pairs(v) => k.arg(i, v)?, A::One(v) => k.arg(i, v)? }
        }
        let groups = [groups[0] as u32, groups[1] as u32, 1];
        match self.chains.on.get() { None => Ok(self.l.launch(k, groups)?), Some(c) => { self.chains.launch(c, k, groups)?; if c == MAIN { self.fill()?; } Ok(()) } }
    }
    /// y[r] = w · x[r] für bis zu acht Zeilen, `ys` Abstand der Ausgabezeilen.
    fn gemv(&self, w: Mat, x: P, y: P, mode: Out, rows: usize, ys: usize) -> Result<(), E> {
        let (n, k) = (w.n as usize, w.k as usize);
        if !w.q8 {
            let name = ["nano_gemv_b16", "nano_gemv_b16_2", "nano_gemv_b16_3", "nano_gemv_b16_4", "nano_gemv_b16_5", "nano_gemv_b16_6", "nano_gemv_b16_7", "nano_gemv_b16_8"][rows - 1];
            return self.run(name, 64, [n, 1], &[A::P(w.ptr), A::P(x), A::P(y), A::U(n), A::U(k), A::U(ys)]);
        }
        self.run(Q8[rows - 1], 64, [n.div_ceil(8), 1], &[A::P(w.ptr), A::P(x), A::P(y), A::U(n), A::U(k), A::U(mode as usize), A::U(ys)])
    }
    /// Norm der gewichteten Summe von `s` Zeilen zu `d` Werten.
    #[allow(clippy::too_many_arguments)]
    fn rms(&self, x: P, c: P, w: P, out: P, s: usize, d: usize, rows: usize, cs: usize, os: usize) -> Result<(), E> {
        self.run("nano_rms", 256, [1, rows], &[A::P(x), A::P(c), A::P(w), A::P(out), A::U(s), A::U(d), A::F(self.eps), A::U(cs), A::U(os)])
    }
    fn write(&self, hc: Hc, y: P, rows: usize) -> Result<(), E> {
        self.run("nano_hc_write", 64, [H / 64, rows], &[A::P(self.x3.ptr()), A::P(hc.mix), A::P(hc.write), A::P(y), A::U(3), A::U(H)])
    }
    fn add(&self, a: P, b: P, rows: usize) -> Result<(), E> { self.run("nano_add", 64, [H / 64, rows], &[A::P(a), A::P(b)]) }

    fn dp_ptr(&self, s: usize, layer: usize) -> (P, P) {
        // DeltaProduct-Schichten der Reihe nach.
        let i = self.layers[..layer].iter().filter(|l| matches!(l.mix, Mix::Dp { .. })).count();
        (self.seqs[s].dp.ptr().wrapping_byte_add(i * HISTORY), self.states.ptr().wrapping_byte_add(i * self.places.stride()))
    }
    fn confirmed(&self, s: usize, i: usize) -> P {
        self.states.ptr().wrapping_byte_add(i * self.places.stride() + self.places.current[s] * STATE)
    }
    fn kv(&self, s: usize, i: usize) -> [P; 3] { let k = &self.seqs[s].kv[i]; [k[0].ptr(), k[1].ptr(), k[2].ptr()] }

    // ---- Decode: ein oder mehrere Fenster, zusammen bis zu acht Zeilen ----
    // Matrizen, Normen, Router und Experten rechnen alle Zeilen auf einmal. Nur was am Zustand oder KV hängt, läuft je Folge.

    // Die Experten hängen nicht am Mixer derselben Schicht und laufen in einer eigenen Kette daneben. Nach jedem Schritt der Hauptkette
    // folgt ein Stück von ihnen, so liest immer ein Kernel, während der andere anläuft oder ausläuft.

    /// Ab hier laufen Starts in den Ketten, nach allem Bisherigen.
    fn enter(&self) -> Result<(), E> {
        let c = &self.chains;
        self.todo.borrow_mut().clear();
        if let Some(c) = &self.workers { c.given.set(None); c.stop(); }
        // SAFETY: wie in `Chains::launch`.
        unsafe { self.l.barrier_on(Some(c.next(MAIN)?), None)? };
        c.last[EXPERT].set(c.last[MAIN].get());
        c.on.set(Some(MAIN));
        Ok(())
    }
    /// Der nächste Befehl in `l` wartet auf die Hauptkette, und die hat auf die Experten gewartet.
    fn leave(&self) { self.chains.on.set(None); unsafe { self.l.after(self.chains.last(MAIN)) }; }
    /// Starts in `f` gehören zur Kette der Experten.
    fn beside<T>(&self, f: impl FnOnce() -> Result<T, E>) -> Result<T, E> { self.chains.on.set(Some(EXPERT)); let r = f(); self.chains.on.set(Some(MAIN)); r }
    /// Lässt die Worker los, sobald ihre Eingaben im RAM stehen. `now`: Darauf warten.
    fn feed(&self, now: bool) -> Result<(), E> {
        let Some(c) = &self.workers else { return Ok(()) };
        let Some(e) = c.given.get().map(|i| &self.chains.events[i]) else { return Ok(()) };
        if now { e.wait()?; } else if !e.ready()? { return Ok(()); }
        c.given.set(None);
        let Ff::Moe(w) = &self.layers[self.picked_now.get().layer].ffn else { unreachable!() };
        c.start(if self.m.columns { Form::NanoColumns } else { Form::Nano }, &self.m.arena, w.idx);
        Ok(())
    }
    /// Das nächste Stück der Experten.
    fn fill(&self) -> Result<(), E> {
        self.feed(false)?;
        let Some(p) = self.todo.borrow_mut().pop_front() else { return Ok(()) };
        let now = self.picked_now.get();
        let last = &self.chains.last[EXPERT];
        self.beside(|| match p {
            Piece::Latent => {
                let Ff::Moe(w) = &self.layers[now.layer].ffn else { unreachable!() };
                self.gemv(w.ld, self.xs.ptr(), self.lat.ptr(), Out::Turned, now.rows, LATENT)?;
                self.parts.set([last.get(); PARTS]);
                if let Some(c) = self.workers.as_ref().filter(|c| !c.idle()) {
                    // SAFETY: wie in `Chains::launch`. `lat` im RAM liest nur `feed`, und erst nach diesem Ereignis.
                    unsafe {
                        self.chains.l.after(self.chains.last(EXPERT));
                        let e = self.chains.next(EXPERT)?;
                        self.chains.l.copy(c.x.ptr as *mut c_void, self.lat.ptr() as *const c_void, now.rows * LATENT * 4, Some(e))?;
                    }
                    c.given.set(Some(last.get()));
                }
                Ok(())
            }
            Piece::Mx(i, down) => {
                let mut parts = self.parts.get();
                last.set(parts[i]);
                let one = now.here.div_ceil(PARTS);
                self.mx(&now, i * one, one.min(now.here - i * one), down)?;
                parts[i] = last.get();
                self.parts.set(parts);
                Ok(())
            }
        })
    }

    /// Erster Teil des Mixers: die große Matrix, `x` [Zeilen][H] nach `pr`. Währenddessen wählt der Router.
    fn mixer_in(&self, layer: usize, rows: usize) -> Result<(), E> {
        let (x, pr) = (self.x.ptr(), self.pr.ptr());
        match &self.layers[layer].mix {
            Mix::Dp { w, .. } => self.gemv(*w, x, pr, Out::Plain, rows, DP),
            Mix::At { w, q: None, .. } => self.gemv(*w, x, pr, Out::Plain, rows, AT),
            // Hauptschicht: q | k | v | Indexschlüssel | Kopfgewichte in einer Matrix. MTP: q und Kopfgewichte getrennt.
            Mix::At { w, q: Some(q), .. } => { self.gemv(*q, x, pr, Out::Plain, rows, 4112)?; self.gemv(*w, x, self.y2.ptr(), Out::Plain, rows, 640) }
        }
    }
    /// Rest des Mixers: `pr` nach `y`.
    fn mixer(&self, ws: &[Win], layer: usize, verify: bool) -> Result<(), E> {
        let (x, y, pr, a, o) = (self.x.ptr(), self.y.ptr(), self.pr.ptr(), self.a.ptr(), self.o.ptr());
        let rows = lanes(ws);
        let t = &self.layers[layer];
        // SAFETY: wie in `Chains::launch`.
        if let Some(i) = self.first.take() { unsafe { self.chains.l.after(&self.chains.events[i]) }; }
        match &t.mix {
            Mix::Dp { conv, dt, a: decay, norm, .. } => {
                let at = |w: &Win| (up(pr, w.at * DP), up(self.co.ptr(), w.at * CONV));
                for w in ws {
                    let ((pr, co), (hist, _)) = (at(w), self.dp_ptr(w.s, layer));
                    self.run("pre_dp_mix", 16, [132, w.rows], &[A::P(pr), A::P(*conv), A::P(hist), A::P(co), A::U(w.pos)])?;
                }
                for w in ws {
                    let ((pr, co), (hist, st)) = (at(w), self.dp_ptr(w.s, layer));
                    // Alle Zeilen, nicht nur die letzten drei: Ein Teil des Fensters kann wegfallen.
                    self.run("pre_dp_hist", 16, [CONV / 16, w.rows], &[A::P(pr), A::P(hist), A::U(w.pos), A::U(w.rows)])?;
                    self.run("nano_dp_step", 64, [96, 1], &[A::P(st), A::P(co), A::P(up(pr, 18432)), A::P(*dt), A::P(*decay), A::P(up(pr, 18456)), A::P(up(o, w.at * 1536)), A::U(self.places.current[w.s]), A::U(self.places.targets(w, verify)), A::U(w.rows), A::U(DP), A::U(DP)])?;
                }
                self.run("nano_dp_out", 16, [24, rows], &[A::P(o), A::P(up(pr, CONV)), A::P(*norm), A::P(a), A::F(self.eps), A::U(DP)])?;
            }
            Mix::At { q, iq, qn, qb, kv, .. } => {
                let (stride, heads) = if q.is_some() { (4112, FF) } else { (AT, 4736) };
                for w in ws {
                    if q.is_some() { self.put(w.s, layer, w.pos, w.rows, up(self.y2.ptr(), w.at * 640), 640, 0)?; } else { self.put(w.s, layer, w.pos, w.rows, up(pr, w.at * AT), AT, FF)?; }
                }
                let iqs = up(self.z.ptr(), LANES * H);
                if ws.iter().any(|w| w.pos + w.rows > SEEN) {
                    self.run("nano_layernorm", 256, [1, rows], &[A::P(x), A::P(*qn), A::P(*qb), A::P(self.z.ptr()), A::U(H), A::F(self.leps)])?;
                    self.gemv(*iq, self.z.ptr(), iqs, Out::Plain, rows, 512)?;
                }
                for w in ws {
                    let ([ks, vs, ix], pr) = (self.kv(w.s, *kv), up(pr, w.at * stride));
                    let n = w.pos + w.rows;
                    let sc = n.next_multiple_of(16);
                    if n > SEEN {
                        for off in (0..w.rows).step_by(4) {
                            let take = (w.rows - off).min(4);
                            self.run("nano_ix_score", 16, [sc / 16, 1], &[A::P(up(iqs, (w.at + off) * 512)), A::P(ix), A::P(up(pr, off * stride + heads)), A::P(up(self.co.ptr(), off * sc)), A::U(sc), A::U(take), A::U(stride)])?;
                        }
                    }
                    self.run("nano_ix_top", 1024, [1, w.rows], &[A::P(self.co.ptr()), A::P(self.sel.ptr()), A::U(w.pos + 1), A::U(SEEN), A::U(sc), A::L(4096)])?;
                    self.run("nano_q_turn", 64, [64, w.rows], &[A::P(pr), A::P(o), A::U(stride)])?;
                    self.run("nano_attn_score", 16, [n.min(SEEN).div_ceil(8), w.rows], &[A::P(o), A::P(ks), A::P(self.sel.ptr()), A::P(self.co.ptr()), A::U(w.pos + 1), A::U(SEEN)])?;
                    self.run("nano_attn_out", 1024, [16, w.rows], &[A::P(self.co.ptr()), A::P(vs), A::P(self.sel.ptr()), A::P(up(a, w.at * FF)), A::U(w.pos + 1), A::U(SEEN), A::L(64 * 272 * 4)])?;
                }
            }
        }
        self.gemv(t.out, a, y, Out::Plain, rows, H)
    }
    /// Projektion des MTP-Blocks auf K, V und Indexschlüssel.
    fn kvi(&self, layer: usize) -> &Mat { let Mix::At { w, .. } = &self.layers[layer].mix else { unreachable!() }; w }
    /// K, V und Indexschlüssel aus `pr` [Zeilen][p] ab Spalte `at` ablegen.
    #[allow(clippy::too_many_arguments)]
    fn put(&self, s: usize, layer: usize, pos: usize, rows: usize, pr: P, p: usize, at: usize) -> Result<(), E> {
        let Mix::At { kn, kb, kv, .. } = &self.layers[layer].mix else { unreachable!() };
        let [ks, vs, ix] = self.kv(s, *kv);
        self.run("pre_kv_put", 16, [2, rows], &[A::P(pr), A::P(ks), A::P(vs), A::U(pos), A::U(p), A::U(at)])?;
        self.run("pre_ix_key", 16, [1, rows], &[A::P(pr), A::P(*kn), A::P(*kb), A::P(ix), A::F(self.leps), A::U(pos), A::U(p), A::U(at)])
    }
    /// Anfang der Expertenkette: Norm von `s` Zeilen aus `x3` und Router. Danach gleich `mixer_in` und `experts`.
    /// Beginn einer Hauptschicht: Norm und große Matrix, daneben der Router. Ein wartender Befehl hält alle späteren auf. Darum läuft
    /// ein Stück der Matrix vor `nano_route`: Es füllt die Zeit, in der die Karte sonst nur die Router-Logits rechnet.
    fn open(&self, layer: usize, rows: usize) -> Result<(), E> {
        let t = &self.layers[layer];
        let hc = t.hc.unwrap();
        let (x, pr, main) = (self.x.ptr(), self.pr.ptr(), &self.chains.last[MAIN]);
        let norm = || self.rms(self.x3.ptr(), hc.read, t.norm, x, 3, H, rows, 0, H);
        let Ff::Moe(m) = &t.ffn else { norm()?; return self.mixer_in(layer, rows) };
        let (w, ys) = match &t.mix { Mix::Dp { w, .. } => (*w, DP), Mix::At { w, .. } => (*w, AT) };
        self.route_in(m, m.read, 3, rows)?;
        norm()?;
        let normed = main.get();
        self.beside(|| self.gemv(m.router, self.xs.ptr(), self.o.ptr(), Out::Plain, rows, EXPERTS))?;
        self.gemv_rows(w, x, pr, rows, ys, 0, FIRST)?;
        self.first.set(Some(main.replace(normed)));
        self.route_out(m, rows)?;
        self.gemv_rows(w, x, pr, rows, ys, FIRST, w.n as usize - FIRST)
    }
    /// Zeilen `from` bis `from + n` einer Q8-Matrix, beide durch 16 teilbar. Die Skalen stehen hinter der ganzen Matrix, das gleicht die Zeilenzahl aus.
    fn gemv_rows(&self, w: Mat, x: P, y: P, rows: usize, ys: usize, from: usize, n: usize) -> Result<(), E> {
        let k = w.k as usize;
        self.run(Q8[rows - 1], 64, [n.div_ceil(8), 1], &[A::P(w.ptr.wrapping_byte_add(from * k)), A::P(x), A::P(up(y, from)), A::U(w.n as usize - from + from / 16), A::U(k), A::U(Out::Plain as usize), A::U(ys)])
    }
    /// Router der MTP-Schicht.
    fn route(&self, layer: usize, rows: usize) -> Result<(), E> {
        let Ff::Moe(w) = &self.layers[layer].ffn else { return Ok(()) };
        self.route_in(w, self.one.ptr(), 1, rows)?;
        self.beside(|| self.gemv(w.router, self.xs.ptr(), self.o.ptr(), Out::Plain, rows, EXPERTS))?;
        self.route_out(w, rows)
    }
    /// Eingang des Routers und der Experten aus `streams` Strömen.
    fn route_in(&self, w: &MoeW, read: P, streams: usize, rows: usize) -> Result<(), E> {
        self.loaded[w.idx].reset()?;
        // SAFETY: wie in `Chains::launch`.
        unsafe { self.chains.l.after(self.chains.last(MAIN)) };
        self.beside(|| self.rms(self.x3.ptr(), read, w.norm, self.xs.ptr(), streams, H, rows, 0, H))
    }
    fn route_out(&self, w: &MoeW, rows: usize) -> Result<(), E> {
        let ids = self.ids_h.ptr.wrapping_add(w.idx * LANES * TOP * 4) as P;
        self.beside(|| self.run("nano_route", 16, [1, rows], &[A::P(self.o.ptr()), A::P(w.bias), A::P(ids), A::P(self.gw.ptr()), A::U(TOP), A::F(self.scale), A::U(EXPERTS)]))
    }

    /// Wartet auf den Router und reiht die Experten ein, die im VRAM liegen. Die übrigen holt die Copy-Engine, `moe` rechnet sie.
    fn experts(&mut self, layer: usize, rows: usize) -> Result<(), E> {
        let Ff::Moe(w) = &self.layers[layer].ffn else { return Ok(()) };
        self.chains.last(EXPERT).wait()?;
        let n = rows * TOP;
        let ids: Vec<u32> = self.ids_h.as_slice()[w.idx * LANES * TOP * 4..][..n * 4].as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
        let mut place = vec![0u32; n];
        let (arena, mem, list) = (&self.m.arena, self.pool.mem.ptr(), &self.pool.copy.as_ref().unwrap().0);
        let mut late = Vec::new();
        let cpu = &self.workers;
        self.pool.slots.place_but(w.idx, &ids, &mut place, |n| cpu.as_ref().map_or(0, |c| c.away(n)), |e, at, _| { late.push(((at / UNIT) as u32, e)); Ok(()) })?;
        if let Some(c) = &mut self.workers { c.assign(&ids, &place); }
        // Jeder Experte mit den Stellen Zeile * TOP + Rang, die ihn brauchen. Ab der fünften bekommt er einen weiteren Eintrag.
        let mut table: Vec<Entry> = Vec::with_capacity(n);
        for (i, &p) in place.iter().enumerate().filter(|x| *x.1 != !0) {
            match table.iter_mut().find(|t| t.place == p && t.who[3] == !0) {
                Some(t) => *t.who.iter_mut().find(|w| **w == !0).unwrap() = i as u32,
                None => table.push(Entry { place: p, who: [i as u32, !0, !0, !0] }),
            }
        }
        table.sort_by_key(|t| late.iter().any(|l| l.0 == t.place));
        let here = table.partition_point(|t| late.iter().all(|l| l.0 != t.place));
        let name = if table.iter().all(|t| t.who[1] == !0) { "nano_gemv_mx" } else { "nano_gemv_mx_4" };
        // SAFETY: Die Plätze las zuletzt ein früherer Schritt, und der ist fertig. Die Arena lebt so lange wie das Modell.
        unsafe {
            for &(p, e) in &late { list.copy(mem.wrapping_byte_add(p as usize * UNIT) as *mut c_void, arena.expert(w.idx, e), arena.shape(w.idx).bytes, None)?; }
            if !late.is_empty() { list.barrier_on(Some(&self.loaded[w.idx]), None)?; }
        }
        self.picked_now.set(Picked { name, here, late: table.len() - here, second: arena.shape(w.idx).part[2], layer, rows });
        self.table = table;
        let mut todo = self.todo.borrow_mut();
        todo.push_back(Piece::Latent);
        for down in [false, true] { todo.extend((0..here.div_ceil(here.div_ceil(PARTS).max(1))).map(|i| Piece::Mx(i, down))); }
        drop(todo);
        self.fill()
    }
    /// Eine Hälfte der Experten `from..from + n`: `lat` nach `mid` oder `mid` nach `eo`. Die Tabelle liest der Kernel aus dem RAM,
    /// eine Kopie auf die Karte dauert länger als die Handvoll Zugriffe.
    fn mx(&self, p: &Picked, from: usize, n: usize, down: bool) -> Result<(), E> {
        if down && self.m.columns { return self.mx_columns(p, &self.table[from..from + n]); }
        let (skip, x, y, rows, k) = if down { (p.second, self.mid.ptr(), self.eo.ptr(), LATENT, FF) } else { (0, self.lat.ptr(), self.mid.ptr(), FF, LATENT) };
        for t in self.table[from..from + n].chunks(n.div_ceil(n.div_ceil(8)).max(1)) {
            let at = std::array::from_fn(|i| t.get(i).map_or(0, |t| (t.place as usize * UNIT + skip) as u64));
            let who = |half: usize| A::W(std::array::from_fn(|i| t.get(half * 4 + i / 4).map_or(!0, |t| t.who[i % 4])));
            self.run(p.name, 64, [t.len() * rows / 16, 1], &[A::P(self.pool.mem.ptr()), A::At(at), who(0), who(1), A::P(x), A::P(y), A::U(rows), A::U(k), A::U(t.len()), A::U(TOP), A::U(down as usize)])?;
        }
        Ok(())
    }
    /// `mid` nach `eo` mit spaltenweisem down: Je Paar aus Experte und Verbraucher sechs Gruppen zu 128 Zeilen, höchstens 16 Paare je Start.
    /// Weniger Paare starten genau so viele Gruppen, der Kernel sieht also nie einen leeren Platz.
    fn mx_columns(&self, p: &Picked, table: &[Entry]) -> Result<(), E> {
        let pairs: Vec<(u64, u32)> = table.iter().flat_map(|t| t.who.iter().filter(|w| **w != !0).map(|&w| ((t.place as usize * UNIT + p.second) as u64, w))).collect();
        for t in pairs.chunks(pairs.len().div_ceil(pairs.len().div_ceil(16).max(1)).max(1)) {
            let (at, who) = (std::array::from_fn(|i| t.get(i).map_or(0, |t| t.0)), std::array::from_fn(|i| t.get(i).map_or(!0, |t| t.1)));
            self.run("nano_down_columns", 512, [t.len() * 6, 1], &[A::P(self.pool.mem.ptr()), A::Pairs(at), A::One(who), A::P(self.mid.ptr()), A::P(self.eo.ptr()), A::L(32 * 128 * 4)])?;
        }
        Ok(())
    }
    /// Geteilter Experte in der Hauptkette, daneben der Rest der Experten und die Summe: `x` nach `y`. `experts` lief schon.
    fn moe(&self, layer: usize, rows: usize) -> Result<(), E> {
        let Ff::Moe(w) = &self.layers[layer].ffn else { unreachable!() };
        let (y, y3, z, xa, p) = (self.y.ptr(), self.y3.ptr(), self.z.ptr(), self.xa.ptr(), self.picked_now.get());
        self.gemv(w.us, self.x.ptr(), z, Out::Relu, rows, FF)?;
        while !self.todo.borrow().is_empty() { self.fill()?; }
        // Die Summe wartet auf alle Teile, das letzte Glied der Kette ist nur eines davon.
        let norm = || self.beside(|| {
            for i in self.parts.get() { if i != self.chains.last[EXPERT].get() { unsafe { self.chains.l.after(&self.chains.events[i]) }; } }
            self.rms(self.eo.ptr(), self.gw.ptr(), w.lnorm, xa, TOP, LATENT, rows, TOP, LATENT)
        });
        let late = |down: bool| self.beside(|| {
            // SAFETY: wie in `Chains::launch`, die Kopie hängt schon an.
            if !down { unsafe { self.chains.l.after(&self.loaded[w.idx]) }; }
            self.mx(&p, p.here, p.late, down)
        });
        // Bis zu zwei Kopien sind hier in der Regel fertig. Auf mehr soll `ds` nicht warten: Ein wartender Befehl hält alle späteren auf.
        let soon = (1..=2).contains(&p.late);
        let cpu = self.workers.as_ref().filter(|c| !c.idle());
        if p.late == 0 && cpu.is_none() { norm()?; }
        if soon { late(false)?; }
        self.gemv(w.ds, z, y, Out::Plain, rows, H)?;
        if p.late > 0 {
            if !soon { late(false)?; }
            late(true)?;
        }
        if let Some(c) = cpu {
            self.feed(true)?;
            let n = c.finish()?;
            self.beside(|| self.run("nano_put", 16, [LATENT / 16, n], &[A::P(c.out.ptr as P), A::P(c.at.ptr as P), A::P(self.eo.ptr()), A::U(LATENT)]))?;
        }
        if p.late > 0 || cpu.is_some() { norm()?; }
        self.beside(|| self.gemv(w.lu, xa, y3, Out::Plain, rows, H))?;
        unsafe { self.chains.l.after(self.chains.last(EXPERT)) };
        self.add(y, y3, rows)
    }

    /// Alle Hauptschichten über die Token `ids` der Fenster `ws`. Danach steht der Ausgang nach der Norm in `h` ab Zeile 1.
    fn trunk(&mut self, ws: &[Win], ids: &[u32], verify: bool) -> Result<(), E> {
        let rows = ids.len();
        self.embed(ids)?;
        let (x3, x) = (self.x3.ptr(), self.x.ptr());
        self.enter()?;
        self.run("nano_embed", 64, [H / 64, rows], &[A::P(self.emb.ptr as P), A::P(x3), A::U(3), A::U(H)])?;
        for i in 0..self.layers.len() - 1 {
            let t = &self.layers[i];
            let hc = t.hc.unwrap();
            self.open(i, rows)?;
            self.experts(i, rows)?;
            self.mixer(ws, i, verify)?;
            let t = &self.layers[i];
            self.write(hc, self.y.ptr(), rows)?;
            let Some(hc) = t.ffn_hc else { continue };
            self.rms(x3, hc.read, t.ffn_norm, x, 3, H, rows, 0, H)?;
            match t.ffn {
                Ff::Dense { up, down } => { self.gemv(up, x, self.z.ptr(), Out::Relu, rows, 12288)?; self.gemv(down, self.z.ptr(), self.y.ptr(), Out::Plain, rows, H)?; }
                _ => self.moe(i, rows)?,
            }
            self.write(hc, self.y.ptr(), rows)?;
        }
        self.rms(x3, self.m.mat("head_read").ptr, self.m.mat("head_norm").ptr, up(self.h.ptr(), H), 3, H, rows, 0, H)?;
        self.leave();
        Ok(())
    }
    fn embed(&mut self, ids: &[u32]) -> Result<(), E> {
        let out = &mut self.emb.as_mut_slice()[..ids.len() * H * 4];
        // SAFETY: seitenweise ausgerichtet, jede Bitfolge ist ein f32.
        let out = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut f32, ids.len() * H) };
        match &self.vision {
            Some((_, images, pad)) if ids.iter().any(|&id| is_image(id)) => {
                self.m.embed(&ids.iter().map(|&id| if is_image(id) { *pad } else { id }).collect::<Vec<_>>(), out)?;
                images.embed(ids, H, out)?;
            }
            _ => self.m.embed(ids, out)?,
        }
        Ok(())
    }

    /// Bilder annehmen. `pad`: Token, das für eine Bildzeile steht (`[IMG]`).
    pub fn set_vision(&mut self, vit: Pixtral<'m>, images: Arc<Images>, pad: u32) -> Result<(), E> {
        if vit.dim != H || pad as usize >= V { return Err(format!("mmproj passt nicht zum Modell: Ausgabe {} statt {H}", vit.dim).into()); }
        self.vision = Some((vit, images, pad));
        Ok(())
    }
    /// Kodiert die Bilder in `ids`, die noch nicht vorliegen. `false`: Eines davon lässt sich nicht kodieren. Die Folgen bleiben in jedem Fall unberührt.
    /// Der Kodierer leiht sich das Ende des Expertenpools; dessen Experten kommen danach bei Bedarf wieder aus dem RAM.
    pub fn encode_images(&mut self, ids: &[u32]) -> Result<bool, E> {
        let Some((vit, images, _)) = &self.vision else { return Ok(true) };
        let Some(todo) = images.missing(ids)? else { return Ok(false) };
        for (number, img) in todo {
            self.l.sync()?;
            let (need, p) = (vit.bytes(img.rows * img.cols), &mut self.pool);
            let at = p.mem.p.size.checked_sub(need + 64).ok_or_else(|| format!("Bild braucht {} MB, der Expertenpool ist kleiner", need >> 20))? & !63;
            p.slots.vacate(at);
            // SAFETY: Alle Befehle sind fertig, und die Plätze ab `at` hält kein Experte mehr.
            let rows = unsafe { vit.encode(&self.l, (p.mem.ptr() as *mut c_void).wrapping_byte_add(at), &img)? };
            let Some(rows) = rows else { return Ok(false) };
            images.finish(number, rows);
        }
        Ok(true)
    }

    /// Eingang des MTP-Blocks aus Token (in `emb` ab Zeile `from`) und `h`: nach `x3` ein Strom, `x` normiert.
    fn mtp_in(&self, h: P, from: usize, rows: usize) -> Result<(), E> {
        let (n, one, two) = (self.layers.len() - 1, self.one.ptr(), self.o.ptr());
        self.rms(up(self.emb.ptr as P, from * H), one, self.m.layer(n, "enorm").ptr, two, 1, H, rows, 0, 2 * H)?;
        self.rms(h, one, self.m.layer(n, "hnorm").ptr, up(two, H), 1, H, rows, 0, 2 * H)?;
        self.gemv(self.m.layer(n, "eh"), two, self.x3.ptr(), Out::Plain, rows, H)?;
        self.rms(self.x3.ptr(), one, self.layers[n].norm, self.x.ptr(), 1, H, rows, 0, H)
    }

    /// Nach dem Lauf über die Fenster `ws`, von denen je `kept` Zeilen bleiben: MTP-Schlüssel und `h0` nachführen.
    /// `emb` hält noch die Token, `h` ab Zeile 1 die Ausgänge.
    fn follow(&mut self, ws: &[Win], kept: &[usize]) -> Result<(), E> {
        let h = self.h.ptr();
        let live = || ws.iter().copied().zip(kept.iter().copied()).filter(|x| x.1 > 0);
        // Zuerst die neuen Ausgänge in den freien Platz: Die Zeile vor einem Fenster gehört noch dem Fenster davor.
        for (w, n) in live() { let q = &self.seqs[w.s]; unsafe { self.l.copy(q.h0[1 - q.side].ptr() as *mut c_void, up(h, (w.at + n) * H), H * 4, None)? }; }
        if self.mtp {
            // Zeile p gehört zu Ausgang p und Token p + 1. Zeile pos - 1 braucht den alten `h0`.
            let first = |w: Win| usize::from(w.pos == 0 || self.seqs[w.s].mtp == w.pos);
            for (w, _) in live().filter(|x| first(x.0) == 0) { let q = &self.seqs[w.s]; unsafe { self.l.copy(up(h, w.at * H) as *mut c_void, q.h0[q.side].ptr(), H * 4, None)? }; }
            let used = || live().map(|(w, n)| (w, first(w), n)).filter(|&(_, f, n)| n > f);
            if let (Some((a, f, _)), Some((b, _, n))) = (used().next(), used().last()) {
                let (from, to) = (a.at + f, b.at + n);
                if to - from > LANES { self.mtp_prefill(ws, from, to)?; }
                else {
                    let layer = self.layers.len() - 1;
                    self.mtp_in(up(h, from * H), from, to - from)?;
                    self.gemv(*self.kvi(layer), self.x.ptr(), self.y2.ptr(), Out::Plain, to - from, 640)?;
                    for (w, f, n) in used() { self.put(w.s, layer, w.pos + f - 1, n - f, up(self.y2.ptr(), (w.at + f - from) * 640), 640, 0)?; }
                }
            }
        }
        for (w, n) in live() {
            let q = &mut self.seqs[w.s];
            q.side = 1 - q.side;
            q.pos = w.pos + n;
            q.mtp = q.pos - 1;
        }
        Ok(())
    }

    // ---- Prefill: Abschnitte bis `rows` ----

    /// Matrizen mit gleichem Eingang nebeneinander als FP16 für `ik_fg_mm`. Liefert die Adresse.
    fn unpack(&mut self, ws: &[Mat]) -> Result<P, E> {
        let k = ws[0].k as usize;
        let n: usize = ws.iter().map(|w| w.n as usize).sum::<usize>().next_multiple_of(16);
        let at = self.used_w;
        self.used_w = (at + n * k * 2).next_multiple_of(4096);
        if self.used_w > self.w.p.size { return Err("Nano: Platz für entpackte Gewichte".into()); }
        let (out, mut col) = (self.w.ptr().wrapping_byte_add(at), 0);
        for w in ws {
            self.run(if w.q8 { "pre_unpack_q8" } else { "pre_unpack_b16" }, 16, [k / 256, w.n as usize], &[A::P(w.ptr), A::P(out), A::U(w.n as usize), A::U(k), A::U(col)])?;
            col += w.n as usize;
        }
        Ok(out)
    }
    fn mm(&self, a: P, w: P, out: P, rows: usize, k: usize, n: usize) -> Result<(), E> { unsafe { self.gemm.mm(&self.l, a, w, out, rows as u32, k as u32, n as u32) } }
    /// Wie `rms`, Ausgabe gepackt in FP16 nach `a` (Spalten ab `at` von `k`), mit `x32` zusätzlich in FP32.
    #[allow(clippy::too_many_arguments)]
    fn norm(&self, x: P, c: P, w: P, a: P, x32: Option<P>, s: usize, d: usize, rows: usize, cs: usize, at: usize, k: usize) -> Result<(), E> {
        self.run("pre_norm", 256, [1, rows], &[A::P(x), A::P(c), A::P(w), A::P(a), A::P(x32.unwrap_or(self.x.ptr())), A::U(s), A::U(d), A::F(self.eps), A::U(cs), A::U(x32.is_some() as usize), A::U(at), A::U(k)])
    }
    fn pack(&self, y: P, a: P, rows: usize, k: usize, act: bool) -> Result<(), E> {
        self.run("pre_pack", 16, [k / 16, rows.div_ceil(8)], &[A::P(y), A::P(a), A::U(rows), A::U(k), A::U(act as usize)])
    }

    /// Schicht `i` über alle Zeilen der Fenster `ws`. Nur was am Zustand oder KV hängt, läuft je Fenster. In `xs` stehen die Eingänge der
    /// nächsten Stufen in FP16: vorn der von Router und latent_down, nach dem Mixer der des Feed-Forwards, dahinter der des Mixers.
    /// Wer die Ströme schreibt, legt sie gleich dort ab. `ready`: Die vorige Schicht hat das schon getan.
    fn pre_layer(&mut self, ws: &[Win], i: usize, ready: bool) -> Result<(), E> {
        let (total, x3) = (lanes(ws), self.x3.ptr());
        let parts: Vec<(usize, usize)> = (0..total).step_by(PART).map(|r| (r, PART.min(total - r))).collect();
        let xr = |r: usize| up(x3, r * 3 * H);
        let (xa, a, y, y2, pr, co, o) = (self.xa.ptr(), self.a.ptr(), self.y.ptr(), self.y2.ptr(), self.pr.ptr(), self.co.ptr(), self.o.ptr());
        let (front, back) = (self.xs.ptr(), half(self.xs.ptr(), self.rows * H));
        let (fx, mx) = (|r: usize| half(front, r * H), |r: usize| half(back, r * H));
        if !ready { for &(r, n) in &parts { for (c, w, a) in self.reads(i) { self.norm(xr(r), c, w, half(a, r * H), None, 3, H, n, 0, 0, H)?; } } }
        self.used_w = 0;
        let lat = self.lat.ptr();
        if let Ff::Moe(w) = &self.layers[i].ffn {
            let (ws, bias, idx) = ([w.ld, w.router], w.bias, w.idx);
            let wi = self.unpack(&ws)?;
            self.routed[idx].reset()?;
            for &(r, n) in &parts { self.mm(fx(r), wi, up(lat, r * 1280), n, H, 1280)?; }
            self.run("nano_route", 16, [1, total], &[A::P(up(lat, LATENT)), A::P(bias), A::P(self.pool.ids.ptr as P), A::P(self.gw.ptr()), A::U(TOP), A::F(self.scale), A::U(1280)])?;
            unsafe { self.l.barrier_on(Some(&self.routed[idx]), None)? };
        }
        // Mixer
        let (w, more) = match &self.layers[i].mix { Mix::Dp { w, .. } => (*w, None), Mix::At { w, iq, .. } => (*w, ws.iter().any(|w| w.pos + w.rows > SEEN).then_some(*iq)) };
        let (wm, wo) = (self.unpack(&[w])?, self.unpack(&[self.layers[i].out])?);
        let wq = more.map(|q| self.unpack(&[q])).transpose()?;
        for &(r, n) in &parts {
            let t = &self.layers[i];
            let hc = t.hc.unwrap();
            match &t.mix {
                Mix::Dp { conv, dt, a: decay, norm, .. } => {
                    self.mm(mx(r), wm, pr, n, H, DP)?;
                    for w in within(ws, r, n) {
                        let ((hist, st), pr, co) = (self.dp_ptr(w.s, i), up(pr, w.at * DP), up(co, w.at * CONV));
                        self.run("pre_dp_mix", 16, [132, w.rows], &[A::P(pr), A::P(*conv), A::P(hist), A::P(co), A::U(w.pos)])?;
                        self.run("pre_dp_hist", 16, [CONV / 16, w.rows.min(3)], &[A::P(pr), A::P(hist), A::U(w.pos), A::U(w.rows)])?;
unsafe { self.fast.state(&self.l, st.wrapping_byte_add(self.places.current[w.s] * STATE), co, pr, *dt, *decay, up(o, w.at * 1536), w.rows)? };
                    }
                    self.run("pre_dp_out", 16, [24, n], &[A::P(o), A::P(pr), A::P(*norm), A::P(a), A::F(self.eps)])?;
                    self.mm(a, wo, y, n, 1536, H)?;
                }
                Mix::At { qn, qb, kv, .. } => {
                    self.mm(mx(r), wm, pr, n, H, AT)?;
                    if let Some(wq) = wq.filter(|_| within(ws, r, n).any(|w| w.pos + w.rows > SEEN)) {
                        self.run("pre_layernorm", 256, [1, n], &[A::P(mx(r)), A::P(*qn), A::P(*qb), A::P(xa), A::U(H), A::F(self.leps)])?;
                        self.mm(xa, wq, o, n, H, 512)?;
                    }
                    for w in within(ws, r, n) {
                        let ([ks, vs, ix], end) = (self.kv(w.s, *kv), w.pos + w.rows);
                        self.put(w.s, i, w.pos, w.rows, up(pr, w.at * AT), AT, FF)?;
                        // Die Auswahl braucht je Zeile einen Wert je Position: bei langem Kontext weniger Zeilen auf einmal.
                        let stride = end.next_multiple_of(16);
                        let most = if end > SEEN { ((self.co.p.size - 4096) / 4 / stride / 8 * 8).min(w.rows.next_multiple_of(8)) } else { w.rows };
                        for q in (0..w.rows).step_by(most) {
                            let (m, p, row) = (most.min(w.rows - q), w.pos + q, w.at + q);
                            let prq = up(pr, row * AT);
                            if end > SEEN {
                                self.pack(up(o, row * 512), xa, 4 * m, 128, false)?;
                                self.run("pre_ix_score", 16, [(p + m).div_ceil(16), m.div_ceil(8)], &[A::P(xa), A::P(ix), A::P(prq), A::P(co), A::U(m), A::U(p), A::U(stride)])?;
                                self.run("nano_ix_top", 1024, [1, m], &[A::P(co), A::P(self.sel.ptr()), A::U(p + 1), A::U(SEEN), A::U(stride), A::L(4096)])?;
                            }
                            unsafe { self.fast.attention(&self.l, prq, ks, vs, self.sel.ptr(), a, p, row, m)? };
                        }
                    }
                    self.mm(a, wo, y, n, FF, H)?;
                }
            }
            let next = match t.ffn_hc { Some(f) => vec![(f.read, t.ffn_norm, front)], None => self.reads(i + 1) };
            self.pre_write(r, hc, y, None, n, &next)?;
        }
        // Feed-Forward
        let Some(hc) = self.layers[i].ffn_hc else { return Ok(()) };
        let next = self.reads(i + 1);
        match &self.layers[i].ffn {
            Ff::None => unreachable!(),
            &Ff::Dense { up: u, down } => {
                self.used_w = 0;
                let (wu, wd) = (self.unpack(&[u])?, self.unpack(&[down])?);
                for &(r, n) in &parts {
                    self.mm(fx(r), wu, pr, n, H, 12288)?;
                    self.pack(pr, co, n, 12288, true)?;
                    self.mm(co, wd, y, n, 12288, H)?;
                    self.pre_write(r, hc, y, None, n, &next)?;
                }
            }
            Ff::Moe(w) => {
                let (lnorm, ws) = (w.lnorm, [w.lu, w.us, w.ds]);
                self.used_w = 0;
                let [lu, us, ds] = [self.unpack(&ws[..1])?, self.unpack(&ws[1..2])?, self.unpack(&ws[2..])?];
                self.tiles(i, total)?;
                for &(r, n) in &parts {
                    self.norm(up(self.eo.ptr(), r * TOP * LATENT), up(self.gw.ptr(), r * TOP), lnorm, a, None, TOP, LATENT, n, TOP, 0, LATENT)?;
                    self.mm(a, lu, y, n, LATENT, H)?;
                    self.mm(fx(r), us, y2, n, H, FF)?;
                    self.pack(y2, a, n, FF, true)?;
                    self.mm(a, ds, y2, n, FF, H)?;
                    self.pre_write(r, hc, y, Some(y2), n, &next)?;
                }
            }
        }
        Ok(())
    }
    /// Was Schicht `i` zu Beginn aus den Strömen liest: Gewichte der Ströme, Norm und Platz in `xs`. Hinter der letzten nichts.
    fn reads(&self, i: usize) -> Vec<(P, P, P)> {
        let t = &self.layers[i];
        let Some(hc) = t.hc else { return Vec::new() };
        let mut v = vec![(hc.read, t.norm, half(self.xs.ptr(), self.rows * H))];
        if let Ff::Moe(w) = &t.ffn { v.push((w.read, w.norm, self.xs.ptr())); }
        v
    }
    /// Norm vor dem Kopf: `h` ab Zeile 1.
    fn pre_end(&self, rows: usize) -> Result<(), E> {
        let (read, norm) = (self.m.mat("head_read").ptr, self.m.mat("head_norm").ptr);
        for r in (0..rows).step_by(PART) { let n = PART.min(rows - r); self.norm(up(self.x3.ptr(), r * 3 * H), read, norm, self.xa.ptr(), Some(up(self.h.ptr(), (r + 1) * H)), 3, H, n, 0, 0, H)?; }
        Ok(())
    }
    /// Ausgabe `y` (und `y2`) der Zeilen `r..r + rows` in die Ströme, dazu die Eingänge `next` (höchstens zwei, wie von `reads`).
    fn pre_write(&self, r: usize, hc: Hc, y: P, y2: Option<P>, rows: usize, next: &[(P, P, P)]) -> Result<(), E> {
        let at = |k: usize| next.get(k).map_or((hc.read, hc.read, self.xs.ptr()), |n| (n.0, n.1, half(n.2, r * H)));
        let ((c1, w1, a1), (c2, w2, a2)) = (at(0), at(1));
        self.run("pre_hc_write", 256, [1, rows], &[A::P(up(self.x3.ptr(), r * 3 * H)), A::P(hc.mix), A::P(hc.write), A::P(y), A::P(y2.unwrap_or(y)), A::U(y2.is_some() as usize),
            A::P(c1), A::P(w1), A::P(a1), A::P(c2), A::P(w2), A::P(a2), A::U(next.len()), A::F(self.eps), A::U(H)])
    }

    /// Experten über den ganzen Abschnitt: `lat` nach `eo`. Fehlende lädt die Copy-Engine gruppenweise voraus.
    fn tiles(&mut self, layer: usize, rows: usize) -> Result<(), E> {
        let Ff::Moe(w) = &self.layers[layer].ffn else { unreachable!() };
        self.routed[w.idx].wait()?;
        let (idx, down) = (w.idx, self.m.arena.shape(w.idx).part[2]);
        let bytes = self.m.arena.shape(idx).bytes;
        let ids: Vec<u32> = self.pool.ids.as_slice()[..rows * TOP * 4].as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
        // Je 8er-Block 64 KiB in `co` und 12 KiB in `pr`.
        let blocks = (self.co.p.size / (8 * FF * 2)).min(self.pr.p.size / (8 * LATENT * 2));
        let (plan, _) = self.pool.slots.plan(idx, &ids, TOP, blocks)?;
        let (copy, ev, _) = self.pool.copy.as_ref().unwrap();
        // Alles aus der vorigen Schicht ist fertig: Der Router dieser Schicht lief danach auf derselben Liste.
        for e in ev[..plan.len()].iter().flatten() { e.reset()?; }
        let (mem, a, mid, eo) = (self.pool.mem.ptr(), self.pr.ptr(), self.co.ptr(), self.eo.ptr());
        let (mut nt, mut ns) = (0, 0);
        for (i, b) in plan.iter().enumerate() {
            if !b.load.is_empty() {
                // SAFETY: `after` nennt den letzten Leser der überschriebenen Plätze, die Arena lebt so lange wie das Modell.
                unsafe {
                    if let Some(k) = b.after { copy.barrier_on(None, Some(&ev[k][1]))?; }
                    for &(e, at) in &b.load { copy.copy(mem.wrapping_byte_add(at) as *mut c_void, self.m.arena.expert(idx, e), bytes, None)?; }
                    copy.barrier_on(Some(&ev[i][0]), None)?;
                    self.l.barrier_on(None, Some(&ev[i][0]))?;
                }
            }
            let (tb, sb) = (b.tiles.len() * 16, b.slot.len() * 4);
            for (o, v) in self.pool.tiles_h.as_mut_slice()[nt..nt + tb].as_chunks_mut::<4>().0.iter_mut().zip(b.tiles.as_flattened()) { *o = v.to_le_bytes(); }
            for (o, v) in self.pool.slot_h.as_mut_slice()[ns..ns + sb].as_chunks_mut::<4>().0.iter_mut().zip(&b.slot) { *o = v.to_le_bytes(); }
            let (t, s) = (self.pool.tiles.ptr().wrapping_byte_add(nt), self.pool.slot.ptr().wrapping_byte_add(ns));
            // SAFETY: Jeder Start hat eigene Bereiche, der Host schreibt sie erst nach dem nächsten Router wieder.
            unsafe {
                self.l.copy(t as *mut c_void, self.pool.tiles_h.ptr.wrapping_add(nt) as P, tb, None)?;
                self.l.copy(s as *mut c_void, self.pool.slot_h.ptr.wrapping_add(ns) as P, sb, None)?;
            }
            self.run("pre_pack_tiles", 16, [LATENT / 16, b.slot.len() / 8], &[A::P(self.lat.ptr()), A::P(a), A::P(s), A::U(LATENT), A::U(1280)])?;
            unsafe { self.fast.experts(&self.l, a, mem, t, s, mid, eo, down, b.tiles.len())? };
            unsafe { self.l.barrier_on(Some(&ev[i][1]), None)? };
            (nt, ns) = (nt + tb, ns + sb);
        }
        Ok(())
    }

    /// MTP-Schlüssel für die Zeilen `from..to` (Zählung wie in `follow`), je Fenster an seine Stelle. Die erste Zeile einer Folge hat keinen.
    fn mtp_prefill(&mut self, ws: &[Win], from: usize, to: usize) -> Result<(), E> {
        let n = self.layers.len() - 1;
        let Mix::At { w, .. } = self.layers[n].mix else { unreachable!() };
        self.used_w = 0;
        let (eh, kvi) = (self.unpack(&[self.m.layer(n, "eh")])?, self.unpack(&[w])?);
        let (one, a, xa, y, pr) = (self.one.ptr(), self.a.ptr(), self.xa.ptr(), self.y.ptr(), self.pr.ptr());
        for r in (from..to).step_by(PART) {
            let m = PART.min(to - r);
            self.norm(up(self.emb.ptr as P, r * H), one, self.m.layer(n, "enorm").ptr, a, None, 1, H, m, 0, 0, 2 * H)?;
            self.norm(up(self.h.ptr(), r * H), one, self.m.layer(n, "hnorm").ptr, a, None, 1, H, m, 0, H, 2 * H)?;
            self.mm(a, eh, y, m, 2 * H, H)?;
            self.norm(y, one, self.layers[n].norm, xa, None, 1, H, m, 0, 0, H)?;
            self.mm(xa, kvi, pr, m, H, 640)?;
            for w in within(ws, r, m) {
                // `mtp` gleich `pos`: Den Schlüssel der ersten Zeile gibt es schon oder es gibt keinen.
                let skip = usize::from(w.pos == 0 || self.seqs[w.s].mtp == w.pos);
                if w.rows > skip { self.put(w.s, n, w.pos + skip - 1, w.rows - skip, up(pr, (w.at + skip) * 640), 640, 0)?; }
            }
        }
        Ok(())
    }

    // ---- Folgen ----

    /// So viele Bytes müsste der Expertenpool für `need` Token abgeben.
    pub fn lacks(&mut self, s: usize, need: usize) -> Result<usize, E> {
        if need > self.ctx { return Err("KV request exceeds context limit".into()); }
        if need <= self.seqs[s].cap { return Ok(0); }
        let n = need.next_multiple_of(grow::FLOOR).min(self.ctx);
        let size = [kv_bytes(n, self.i4), kv_bytes(n, self.i4), index_bytes(n, self.ix8)];
        let mut add = 0;
        for b in &self.seqs[s].kv { for (b, n) in b.iter().zip(size) { add += b.vm.as_ref().unwrap().additional(n)?; } }
        self.l.sync()?;
        Ok(add.saturating_sub((self.room)()?))
    }
    /// Platz für `need` Token. `false`: zu wenig VRAM, nichts geändert.
    pub fn ensure(&mut self, s: usize, need: usize) -> Result<bool, E> {
        if need > self.ctx { return Err("KV request exceeds context limit".into()); }
        if need <= self.seqs[s].cap { return Ok(true); }
        let n = need.next_multiple_of(grow::FLOOR).min(self.ctx);
        let size = [kv_bytes(n, self.i4), kv_bytes(n, self.i4), index_bytes(n, self.ix8)];
        let mut add = 0;
        for b in &self.seqs[s].kv { for (b, n) in b.iter().zip(size) { add += b.vm.as_ref().unwrap().additional(n)?; } }
        self.l.sync()?;
        let free = (self.room)()?;
        if add > free {
            let (n, now) = ((add - free).div_ceil(self.pool.slots.stride()) + 1, self.pool.slots.per_layer());
            if now < self.pool.least + n { eprintln!("KV growth needs {add} bytes, budget {free}"); return Ok(false); }
            self.pool.resize(&self.l, now - n)?;
            eprintln!("expert pool {now} -> {} places per layer for KV", now - n);
        }
        let mut bufs: Vec<_> = self.seqs[s].kv.iter_mut().flat_map(|b| b.iter_mut().zip(size)).collect();
        let before: Vec<_> = bufs.iter().map(|(b, _)| b.vm.as_ref().unwrap().mapped()).collect();
        for i in 0..bufs.len() {
            let n = bufs[i].1;
            let Err(e) = bufs[i].0.vm.as_mut().unwrap().extend(n) else { continue };
            // Ein anderer Prozess kann die Seiten seit der Abfrage genommen haben. Alles zurück auf die alte Größe.
            for ((b, _), n) in bufs.iter_mut().zip(before) { unsafe { b.vm.as_mut().unwrap().trim(n)? } }
            if grow::out_of_memory(e.code) { eprintln!("KV growth of {add} bytes failed: {e}"); return Ok(false); }
            return Err(e.into());
        }
        for (b, n) in bufs { b.p.size = n; }
        self.seqs[s].cap = n;
        Ok(true)
    }
    /// Gibt den KV einer gesicherten oder verworfenen Folge bis auf den Grundstock frei. `false`: Es gab nichts freizugeben.
    pub fn trim_idle(&mut self, s: usize) -> Result<bool, E> {
        if self.seqs[s].open.is_some() { return Err("Nano: Prüffenster ist noch offen".into()); }
        let n = self.ctx.min(grow::FLOOR);
        if self.seqs[s].cap <= n { return Ok(false); }
        self.l.sync()?;
        let size = [kv_bytes(n, self.i4), kv_bytes(n, self.i4), index_bytes(n, self.ix8)];
        let q = &mut self.seqs[s];
        // SAFETY: Alle Befehle sind fertig, und die Folge gilt danach als leer.
        for b in &mut q.kv { for (b, n) in b.iter_mut().zip(size) { unsafe { b.vm.as_mut().unwrap().trim(n)? } b.p.size = n; } }
        (q.cap, q.pos, q.mtp) = (n, 0, 0);
        // Was frei wurde, geht zurück an den Expertenpool.
        let now = self.pool.slots.per_layer();
        let n = (now + (self.room)()? / self.pool.slots.stride()).min(self.pool.most);
        if n > now + 1 { self.pool.resize(&self.l, n - 1)?; }
        Ok(true)
    }

    // ---- Sichern ----

    /// Speicherbereiche einer Folge: Zustand und, mit `kv` Token, die Schlüssel und Werte.
    fn regions(&self, s: usize, kv: usize) -> Vec<(P, usize)> {
        let q = &self.seqs[s];
        let mut v = vec![(q.h0[q.side].ptr(), H * 4)];
        for i in 0..q.dp.p.size / HISTORY {
            v.extend([(q.dp.ptr().wrapping_byte_add(i * HISTORY), HISTORY), (self.confirmed(s, i), STATE)]);
        }
        if kv > 0 {
            let size = [kv_bytes(kv, self.i4), kv_bytes(kv, self.i4), index_bytes(kv, self.ix8)];
            for b in &q.kv { v.extend(b.iter().zip(size).map(|(b, n)| (b.ptr(), n))); }
        }
        v
    }
    /// Alles, wovon die Bytefolge eines Abbilds abhängt. Wer `regions` oder die Bedeutung der Bytes ändert, zählt die erste Zahl hoch.
    pub fn snapshot_layout(&self) -> String {
        format!("nano 1 h={H} conv={CONV} state={STATE} i4={} mtp={} full={} marke={}{}", self.i4, self.mtp, self.snapshot_bytes(16), self.mark_bytes(), if self.ix8 { " index=i8" } else { "" })
    }
    /// Bytes eines Abbilds ohne KV.
    fn mark_bytes(&self) -> usize { self.snapshot_bytes(0) }
    /// Abbild aus einer Datei: `fill` schreibt genau `bytes` Bytes.
    pub fn snapshot_from(&self, pos: usize, full: bool, bytes: usize, fill: &mut dyn FnMut(&mut [u8]) -> Result<(), String>) -> Result<Snapshot<'m>, E> {
        if pos == 0 || pos > self.ctx || bytes != if full { self.snapshot_bytes(pos) } else { self.mark_bytes() } { return Err("Nano: Abbild passt nicht zum Modell".into()); }
        let mut s = Snapshot { d: &self.m.device, data: self.m.device.alloc_host(bytes, 4096)?, pos, full, lost: false };
        fill(&mut s.data.as_mut_slice()[..bytes])?;
        Ok(s)
    }
    /// VRAM, das der KV aller Folgen gerade belegt.
    pub fn kv_vram(&self) -> usize { self.seqs.iter().flat_map(|q| q.kv.iter().flatten()).map(|b| b.p.size).sum() }
    /// Bilder der Tokenfolge zum Ablegen, siehe `Images::pack`.
    pub fn pack_images(&self, ids: &[u32]) -> Option<Vec<u8>> { crate::images::pack(self.vision.as_ref().map(|v| &*v.1), ids) }
    pub fn adopt_images(&self, packed: &[u8], ids: &mut [u32]) -> bool { crate::images::adopt(self.vision.as_ref().map(|v| &*v.1), packed, ids) }
    /// Bytes eines vollen Abbilds von `pos` Token.
    pub fn snapshot_bytes(&self, pos: usize) -> usize {
        let q = &self.seqs[0];
        H * 4 + q.dp.p.size / HISTORY * (HISTORY + STATE) + q.kv.len() * (2 * kv_bytes(pos, self.i4) + index_bytes(pos, self.ix8))
    }
    /// Abbild im RAM. `full` aus: nur der Zustand, der KV bleibt im Platz. `reuse`: Speicher eines alten Abbilds.
    pub fn save(&mut self, s: usize, pos: usize, full: bool, budget: usize, reuse: Option<Snapshot<'m>>) -> Result<Snapshot<'m>, E> {
        if self.seqs[s].open.is_some() || self.seqs[s].pos != pos || pos == 0 { return Err("Nano: Abbild an falscher Stelle".into()); }
        let v = self.regions(s, if full { pos } else { 0 });
        let bytes: usize = v.iter().map(|r| r.1).sum();
        if bytes > budget { return Err(format!("Nano: Abbild braucht {bytes} Bytes, erlaubt {budget}").into()); }
        let mut to = match reuse { Some(o) if o.data.size == bytes => o, _ => Snapshot { d: &self.m.device, data: self.m.device.alloc_host(bytes, 4096)?, pos, full, lost: false } };
        (to.pos, to.full) = (pos, full);
        let mut at = 0;
        let mut pairs = Vec::new();
        for (p, n) in v { pairs.push((to.data.ptr.wrapping_add(at) as *mut c_void, p, n)); at += n; }
        to.lost = true;
        self.transfer(&pairs)?;
        to.lost = false;
        Ok(to)
    }
    /// Stellt ein Abbild wieder her. Ohne KV muss der Platz bis dorthin noch dieselben Token halten.
    pub fn load(&mut self, s: usize, from: &Snapshot<'m>) -> Result<(), E> {
        if self.seqs[s].open.is_some() || from.lost || !std::ptr::eq(from.d, &self.m.device) || (!from.full && from.pos > self.seqs[s].pos) { return Err("Nano: Abbild passt nicht".into()); }
        if !self.ensure(s, from.pos)? { return Err("KV growth exceeds VRAM budget".into()); }
        let mut at = 0;
        let mut pairs = Vec::new();
        for (p, n) in self.regions(s, if from.full { from.pos } else { 0 }) { pairs.push((p as *mut c_void, from.data.ptr.wrapping_add(at) as P, n)); at += n; }
        if at != from.data.size { return Err("Nano: Abbild hat eine andere Größe".into()); }
        self.transfer(&pairs)?;
        let q = &mut self.seqs[s];
        (q.pos, q.mtp) = (from.pos, from.pos - 1);
        Ok(())
    }
    fn transfer(&mut self, pairs: &[(*mut c_void, P, usize)]) -> Result<(), E> {
        self.broken = true;
        // SAFETY: Die Bereiche kommen aus `regions` und dem gleich großen Abbild, und `sync` wartet, bevor jemand sie freigibt.
        for &(to, from, n) in pairs { unsafe { self.l.copy(to, from, n, None)? }; }
        self.l.sync()?;
        self.broken = false;
        Ok(())
    }
    /// Falsch: Eine Übertragung schlug fehl, die Folgen gelten nicht mehr.
    pub fn healthy(&self) -> bool { !self.broken }

    /// Token ab `pos` rechnen. `pos` 0 beginnt neu. Mit `last` die Logits der letzten Zeile.
    pub fn step(&mut self, s: usize, pos: usize, ids: &[u32], last: bool) -> Result<Option<Vec<f32>>, E> {
        if !self.encode_images(ids)? { return Err(BAD_IMAGE.into()); }
        Ok(self.prefill(true, &[(s, pos, ids, last)], None)?.unwrap().pop().unwrap())
    }
    /// Abschnitte mehrerer Folgen in einem Durchgang. `None`: Nach `until` hat er zwischen zwei Schichten angehalten und geht mit
    /// denselben Aufträgen weiter. Bis dahin dürfen die anderen Folgen alles, diese nichts. Ein kurzer Durchgang bis `SHORT` Zeilen läuft
    /// auch, während ein langer wartet.
    pub fn prefill(&mut self, long: bool, jobs: &[Job], until: Option<Instant>) -> Result<Option<Vec<Option<Vec<f32>>>>, E> {
        let mut at = 0;
        let ws: Vec<Win> = jobs.iter().map(|j| { let w = Win { s: j.0, pos: j.1, at, rows: j.2.len() }; at += w.rows; w }).collect();
        let ids: Vec<u32> = jobs.iter().flat_map(|j| j.2).copied().collect();
        // Ohne Rücknahme darf der kurze Pfad am bestätigten Platz weiterschreiben.
        let few = ws.iter().all(|w| w.rows <= WINDOW) && at <= LANES;
        let lane = usize::from(long);
        if self.pass[lane].is_none() {
            if at == 0 || at > if long { self.rows } else { SHORT } || ws.iter().enumerate().any(|(i, w)| w.rows == 0 || ws[..i].iter().any(|v| v.s == w.s)) { return Err(format!("Nano: Durchgang mit {at} Token").into()); }
            for w in &ws { self.begin(w.s, w.pos, w.rows)?; }
            if few {
                self.trunk(&ws, &ids, false)?;
                return Ok(Some(self.end(&ws, &jobs.iter().map(|j| j.3).collect::<Vec<_>>())?));
            }
        }
        // Nach einem Fehler gelten die Folgen nicht mehr, darum darf der Tausch dann offen bleiben.
        self.swap_own(lane);
        let mut pass = match self.pass[lane].take() {
            Some(p) if p.ws == ws => p,
            Some(_) => return Err("Nano: anderer Durchgang ist offen".into()),
            None => {
                self.embed(&ids)?;
                self.run("nano_embed", 64, [H / 64, at], &[A::P(self.emb.ptr as P), A::P(self.x3.ptr()), A::U(3), A::U(H)])?;
                Pass { ws, last: jobs.iter().map(|j| j.3).collect(), layer: 0 }
            }
        };
        let from = pass.layer;
        while pass.layer < self.layers.len() - 1 {
            self.pre_layer(&pass.ws, pass.layer, pass.layer > from)?;
            pass.layer += 1;
            if until.is_some_and(|t| Instant::now() >= t) {
                // Der Decode tauscht gleich Experten aus, die diese Schicht noch liest.
                self.l.sync()?;
                self.pass[lane] = Some(pass);
                self.swap_own(lane);
                return Ok(None);
            }
        }
        self.pre_end(at)?;
        let out = self.end(&pass.ws, &pass.last)?;
        self.swap_own(lane);
        Ok(Some(out))
    }
    fn swap_own(&mut self, lane: usize) {
        std::mem::swap(&mut self.x3, &mut self.own[lane].0);
        std::mem::swap(&mut self.emb, &mut self.own[lane].1);
    }
    /// Abschluss aller Fenster, deren Ausgänge in `h` ab Zeile 1 stehen: gesuchte Logits holen, Folgen weiterstellen.
    fn end(&mut self, ws: &[Win], last: &[bool]) -> Result<Vec<Option<Vec<f32>>>, E> {
        let n = last.iter().filter(|&&l| l).count();
        for (k, (w, _)) in ws.iter().zip(last).filter(|x| *x.1).enumerate() {
            unsafe { self.l.copy(up(self.z.ptr(), k * H) as *mut c_void, up(self.h.ptr(), (w.at + w.rows) * H), H * 4, None)? };
        }
        if n > 0 {
            self.gemv(self.m.mat("head"), self.z.ptr(), self.lo.ptr(), Out::Plain, n, V)?;
            unsafe { self.l.copy(self.out_h.ptr as *mut c_void, self.lo.ptr(), n * V * 4, None)? };
        }
        self.follow(ws, &ws.iter().map(|w| w.rows).collect::<Vec<_>>())?;
        self.l.sync()?;
        let mut rows = self.out_h.as_slice().chunks(V * 4).map(|r| r.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect());
        Ok(last.iter().map(|&l| if l { rows.next() } else { None }).collect())
    }
    fn begin(&mut self, s: usize, pos: usize, rows: usize) -> Result<(), E> {
        if self.seqs[s].open.is_some() { return Err("Nano: Prüffenster ist noch offen".into()); }
        if pos != 0 && pos != self.seqs[s].pos { return Err(format!("Nano: Position {pos}, Folge steht bei {}", self.seqs[s].pos).into()); }
        if !self.ensure(s, pos + rows)? { return Err("KV growth exceeds VRAM budget".into()); }
        if pos == 0 {
            let q = &mut self.seqs[s];
            (q.pos, q.mtp) = (0, 0);
            let layers = q.dp.p.size / HISTORY;
            // Die Folge besitzt den gesamten Faltungsring, aber nur ihre aktuelle Matrix.
            unsafe { self.l.zero(q.dp.p.ptr, q.dp.p.size)?; }
            for i in 0..layers {
                unsafe { self.l.zero(self.confirmed(s, i) as *mut _, STATE)?; }
            }
        }
        Ok(())
    }

    /// `n` Vorschläge nach dem bestätigten, noch nicht gerechneten Token `last`: (Token, Wahrscheinlichkeit).
    pub fn draft(&mut self, s: usize, pos: usize, last: u32, n: usize) -> Result<Vec<(u32, f32)>, E> { Ok(self.draft_group(&[(s, pos, last, n)])?.pop().unwrap()) }
    /// Dasselbe für bis zu vier Folgen zugleich (ab fünf bleiben höchstens drei Zeilen für Entwürfe): (Folge, Position, Token, Zahl). Eine unsichere Kette endet früher.
    #[allow(clippy::type_complexity)]
    pub fn draft_group(&mut self, jobs: &[(usize, usize, u32, usize)]) -> Result<Vec<Vec<(u32, f32)>>, E> {
        if jobs.is_empty() || jobs.len() > DRAFT_SLOTS { return Err(format!("Nano: Vorschläge für {} Folgen", jobs.len()).into()); }
        for (i, &(s, pos, ..)) in jobs.iter().enumerate() {
            let q = &self.seqs[s];
            if !self.mtp || pos == 0 || q.pos != pos || q.open.is_some() || q.mtp + 1 < pos || jobs[..i].iter().any(|j| j.0 == s) { return Err("Nano: kein Vorschlag an dieser Stelle".into()); }
        }
        let mut out = vec![Vec::new(); jobs.len()];
        // Laufende Ketten: Nummer des Auftrags, letztes Token, Sicherheit bis hierher.
        let mut live = Vec::new();
        // Zeilen pos - 1 bis pos + n - 2 des MTP-KV.
        for (i, &(s, pos, last, n)) in jobs.iter().enumerate() { if n > 0 && self.ensure(s, pos + n)? { live.push((i, last, 1f32)); } }
        let (b, one, x3, x, hs) = (self.layers.len() - 1, self.one.ptr(), self.x3.ptr(), self.x.ptr(), self.h.ptr());
        let row = |to: usize, from: P| unsafe { self.l.copy(up(hs, to * H) as *mut c_void, from, H * 4, None) };
        for (k, l) in live.iter().enumerate() { let q = &self.seqs[jobs[l.0].0]; row(k, q.h0[q.side].ptr())?; }
        let norm = self.layers[b].ffn_norm;
        // Die erste Zeile (Token pos) schreibt jede laufende Kette, auch wenn ihr Vorschlag dann wegfällt.
        for l in &live { self.seqs[jobs[l.0].0].mtp = jobs[l.0].1; }
        let mut step = 0;
        while !live.is_empty() {
            let rows = live.len();
            let ws: Vec<Win> = live.iter().enumerate().map(|(at, l)| Win { s: jobs[l.0].0, pos: jobs[l.0].1 - 1 + step, at, rows: 1 }).collect();
            self.embed(&live.iter().map(|l| l.1).collect::<Vec<_>>())?;
            self.mtp_in(hs, 0, rows)?;
            self.enter()?;
            self.route(b, rows)?;
            self.mixer_in(b, rows)?;
            self.experts(b, rows)?;
            self.mixer(&ws, b, false)?;
            self.add(x3, self.y.ptr(), rows)?;
            self.rms(x3, one, norm, x, 1, H, rows, 0, H)?;
            self.moe(b, rows)?;
            self.leave();
            self.add(x3, self.y.ptr(), rows)?;
            self.rms(x3, one, self.m.layer(b, "mtp_norm").ptr, hs, 1, H, rows, 0, H)?;
            let name = ["nano_head_pick", "nano_head_pick_2", "nano_head_pick_3", "nano_head_pick_4"][rows - 1];
            self.run(name, 64, [PICK / 8, 1], &[A::P(self.m.mat("head").ptr), A::P(self.high.ptr()), A::P(hs), A::P(self.lo.ptr()), A::P(self.pick.ptr()), A::U(V), A::U(H), A::U(PICK)])?;
            let top = self.choose(&live.iter().map(|l| self.seqs[jobs[l.0].0].noise.map(|n| Noise { index: n.index + step as u32, ..n })).collect::<Vec<_>>())?;
            step += 1;
            let mut next = Vec::with_capacity(rows);
            for (k, (&(i, _, sure), t)) in live.iter().zip(top).enumerate() {
                let (tok, sure) = (t.0, sure * t.1);
                if sure < self.sure { continue; }
                out[i].push((tok, t.1));
                // Der nächste kann nur unsicherer sein.
                if sure * 0.8 < self.sure || step == jobs[i].3 { continue; }
                if next.len() < k { unsafe { self.l.copy(up(hs, next.len() * H) as *mut c_void, up(hs, k * H), H * 4, None)? }; }
                next.push((i, tok, sure));
            }
            live = next;
        }
        Ok(out)
    }
    /// Vorschlag je Zeile aus den Logits der Liste in `lo`: (Token, Aussicht auf einen Treffer). Mit Rauschen so gezogen, wie es
    /// danach der Sampler tut, sonst der beste.
    fn choose(&mut self, noise: &[Option<Noise>]) -> Result<Vec<(u32, f32)>, E> {
        let best = if noise.contains(&None) { self.top(noise.len(), PICK)? } else { Vec::new() };
        if noise.iter().any(Option::is_some) {
            unsafe { self.l.copy(self.out_h.ptr as *mut c_void, self.lo.ptr(), noise.len() * PICK * 4, None)? };
            self.l.sync()?;
        }
        // SAFETY: Seitenweise ausgerichteter Puffer, jedes Bitmuster ist ein f32.
        let all = unsafe { std::slice::from_raw_parts(self.out_h.ptr as *const f32, noise.len() * PICK) };
        noise.iter().enumerate().map(|(r, n)| match n {
            Some(n) => n.draft(&all[r * PICK..][..PICK], &self.picked).ok_or_else(|| "Nano: kein Vorschlag".into()),
            None => Ok((self.picked[best[r].0 as usize], best[r].2)),
        }).collect()
    }
    /// Rauschen der nächsten Ziehung dieser Folge, ohne: Vorschläge sind die besten.
    pub fn next_noise(&mut self, s: usize, noise: Option<Noise>) { self.seqs[s].noise = noise; }
    /// Je Zeile das beste von `n` Logits in `lo`: (Nummer, Logit, Wahrscheinlichkeit).
    fn top(&mut self, rows: usize, n: usize) -> Result<Vec<(u32, f32, f32)>, E> {
        self.run("nano_top1", 1024, [1, rows], &[A::P(self.lo.ptr()), A::P(self.best.ptr()), A::U(n)])?;
        unsafe { self.l.copy(self.out_h.ptr as *mut c_void, self.best.ptr(), rows * 16, None)? };
        self.l.sync()?;
        let f = |b: &[u8]| f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        Ok(self.out_h.as_slice()[..rows * 16].as_chunks::<16>().0.iter().map(|b| (f(b).to_bits(), f(&b[4..]), f(&b[8..]))).collect())
    }
    /// Rechnet bis zu vier Token ab `pos` auf Probe: bestes Folgetoken je Zeile und sein Logit. Danach `accept`.
    pub fn verify(&mut self, s: usize, pos: usize, ids: &[u32]) -> Result<Vec<(u32, f32)>, E> { Ok(self.verify_group(&[(s, pos, ids)])?.pop().unwrap()) }
    /// Dasselbe für mehrere Folgen in einem Durchgang, zusammen bis zu acht Zeilen. Danach `accept_group`.
    #[allow(clippy::type_complexity)]
    pub fn verify_group(&mut self, jobs: &[(usize, usize, &[u32])]) -> Result<Vec<Vec<(u32, f32)>>, E> {
        let ids: Vec<u32> = jobs.iter().flat_map(|j| j.2.iter().copied()).collect();
        if ids.is_empty() || ids.len() > LANES || jobs.iter().any(|j| j.2.is_empty() || j.2.len() > WINDOW) { return Err(format!("Nano: Prüffenster mit {} Zeilen", ids.len()).into()); }
        if self.seqs.iter().any(|q| q.open.is_some()) || jobs.iter().enumerate().any(|(i, j)| jobs[..i].iter().any(|k| k.0 == j.0)) { return Err("Nano: Prüffenster ist noch offen".into()); }
        let mut ws = Vec::with_capacity(jobs.len());
        for &(s, pos, w) in jobs { ws.push(Win { s, pos, at: lanes(&ws), rows: w.len() }); self.begin(s, pos, w.len())?; }
        let note = self.spans.as_mut().is_some_and(|t| { t.1 += 1; t.1 % 16 == 0 });
        if note { ikarus_l0::trace::start(&self.m.device, 8192)?; }
        self.trunk(&ws, &ids, true)?;
        for &w in &ws { self.seqs[w.s].open = Some(w); }
        let top = self.head(ids.len())?;
        if let (true, Some((f, i))) = (note, &mut self.spans) {
            let mut text = String::new();
            for t in ikarus_l0::trace::take(&self.m.device)? { text += &format!("{i} {} {:x} {:.0} {:.0} {:.0} {}\n", ids.len(), t.list, t.start, t.end, t.queued, t.name); }
            std::io::Write::write_all(f, text.as_bytes())?;
        }
        Ok(ws.iter().map(|w| top[w.at..w.at + w.rows].to_vec()).collect())
    }
    /// Bestes Token je Zeile hinter `trunk`, dazu die `BEST` besten in `near`.
    fn head(&mut self, rows: usize) -> Result<Vec<(u32, f32)>, E> {
        const EDGES: usize = LANES * V / SECTION * CUT.1 * 8;
        let (w, x, lo, sel, out, parts) = (self.m.mat("head").ptr, up(self.h.ptr(), H), self.lo.ptr(), self.sel.ptr(), self.out_h.ptr as P, V / SECTION);
        let name = ["nano_head_high", "nano_head_high_2", "nano_head_high_3", "nano_head_high_4", "nano_head_high_5", "nano_head_high_6", "nano_head_high_7", "nano_head_high_8"][rows - 1];
        self.run(name, 64, [V / 8, 1], &[A::P(w), A::P(self.high.ptr()), A::P(x), A::P(lo), A::P(self.pick.ptr()), A::U(V), A::U(H), A::U(V)])?;
        self.run("nano_head_cut", 1024, [parts, rows], &[A::P(lo), A::P(sel), A::P(out.wrapping_byte_add(EDGES)), A::U(V), A::U(CUT.0), A::U(CUT.1), A::L(4096)])?;
        self.run("nano_head_exact", 64, [rows * parts * CUT.1 / 16, 1], &[A::P(w), A::P(x), A::P(sel), A::P(out), A::U(V), A::U(H), A::U(parts * CUT.1)])?;
        self.l.sync()?;
        let host = self.out_h.as_slice();
        let word = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        self.near.clear();
        self.head_gaps.clear();
        // Abstand je Zeile immer erfassen, auch wenn eine Zeile den Rückfall auslöst.
        let margin = head_margin();
        let mut ok = true;
        for r in 0..rows {
            let mut v: Vec<(u32, f32)> = host[r * parts * CUT.1 * 8..][..parts * CUT.1 * 8].as_chunks::<8>().0.iter().map(|b| (word(b), f32::from_bits(word(&b[4..])))).filter(|c| c.0 != !0).collect();
            let edge = host[EDGES + r * parts * 4..][..parts * 4].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).fold(f32::NEG_INFINITY, f32::max);
            let order = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
            if v.len() > BEST { v.select_nth_unstable_by(BEST, order); v.truncate(BEST); }
            v.sort_unstable_by(order);
            let valid = v.len() >= BEST && v[0].1.is_finite();
            let gap = if valid { v[BEST - 1].1 - edge } else { f32::NEG_INFINITY };
            self.head_gaps.push(gap);
            // Auch NaN und unvollständige Kandidaten fallen hier sicher durch.
            if !(valid && gap >= margin) { ok = false; }
            if ok { self.near.push(v); }
        }
        if !ok { self.near.clear(); }
        if self.near.len() == rows { return Ok(self.near.iter().map(|v| v[0]).collect()); }
        self.gemv(self.m.mat("head"), x, lo, Out::Plain, rows, V)?;
        Ok(self.top(rows, V)?.into_iter().map(|t| (t.0, t.1)).collect())
    }
    /// Die `BEST` höchsten Logits je Zeile der offenen Prüffenster, absteigend. None: Es gibt nur alle, siehe `verify_rows`.
    pub fn verify_best(&self, rows: usize) -> Option<&[Vec<(u32, f32)>]> { (rows > 0 && self.near.len() == rows).then_some(&self.near) }
    /// Gemessener Abstand `v[BEST - 1] - edge` je Zeile des letzten `head()`-Aufrufs.
    pub fn verify_gaps(&self) -> &[f32] { &self.head_gaps }
    /// Zum Messen von `MARGIN`: die groben Werte der offenen Prüffenster aus den oberen vier Bit. None: `head` hat schon ganz gerechnet.
    /// Vor `verify_rows` rufen, das überschreibt sie.
    pub fn verify_coarse(&mut self, rows: usize) -> Result<Option<Vec<f32>>, E> {
        if rows == 0 || self.near.len() != rows { return Ok(None); }
        unsafe { self.l.copy(self.out_h.ptr as *mut c_void, self.lo.ptr(), rows * V * 4, None)? };
        self.l.sync()?;
        Ok(Some(self.out_h.as_slice()[..rows * V * 4].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()))
    }
    /// Logits aller Zeilen der offenen Prüffenster, in deren Reihenfolge.
    pub fn verify_rows(&mut self, rows: usize) -> Result<&[f32], E> {
        if rows == 0 || self.seqs.iter().filter_map(|q| q.open).map(|w| w.rows).sum::<usize>() != rows { return Err("Nano: kein Prüffenster".into()); }
        if !std::mem::take(&mut self.near).is_empty() { self.gemv(self.m.mat("head"), up(self.h.ptr(), H), self.lo.ptr(), Out::Plain, rows, V)?; }
        unsafe { self.l.copy(self.out_h.ptr as *mut c_void, self.lo.ptr(), rows * V * 4, None)? };
        self.l.sync()?;
        // SAFETY: seitenweise ausgerichtet, jede Bitfolge ist ein f32, und die Karte ist fertig.
        Ok(unsafe { std::slice::from_raw_parts(self.out_h.ptr as *const f32, rows * V) })
    }
    /// Die ersten `rows` Zeilen des Prüffensters gelten, der Rest ist nie geschehen.
    pub fn accept(&mut self, s: usize, rows: usize) -> Result<(), E> {
        if self.seqs.iter().enumerate().any(|(i, q)| (i == s) != q.open.is_some()) { return Err("Nano: kein einzelnes Prüffenster".into()); }
        self.accept_group(&[rows])
    }
    /// Zeilen, die gelten, je Fenster in der Reihenfolge von `verify_group`.
    pub fn accept_group(&mut self, keep: &[usize]) -> Result<(), E> {
        let mut ws: Vec<Win> = self.seqs.iter().filter_map(|q| q.open).collect();
        ws.sort_by_key(|w| w.at);
        if ws.is_empty() || ws.len() != keep.len() || ws.iter().zip(keep).any(|(w, &n)| n > w.rows) { return Err("Nano: andere Zeilen als geprüft".into()); }
        for (w, &n) in ws.iter().zip(keep) {
            self.seqs[w.s].open = None;
            self.places.accept(w, n);
        }
        self.follow(&ws, keep)
    }
}

impl Drop for Nano<'_> {
    fn drop(&mut self) {
        if let Some(c) = &self.workers { c.stop(); }
        // Offene Arbeit abwarten. Gelingt das nicht, bleiben die Puffer bis zum Prozessende belegt.
        let done = self.l.sync().is_ok() && self.chains.l.sync().is_ok() && self.pool.copy.as_ref().is_none_or(|c| c.0.sync().is_ok());
        if !done { crate::buf::keep_buffers(); return; }
        for b in [&self.emb, &self.own[0].1, &self.own[1].1, &self.ids_h, &self.out_h].into_iter().chain(self.workers.iter().flat_map(|c| [&c.x, &c.out, &c.at])) { let _ = unsafe { self.m.device.free(b.ptr as _) }; }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shared_places() {
        for slots in 1..=8 {
            let mut p = DpPlaces::new(slots);
            let total = slots + (slots * WINDOW).min(LANES);
            assert_eq!(p.stride(), total * STATE);
            for step in 0..80 {
                let width = 1 + step % WINDOW;
                let count = slots.min(LANES / width);
                let before = p.current.clone();
                let mut expected = before.clone();
                let spare = p.spare.clone();
                for j in 0..count {
                    let s = (step + j) % slots;
                    let w = Win { s, at: j * width, rows: width, pos: 0 };
                    let targets = p.targets(&w, true);
                    let inplace = p.targets(&w, false);
                    for i in 0..width {
                        assert_eq!((targets >> (4 * i)) & 15, spare[w.at + i]);
                        assert_eq!((inplace >> (4 * i)) & 15, before[s]);
                    }
                    let keep = (step / WINDOW + j) % (width + 1);
                    if keep > 0 { expected[s] = spare[w.at + keep - 1]; }
                    p.accept(&w, keep);
                }
                assert_eq!(expected, p.current);
                let mut all = p.current.clone();
                all.extend_from_slice(&p.spare);
                all.sort_unstable();
                assert_eq!(all, (0..total).collect::<Vec<_>>());
            }
        }
    }
    #[test]
    fn sizes() {
        assert_eq!((kv_bytes(1, true), kv_bytes(16, true), kv_bytes(17, true)), (2112, 2112, 4224));
        assert_eq!((index_bytes(1, false), index_bytes(16, false), index_bytes(4096, false), index_bytes(17, true)), (4096, 4096, 1 << 20, 4224));
        assert_eq!(DP, CONV + 1536 + 24 + 72);
    }
}
