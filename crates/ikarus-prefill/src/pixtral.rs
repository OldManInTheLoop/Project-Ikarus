//! Bildkodierer von Mistral 5 Nano (mmproj `pixtral` mit Patch-Merger) auf der B70: `kernels/esimd_vit.cpp` mit `-DPIXTRAL`.
//! Rechenweg nach vLLM `models/pixtral.py`, geprüft mit `ikarus-engine/checks/pixtral_ref.py`. Speicher und Aufruf wie bei `vit`:
//! Die Gewichte liegen in FP16 gepackt im Host-RAM und nur während eines Bildes auf der Karte.
use crate::vit::{Linear, Patches, Weights, f16, pack, padded, put};
use ikarus_l0::{CmdList, Device, HostBuf, Kernel, Module};
use ikarus_loader::GgufFile;
use std::{ffi::c_void, fs::File, path::Path, sync::Mutex};

type P = *const c_void;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const E: usize = 2048;
const HEADS: usize = 16;
const D: usize = 128;
const FF: usize = 6144;
/// Kante eines Patches, seine Werte und diese auf 16 aufgefüllt.
pub const EDGE: usize = 14;
const PATCH: usize = 3 * EDGE * EDGE;
const PATCH_PAD: usize = PATCH.next_multiple_of(16);
/// Um diesen Faktor kleiner liefert `ik_vit_glu` das Produkt, damit es in FP16 passt. `ffn_down` gleicht ihn aus, beides exakt.
const GLU: f32 = 16.0;
/// Patches je Abschnitt der zeilenweisen Produkte.
const CHUNK: usize = 4096;
/// So viele Patches rechnet ein Start der Attention mit allen Köpfen; darüber laufen die Köpfe einzeln.
const ATTN_JOINT: usize = 16384;

/// `px` [rows*cols][3][14][14], schon normiert, Patches in Vierergruppen (2x2).
pub fn patches(rows: usize, cols: usize, px: &[f32]) -> std::result::Result<Patches, String> {
    if px.len() != rows * cols * PATCH { return Err(format!("Bild: {} Werte für {rows} x {cols} Patches", px.len())); }
    let mut out = vec![0; rows * cols * PATCH_PAD * 2];
    for (o, p) in out.chunks_exact_mut(PATCH_PAD * 2).zip(px.chunks_exact(PATCH)) {
        for (o, &v) in o.as_chunks_mut::<2>().0.iter_mut().zip(p) { *o = f16(v).to_le_bytes(); }
    }
    Ok(Patches { rows, cols, px: out })
}

struct Block { ln1: usize, qkv: Linear, out: Linear, ln2: usize, up: Linear, down: Linear }
/// Was an einer Stelle der Gewichte steht.
enum Part {
    /// Matrizen mit gleichem Eingang untereinander, mal Faktor.
    Rows(Vec<String>, Linear, f32),
    Norm(String, usize),
    /// 588 Werte je Zeile, auf 592 aufgefüllt.
    Patch(Linear),
    /// Die Datei ordnet nach Dimension, dann nach Patch (`unfold`). Hier liegen die vier Patches hintereinander.
    Merge(Linear),
}
impl Part {
    fn span(&self) -> (usize, usize) {
        match self { Part::Rows(_, l, _) | Part::Patch(l) | Part::Merge(l) => (l.w, l.n * l.k * 2), Part::Norm(_, at) => (*at, E * 4) }
    }
    fn fill(&self, m: &Weights, out: &mut [u8]) -> std::result::Result<(), String> {
        match self {
            Part::Norm(name, _) => put(out, m.floats(name, E)?),
            Part::Rows(names, l, scale) => {
                let n = l.n / names.len();
                for (name, out) in names.iter().zip(out.chunks_exact_mut(n * l.k * 2)) {
                    let mut w = m.floats(name, n * l.k)?;
                    for w in &mut w { *w *= scale; }
                    pack(&w, Linear { n, ..*l }, out);
                }
            }
            Part::Patch(l) => {
                let mut w = vec![0f32; l.n * l.k];
                for (o, i) in w.chunks_exact_mut(PATCH_PAD).zip(m.floats("v.patch_embd.weight", E * PATCH)?.chunks_exact(PATCH)) { o[..PATCH].copy_from_slice(i); }
                pack(&w, *l, out);
            }
            Part::Merge(l) => {
                let mut w = vec![0f32; l.n * l.k];
                for (o, i) in w.chunks_exact_mut(4 * E).zip(m.floats("mm.patch_merger.weight", l.n * l.k)?.chunks_exact(4 * E)) {
                    for (d, i) in i.as_chunks::<4>().0.iter().enumerate() { for p in 0..4 { o[p * E + d] = i[p]; } }
                }
                pack(&w, *l, out);
            }
        }
        Ok(())
    }
}

pub struct Pixtral<'d> {
    d: &'d Device,
    blob: HostBuf,
    blocks: Vec<Block>,
    patch: Linear, pre: usize, ln: usize, merge: Linear, fc1: Linear, fc2: Linear,
    /// Breite der Ausgabe, muss zum Sprachmodell passen.
    pub dim: usize,
    k_ln: Kernel, k_pre: Kernel, k_add: Kernel, k_half: Kernel, k_tanh: Kernel, k_store: Kernel, k_split: Kernel, k_attn: Kernel, k_glu: Kernel,
    _m: Module,
}
impl Drop for Pixtral<'_> { fn drop(&mut self) { let _ = unsafe { self.d.free(self.blob.ptr as *mut c_void) }; } }

impl<'d> Pixtral<'d> {
    pub fn load(d: &'d Device, path: &Path) -> Result<Self> {
        let g = GgufFile::open(path)?;
        let num = |k: &str| g.get(&format!("clip.vision.{k}")).and_then(|v| v.as_u64()).map(|v| v as usize).ok_or(format!("mmproj: {k} fehlt"));
        if g.get("clip.projector_type").and_then(|v| v.as_str()) != Some("pixtral") { return Err("mmproj: Mistral 5 Nano braucht clip.projector_type = pixtral".into()); }
        for (k, v) in [("embedding_length", E), ("feed_forward_length", FF), ("attention.head_count", HEADS), ("patch_size", EDGE), ("spatial_merge_size", 2)] {
            if num(k)? != v { return Err(format!("mmproj: {k} ist {}, erwartet {v}", num(k)?).into()); }
        }
        let (layers, dim) = (num("block_count")?, num("projection_dim")?);
        if !dim.is_multiple_of(16) { return Err("mmproj: Form".into()); }
        let m = Weights { f: File::open(path)?, g };
        // Vorn der gemeinsame Bias: Dieses Modell hat keinen.
        let zeros = (2 * FF.max(E * 2) * 4).next_multiple_of(64);
        let (mut at, mut parts) = (zeros, Vec::new());
        let mut linear = |k: usize, n: usize, part: &dyn Fn(Linear) -> Part| { let l = Linear { w: at, b: 0, n, k }; at += n * k * 2; parts.push(part(l)); l };
        let named = |names: Vec<String>, scale: f32| move |l| Part::Rows(names.clone(), l, scale);
        let patch = linear(PATCH_PAD, E, &Part::Patch);
        let merge = linear(4 * E, E, &Part::Merge);
        let (fc1, fc2) = (linear(E, dim, &named(vec!["mm.1.weight".into()], 1.0)), linear(dim, dim, &named(vec!["mm.2.weight".into()], 1.0)));
        let mut blocks: Vec<Block> = (0..layers).map(|i| {
            let mut l = |s: &[&str], k, n| linear(k, n, &named(s.iter().map(|s| format!("v.blk.{i}.{s}.weight")).collect(), if s == ["ffn_down"] { GLU } else { 1.0 }));
            Block { ln1: 0, qkv: l(&["attn_q", "attn_k", "attn_v"], E, 3 * E), out: l(&["attn_out"], E, E), ln2: 0, up: l(&["ffn_gate", "ffn_up"], E, 2 * FF), down: l(&["ffn_down"], FF, E) }
        }).collect();
        let mut norm = |name: String| { parts.push(Part::Norm(name + ".weight", at)); at += E * 4; at - E * 4 };
        for (i, b) in blocks.iter_mut().enumerate() { (b.ln1, b.ln2) = (norm(format!("v.blk.{i}.ln1")), norm(format!("v.blk.{i}.ln2"))); }
        let (pre, ln) = (norm("v.pre_ln".into()), norm("mm.input_norm".into()));
        let md = d.module_native(include_bytes!(concat!(env!("OUT_DIR"), "/esimd_vit_pixtral.bin")))?;
        let kernel = |n: &str| -> Result<Kernel> { let n = format!("ik_vit_{n}"); let k = md.kernel(&format!("_ZTS{}{n}", n.len()))?; k.group_size(1, 1, 1)?; Ok(k) };
        let mut v = Pixtral { d, blob: d.alloc_host(at, 64)?, blocks, patch, pre, ln, merge, fc1, fc2, dim,
            k_ln: kernel("ln")?, k_pre: kernel("pre")?, k_add: kernel("mm_add")?, k_half: kernel("mm_half")?, k_tanh: kernel("mm_tanh")?, k_store: kernel("mm_store")?,
            k_split: kernel("split")?, k_attn: kernel("attn")?, k_glu: kernel("glu")?, _m: md };
        // Die Teile liegen lückenlos hintereinander.
        let (zero, mut rest) = v.blob.as_mut_slice().split_at_mut(zeros);
        zero.fill(0);
        let mut jobs = Vec::new();
        for p in &parts { let (a, b) = rest.split_at_mut(p.span().1); jobs.push((p, a)); rest = b; }
        let jobs = Mutex::new(jobs);
        let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
        std::thread::scope(|s| (0..workers).map(|_| s.spawn(|| loop {
            let Some((p, out)) = jobs.lock().unwrap().pop() else { return Ok::<(), String>(()) };
            p.fill(&m, out)?;
        })).collect::<Vec<_>>().into_iter().try_for_each(|h| h.join().map_err(|_| "mmproj: Ladefehler".to_owned())?))?;
        Ok(v)
    }

    /// Gewichte im Host-RAM.
    pub fn host_bytes(&self) -> usize { self.blob.size }
    /// Gerätespeicher für ein Bild mit so vielen Patches: Gewichte und Arbeitspuffer.
    pub fn bytes(&self, patches: usize) -> usize {
        let r = padded(patches);
        self.blob.size + r * (E * 4 + D * 4 + 3 * HEADS * D * 2 + E * 2) + r.min(CHUNK) * 3 * FF * 2
    }

    /// Drehwinkel (cos, sin) je Patch: erste Hälfte der Paare nach der Zeile, zweite nach der Spalte.
    fn rope(rows: usize, cols: usize, out: &mut [u8]) {
        let freq: [f32; 64] = std::array::from_fn(|k| 1.0 / 10000f32.powf(2.0 * k as f32 / D as f32));
        for (t, out) in out.chunks_exact_mut(D * 4).take(rows * cols).enumerate() {
            let (g, i) = (t / 4, t % 4);
            let (r, c) = (g / (cols / 2) * 2 + i / 2, g % (cols / 2) * 2 + i % 2);
            let angle = |k: usize| if k < 32 { r as f32 * freq[2 * k] } else { c as f32 * freq[2 * (k - 32) + 1] };
            put(out, (0..64).map(|k| angle(k).cos()).chain((0..64).map(|k| angle(k).sin())));
        }
    }

    /// Bildzeilen [tokens][dim] für das Sprachmodell. `arena`: `bytes(patches)` Bytes Gerätespeicher, auf 64 ausgerichtet.
    /// # Safety
    /// `arena` gehört bis zur Rückkehr diesem Aufruf, frühere Starts auf ihm sind fertig.
    /// `None`: Das Ergebnis enthält ungültige Werte. Karte und Speicher sind dann in Ordnung, nur dieses Bild geht nicht.
    pub unsafe fn encode(&self, l: &CmdList, arena: *mut c_void, img: &Patches) -> Result<Option<Vec<f32>>> {
        let t = img.rows * img.cols;
        if t == 0 || img.rows % 2 != 0 || img.cols % 2 != 0 || img.px.len() != t * PATCH_PAD * 2 { return Err("Bild: Maße".into()); }
        let r = padded(t);
        let mut at = self.blob.size;
        let mut take = |n: usize| { at += n; arena.wrapping_byte_add(at - n) as P };
        let (x, rope, q, k, v, a) = (take(r * E * 4), take(r * D * 4), take(r * HEADS * D * 2), take(r * HEADS * D * 2), take(r * HEADS * D * 2), take(r * E * 2));
        let (big, glu) = (take(r.min(CHUNK) * 2 * FF * 2), take(r.min(CHUNK) * FF * 2));
        let (nr, np, out) = (r * D * 4, r * PATCH_PAD * 2, t / 4 * self.dim * 4);
        let mut h = self.d.alloc_host((nr + np).max(out), 64)?;
        let run = (|| -> Result<Vec<f32>> {
            // Die Auffüllzeilen stehen auf null, damit nirgends NaN entsteht.
            let host = h.as_mut_slice();
            host.fill(0);
            Self::rope(img.rows, img.cols, &mut host[..nr]);
            host[nr..][..img.px.len()].copy_from_slice(&img.px);
            let p = h.ptr as P;
            unsafe {
                l.copy(arena, self.blob.ptr as P, self.blob.size, None)?;
                l.copy(rope as *mut c_void, p, nr, None)?;
                l.copy(a as *mut c_void, p.wrapping_byte_add(nr), np, None)?;
            }
            let w = |o: usize| arena.wrapping_byte_add(o) as P;
            let ln = |k: &Kernel, norm: usize, out: P| -> Result<()> { k.ptr(0, x)?; k.ptr(1, w(norm))?; k.ptr(2, out)?; Ok(l.launch(k, [r as u32, 1, 1])?) };
            let mm = |k: &Kernel, x: P, m: Linear, out: P, rows: usize| -> Result<()> {
                k.ptr(0, x)?; k.ptr(1, w(m.w))?; k.ptr(2, w(m.b))?; k.ptr(3, out)?; k.arg(4, m.n as u32)?; k.arg(5, m.k as u32)?;
                Ok(l.launch(k, [m.n.div_ceil(64) as u32, rows.div_ceil(16) as u32, 1])?)
            };
            let chunks = || (0..r).step_by(CHUNK).map(|c| (c, (r - c).min(CHUNK)));
            mm(&self.k_store, a, self.patch, x, r)?;
            ln(&self.k_pre, self.pre, x)?;
            for b in &self.blocks {
                ln(&self.k_ln, b.ln1, a)?;
                for (c, n) in chunks() {
                    mm(&self.k_half, a.wrapping_byte_add(c * E * 2), b.qkv, big, n)?;
                    let s = &self.k_split;
                    for (i, p) in [big, rope, q, k, v].into_iter().enumerate() { s.ptr(i as u32, p)?; }
                    s.arg(5, c as u32)?; s.arg(6, r as u32)?;
                    l.launch(s, [HEADS as u32, (n / 16) as u32, 1])?;
                }
                let heads = if r <= ATTN_JOINT { HEADS } else { 1 };
                for head in (0..HEADS).step_by(heads) {
                    let s = &self.k_attn;
                    for (i, p) in [q, k, v, a].into_iter().enumerate() { s.ptr(i as u32, p)?; }
                    s.arg(4, head as u32)?; s.arg(5, t as u32)?; s.arg(6, r as u32)?;
                    l.launch(s, [heads as u32, (r / 16) as u32, 1])?;
                }
                mm(&self.k_add, a, b.out, x, r)?;
                ln(&self.k_ln, b.ln2, a)?;
                for (c, n) in chunks() {
                    mm(&self.k_half, a.wrapping_byte_add(c * E * 2), b.up, big, n)?;
                    self.k_glu.ptr(0, big)?; self.k_glu.ptr(1, glu)?;
                    l.launch(&self.k_glu, [n as u32, 1, 1])?;
                    mm(&self.k_add, glu, b.down, x.wrapping_byte_add(c * E * 4), n)?;
                }
            }
            ln(&self.k_ln, self.ln, a)?;
            // Vier Patches je Token. Die Ausgabe ist kleiner als `x`, das nach der letzten Norm frei ist.
            mm(&self.k_half, a, self.merge, q, r / 4)?;
            mm(&self.k_tanh, q, self.fc1, k, r / 4)?;
            mm(&self.k_store, k, self.fc2, x, r / 4)?;
            unsafe { l.copy(h.ptr as *mut c_void, x, out, None)? };
            l.sync()?;
            Ok(h.as_slice()[..out].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
        })();
        // Nach einem Fehler können noch Kopien aus `h` laufen.
        let _ = l.sync();
        unsafe { self.d.free(h.ptr as *mut c_void)? };
        let e = run?;
        Ok(e.iter().all(|v| v.is_finite()).then_some(e))
    }
}
