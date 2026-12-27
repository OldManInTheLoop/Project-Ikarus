//! Bildkodierer von Qwen4 und Qwen3.8 Flash Next (mmproj `qwen3vl_merger`) auf der B70: `kernels/esimd_vit.cpp`.
//! Die Gewichte liegen fertig gepackt im Host-RAM. Auf der Karte braucht der Kodierer nur während eines Bildes Platz
//! (`bytes`), den der Aufrufer stellt, so wie Basalt ihn sich beim Expertencache leiht.
use ikarus_l0::{CmdList, Device, HostBuf, Kernel, Module};
use ikarus_loader::{GgmlType as Ty, GgufFile, Value};
use std::{ffi::c_void, fs::File, os::unix::fs::FileExt, path::Path};

type P = *const c_void;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const E: usize = 1152;
const HEADS: usize = 16;
const D: usize = 72;
/// Kopfbreite im Speicher.
const DP: usize = 80;
const FF: usize = 4304;
const PATCH: usize = 768;
/// Patches je Abschnitt der zeilenweisen Produkte.
const CHUNK: usize = 8192;
/// So viele Patches rechnet ein Start der Attention mit allen Köpfen; darüber laufen die Köpfe einzeln.
const ATTN_JOINT: usize = 16384;

/// Ein aufbereitetes Bild, `rows` und `cols` in Patches, Patches in Vierergruppen (2x2).
/// `px`: für `Vit` [rows*cols][3][16][16] als Bytes, für `Pixtral` das Ergebnis von `pixtral::patches`.
pub struct Patches { pub rows: usize, pub cols: usize, pub px: Vec<u8> }
impl Patches { pub fn tokens(&self) -> usize { self.rows * self.cols / 4 } }

#[derive(Clone, Copy)]
pub(crate) struct Linear { pub(crate) w: usize, pub(crate) b: usize, pub(crate) n: usize, pub(crate) k: usize }
struct Block { ln1: usize, qkv: Linear, out: Linear, ln2: usize, up: Linear, down: Linear }

pub struct Vit<'d> {
    d: &'d Device,
    blob: HostBuf,
    blocks: Vec<Block>,
    patch: Linear, ln: usize, fc1: Linear, fc2: Linear,
    pos: Vec<f32>, side: usize,
    /// Breite der Ausgabe, muss zum Sprachmodell passen.
    pub dim: usize,
    k_ln: Kernel, k_add: Kernel, k_half: Kernel, k_tanh: Kernel, k_erf: Kernel, k_store: Kernel, k_split: Kernel, k_attn: Kernel,
    _m: Module,
}
impl Drop for Vit<'_> { fn drop(&mut self) { let _ = unsafe { self.d.free(self.blob.ptr as *mut c_void) }; } }

/// FP32 nach FP16, zur nächsten geraden Zahl gerundet.
pub(crate) fn f16(x: f32) -> u16 {
    let (s, a) = (((x.to_bits() >> 16) & 0x8000) as u16, x.abs());
    s | if a >= 65520.0 { 0x7c00 }
        else if a < 6.103_515_6e-5 { (a * 16_777_216.0).round_ties_even() as u16 }
        else { let b = a.to_bits(); ((b + 0xfff + ((b >> 13) & 1) - (112 << 23)) >> 13) as u16 }
}

/// FP16 nach FP32, nur endliche Werte.
fn f32_of(h: u16) -> f32 {
    let (s, e, m) = ((h as u32 & 0x8000) << 16, h as u32 >> 10 & 31, h as u32 & 1023);
    if e == 0 { return f32::from_bits(s | (m as f32 / 16_777_216.0).to_bits()); }
    f32::from_bits(s | (e + 112) << 23 | m << 13)
}

pub(crate) struct Weights { pub(crate) g: GgufFile, pub(crate) f: File }
impl Weights {
    pub(crate) fn floats(&self, name: &str, len: usize) -> std::result::Result<Vec<f32>, String> {
        let t = self.g.tensor(name).ok_or_else(|| format!("mmproj: {name} fehlt"))?;
        if t.elements() as usize != len { return Err(format!("mmproj: {name} hat {:?}, erwartet {len} Werte", t.dims)); }
        let mut b = vec![0u8; t.bytes as usize];
        self.f.read_exact_at(&mut b, self.g.abs_offset(t)).map_err(|e| format!("mmproj: {name}: {e}"))?;
        Ok(match t.ty {
            Ty::F32 => b.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
            Ty::BF16 => b.as_chunks::<2>().0.iter().map(|b| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16)).collect(),
            // Blöcke zu 32: Faktor in FP16, dann die Bytes.
            Ty::Q8_0 => b.as_chunks::<34>().0.iter().flat_map(|b| { let s = f32_of(u16::from_le_bytes([b[0], b[1]])); b[2..].iter().map(move |&v| s * v as i8 as f32) }).collect(),
            ty => return Err(format!("mmproj: {name} liegt in {ty} vor, unterstützt sind F32, BF16 und Q8_0")),
        })
    }
}

enum Part { Linear(String, Linear), Norm(String, usize), Patch(Linear) }

/// `w` [n][k] nach [n/16][k/16][8][16][2] in FP16.
pub(crate) fn pack(w: &[f32], l: Linear, out: &mut [u8]) {
    for (g, out) in out.chunks_exact_mut(l.k * 32).enumerate() {
        for c in 0..16 {
            let row = &w[(g * 16 + c) * l.k..][..l.k];
            for (k, &v) in row.iter().enumerate() {
                let at = (k / 16 * 256 + k % 16 / 2 * 32 + c * 2 + k % 2) * 2;
                out[at..at + 2].copy_from_slice(&f16(v).to_le_bytes());
            }
        }
    }
}
pub(crate) fn put(out: &mut [u8], v: impl IntoIterator<Item = f32>) { for (o, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(v) { *o = v.to_le_bytes(); } }

impl Part {
    fn span(&self) -> (usize, usize) {
        match self {
            Part::Linear(_, l) | Part::Patch(l) => (l.w, (l.n * l.k * 2).next_multiple_of(64) + (l.n * 4).next_multiple_of(64)),
            Part::Norm(_, at) => (*at, E * 8),
        }
    }
    fn fill(&self, m: &Weights, out: &mut [u8]) -> std::result::Result<(), String> {
        match self {
            Part::Norm(name, _) => {
                put(&mut out[..E * 4], m.floats(&format!("{name}.weight"), E)?);
                put(&mut out[E * 4..], m.floats(&format!("{name}.bias"), E)?);
            }
            Part::Linear(name, l) => {
                pack(&m.floats(&format!("{name}.weight"), l.n * l.k)?, *l, &mut out[..l.n * l.k * 2]);
                put(&mut out[l.b - l.w..], m.floats(&format!("{name}.bias"), l.n)?);
            }
            // Standbild: Beide Zeitkerne sehen dasselbe Bild. Eingabe ist (2u - 255) / 256, exakt in FP16; `scale` und `shift` je
            // Farbe holen Mittelwert und Streuung nach.
            Part::Patch(l) => {
                let (a, b) = (m.floats("v.patch_embd.weight", E * PATCH)?, m.floats("v.patch_embd.weight.1", E * PATCH)?);
                let three = |k: &str| -> std::result::Result<Vec<f32>, String> {
                    let v: Vec<f32> = m.g.get(k).and_then(|v| v.as_array()).unwrap_or(&[]).iter().filter_map(|v| v.as_f64()).map(|v| v as f32).collect();
                    if v.len() == 3 { Ok(v) } else { Err(format!("mmproj: {k}")) }
                };
                let (mean, std) = (three("clip.vision.image_mean")?, three("clip.vision.image_std")?);
                let mut bias = m.floats("v.patch_embd.bias", E)?;
                let mut w: Vec<f32> = a.iter().zip(&b).map(|(a, b)| a + b).collect();
                for (w, bias) in w.chunks_exact_mut(PATCH).zip(&mut bias) {
                    for c in 0..3 {
                        let w = &mut w[c * 256..][..256];
                        *bias += w.iter().sum::<f32>() * (0.5 - mean[c]) / std[c];
                        for w in w { *w *= 256.0 / 255.0 * 0.5 / std[c]; }
                    }
                }
                pack(&w, *l, &mut out[..l.n * l.k * 2]);
                put(&mut out[l.b - l.w..], bias);
            }
        }
        Ok(())
    }
}

/// Größe eines Bildes in Patches, aufgerundet: 16 Zeilen je Kachel, auch noch nach dem Zusammenfassen von vier Patches.
pub(crate) fn padded(patches: usize) -> usize { patches.next_multiple_of(64) }

impl<'d> Vit<'d> {
    pub fn load(d: &'d Device, path: &Path) -> Result<Self> {
        let g = GgufFile::open(path)?;
        let want = |k: &str, v: u64| match g.get(k).and_then(|v| v.as_u64()) { Some(h) if h == v => Ok(()), h => Err(format!("mmproj: {k} ist {h:?}, erwartet {v}")) };
        if g.get("clip.projector_type").and_then(|v| v.as_str()) != Some("qwen3vl_merger") { return Err("mmproj: nur clip.projector_type = qwen3vl_merger wird unterstützt".into()); }
        for (k, v) in [("embedding_length", E), ("feed_forward_length", FF), ("attention.head_count", HEADS), ("patch_size", 16), ("spatial_merge_size", 2)] { want(&format!("clip.vision.{k}"), v as u64)?; }
        if g.get("clip.vision.is_deepstack_layers").and_then(|v| v.as_array()).is_some_and(|a| a.iter().any(|v| matches!(v, Value::Bool(true)))) { return Err("mmproj: DeepStack wird nicht unterstützt".into()); }
        let num = |k: &str| g.get(k).and_then(|v| v.as_u64()).map(|v| v as usize).ok_or(format!("mmproj: {k} fehlt"));
        let (layers, dim, side) = (num("clip.vision.block_count")?, num("clip.vision.projection_dim")?, num("clip.vision.image_size")? / 16);
        if !dim.is_multiple_of(16) || side < 2 { return Err("mmproj: Form".into()); }
        let m = Weights { f: File::open(path)?, g };
        let (mut at, mut parts) = (0, Vec::new());
        let mut linear = |name: Option<String>, k: usize, n: usize| {
            let l = Linear { w: at, b: at + (n * k * 2).next_multiple_of(64), n, k };
            at = l.b + (n * 4).next_multiple_of(64);
            parts.push(match name { Some(s) => Part::Linear(s, l), None => Part::Patch(l) });
            l
        };
        let patch = linear(None, PATCH, E);
        let (fc1, fc2) = (linear(Some("mm.0".into()), 4 * E, 4 * E), linear(Some("mm.2".into()), 4 * E, dim));
        let mut blocks: Vec<Block> = (0..layers).map(|i| {
            let mut l = |s: &str, k, n| linear(Some(format!("v.blk.{i}.{s}")), k, n);
            Block { ln1: 0, qkv: l("attn_qkv", E, 3 * E), out: l("attn_out", E, E), ln2: 0, up: l("ffn_up", E, FF), down: l("ffn_down", FF, E) }
        }).collect();
        let mut norm = |name: String| { parts.push(Part::Norm(name, at)); at += E * 8; at - E * 8 };
        for (i, b) in blocks.iter_mut().enumerate() { (b.ln1, b.ln2) = (norm(format!("v.blk.{i}.ln1")), norm(format!("v.blk.{i}.ln2"))); }
        let ln = norm("v.post_ln".into());
        let pos = m.floats("v.position_embd.weight", side * side * E)?;
        let md = d.module_native(include_bytes!(concat!(env!("OUT_DIR"), "/esimd_vit.bin")))?;
        let kernel = |n: &str| -> Result<Kernel> { let n = format!("ik_vit_{n}"); let k = md.kernel(&format!("_ZTS{}{n}", n.len()))?; k.group_size(1, 1, 1)?; Ok(k) };
        let mut v = Vit { d, blob: d.alloc_host(at, 64)?, blocks, patch, ln, fc1, fc2, pos, side, dim,
            k_ln: kernel("ln")?, k_add: kernel("mm_add")?, k_half: kernel("mm_half")?, k_tanh: kernel("mm_tanh")?, k_erf: kernel("mm_erf")?, k_store: kernel("mm_store")?,
            k_split: kernel("split")?, k_attn: kernel("attn")?, _m: md };
        // Die Teile liegen lückenlos hintereinander.
        let mut rest = v.blob.as_mut_slice();
        let mut jobs = Vec::new();
        for p in &parts { let (a, b) = rest.split_at_mut(p.span().1); jobs.push((p, a)); rest = b; }
        let jobs = std::sync::Mutex::new(jobs);
        let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
        std::thread::scope(|s| (0..workers).map(|_| s.spawn(|| loop {
            let Some((p, out)) = jobs.lock().unwrap().pop() else { return Ok::<(), String>(()) };
            p.fill(&m, out)?;
        })).collect::<Vec<_>>().into_iter().try_for_each(|h| h.join().map_err(|_| "mmproj: Ladefehler".to_owned())?))?;
        Ok(v)
    }

    /// Gewichte im Host-RAM.
    pub fn host_bytes(&self) -> usize { self.blob.size }

    /// Gerätespeicher für ein Bild mit so vielen Patches.
    pub fn bytes(&self, patches: usize) -> usize { self.blob.size + Self::scratch(patches) }
    /// Davon Arbeitspuffer. Die Gewichte belegen etwa so viel wie ihre Datei.
    pub fn scratch(patches: usize) -> usize {
        let r = padded(patches);
        r * (E * 4 + D * 4 + 3 * HEADS * DP * 2 + E * 2) + r.min(CHUNK) * FF * 2
    }

    /// Lernbare Positionen, bilinear auf das Raster des Bildes gezogen (Ecken auf Ecken), und die Drehwinkel (cos, sin) je Patch.
    fn positions(&self, rows: usize, cols: usize, x: &mut [u8], rope: &mut [u8]) {
        let axis = |i: usize, n: usize| {
            let p = if n > 1 { i as f32 * (self.side - 1) as f32 / (n - 1) as f32 } else { 0.0 };
            let a = p.floor() as usize;
            (a, (a + 1).min(self.side - 1), p - a as f32)
        };
        let freq: [f32; 18] = std::array::from_fn(|k| 10000f32.powf(-(k as f32) / 18.0));
        for t in 0..rows * cols {
            let (g, i) = (t / 4, t % 4);
            let (r, c) = (g / (cols / 2) * 2 + i / 2, g % (cols / 2) * 2 + i % 2);
            let ((r0, r1, fr), (c0, c1, fc)) = (axis(r, rows), axis(c, cols));
            let p = |r: usize, c: usize| &self.pos[(r * self.side + c) * E..][..E];
            let (a, b, u, v) = (p(r0, c0), p(r0, c1), p(r1, c0), p(r1, c1));
            let (wa, wb, wu, wv) = ((1.0 - fr) * (1.0 - fc), (1.0 - fr) * fc, fr * (1.0 - fc), fr * fc);
            put(&mut x[t * E * 4..][..E * 4], (0..E).map(|e| a[e] * wa + b[e] * wb + u[e] * wu + v[e] * wv));
            let angle = |k: usize| if k < 18 { r as f32 * freq[k] } else { c as f32 * freq[k - 18] };
            put(&mut rope[t * D * 4..][..D * 4], (0..36).map(|k| angle(k).cos()).chain((0..36).map(|k| angle(k).sin())));
        }
    }

    /// Bildzeilen [tokens][dim] für das Sprachmodell. `arena`: `bytes(patches)` Bytes Gerätespeicher, auf 64 ausgerichtet.
    /// # Safety
    /// `arena` gehört bis zur Rückkehr diesem Aufruf, frühere Starts auf ihm sind fertig.
    /// `None`: Das Ergebnis enthält ungültige Werte. Karte und Speicher sind dann in Ordnung, nur dieses Bild geht nicht.
    pub unsafe fn encode(&self, l: &CmdList, arena: *mut c_void, img: &Patches) -> Result<Option<Vec<f32>>> {
        let t = img.rows * img.cols;
        if t == 0 || img.rows % 2 != 0 || img.cols % 2 != 0 || img.px.len() != t * PATCH { return Err("Bild: Maße".into()); }
        let r = padded(t);
        let mut at = self.blob.size;
        let mut take = |n: usize| { at += n; arena.wrapping_byte_add(at - n) as P };
        let (x, rope, q, k, v, a, big) = (take(r * E * 4), take(r * D * 4), take(r * HEADS * DP * 2), take(r * HEADS * DP * 2), take(r * HEADS * DP * 2), take(r * E * 2), take(r.min(CHUNK) * FF * 2));
        // Eingaben; die Auffüllzeilen stehen auf null, damit nirgends NaN entsteht.
        let (nx, nr) = (r * E * 4, r * D * 4);
        let mut h = self.d.alloc_host(nx + nr + r * PATCH * 2, 64)?;
        let run = (|| -> Result<Vec<f32>> {
            let host = h.as_mut_slice();
            host.fill(0);
            let (hx, rest) = host.split_at_mut(nx);
            let (hr, hp) = rest.split_at_mut(nr);
            self.positions(img.rows, img.cols, hx, hr);
            let table: [[u8; 2]; 256] = std::array::from_fn(|u| f16((2.0 * u as f32 - 255.0) / 256.0).to_le_bytes());
            for (o, &u) in hp.as_chunks_mut::<2>().0.iter_mut().zip(&img.px) { *o = table[u as usize]; }
            let p = h.ptr as P;
            unsafe {
                l.copy(arena, self.blob.ptr as P, self.blob.size, None)?;
                l.copy(x as *mut c_void, p, nx, None)?;
                l.copy(rope as *mut c_void, p.wrapping_byte_add(nx), nr, None)?;
                l.copy(a as *mut c_void, p.wrapping_byte_add(nx + nr), r * PATCH * 2, None)?;
            }
            let w = |o: usize| arena.wrapping_byte_add(o) as P;
            let ln = |norm: usize| -> Result<()> { let k = &self.k_ln; k.ptr(0, x)?; k.ptr(1, w(norm))?; k.ptr(2, a)?; Ok(l.launch(k, [r as u32, 1, 1])?) };
            let mm = |k: &Kernel, x: P, m: Linear, out: P, rows: usize| -> Result<()> {
                k.ptr(0, x)?; k.ptr(1, w(m.w))?; k.ptr(2, w(m.b))?; k.ptr(3, out)?; k.arg(4, m.n as u32)?; k.arg(5, m.k as u32)?;
                Ok(l.launch(k, [m.n.div_ceil(64) as u32, rows.div_ceil(16) as u32, 1])?)
            };
            let chunks = || (0..r).step_by(CHUNK).map(|c| (c, (r - c).min(CHUNK)));
            mm(&self.k_add, a, self.patch, x, r)?;
            for b in &self.blocks {
                ln(b.ln1)?;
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
                ln(b.ln2)?;
                for (c, n) in chunks() {
                    mm(&self.k_tanh, a.wrapping_byte_add(c * E * 2), b.up, big, n)?;
                    mm(&self.k_add, big, b.down, x.wrapping_byte_add(c * E * 4), n)?;
                }
            }
            ln(self.ln)?;
            // Vier Patches je Token. Die Ausgabe ist kleiner als `x`, das nach der letzten Norm frei ist.
            for (c, n) in chunks() {
                mm(&self.k_erf, a.wrapping_byte_add(c * E * 2), self.fc1, big, n / 4)?;
                mm(&self.k_store, big, self.fc2, x.wrapping_byte_add(c / 4 * self.dim * 4), n / 4)?;
            }
            let out = t / 4 * self.dim * 4;
            if out > h.size { return Err("Bild: Ausgabe".into()); }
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn half_round_trip() { for h in (0..=u16::MAX).filter(|h| h >> 10 & 31 != 31) { assert_eq!(f16(f32_of(h)), h); } }
    #[test]
    fn half_rounds_to_even() {
        for (x, h) in [(0.0, 0), (1.0, 0x3c00), (-2.0, 0xc000), (65504.0, 0x7bff), (65520.0, 0x7c00), (1.0 + 1.0 / 2048.0, 0x3c00), (1.0 + 3.0 / 2048.0, 0x3c02), (6.103_515_6e-5, 0x0400), (5.960_464_5e-8, 1), (2.980_232_2e-8, 0), (2047.0 / 2048.0 + 0.0004, 0x3bff + 1)] {
            assert_eq!(f16(x), h, "{x}");
        }
    }
}
