//! Mistral 5 Nano auf der Karte: dichte Gewichte im VRAM, Experten im gepinnten RAM (`offload::Arena`).
//!
//! Alles liegt schon beim Laden so, wie die Kernel es lesen (`ikarus-decode/kernels/nano.cl`), verlustfrei umgeordnet:
//! - Q8_0: erst alle Werte int8 [N][K], dann alle Skalen FP16 [N][K/32].
//! - MXFP4: Halbbytes [N][K/2], gerades Element unten, dann Exponenten [N][K/32]. Je Experte `up`, dahinter `down`.
//!   Mit `IKARUS_NANO_SPALTEN=1` liegt `down` spaltenweise (`ikarus_cpu::nano::by_columns`), gleich groß.
//! - Projektionen mit gleichem Eingang bilden eine Matrix (`JOIN_*`) und kosten einen Start statt bis zu sechs.
//! - Mischmatrizen nur als Diagonale, `token_embd` bleibt im RAM.
use crate::gguf::{Error, Result};
use crate::nemochonk::{mix_diagonal, Catalog, FfnKind, Mixer};
use crate::catalog::Tensor;
use crate::offload::{f16_to_f32, mem_available, Arena, Shape, RAM_RESERVE};
use crate::{Dataset, GgmlType as Ty};
use ikarus_l0::{Device, DevicePtr};
use std::{collections::HashMap, ffi::c_void, fs::File, os::fd::AsRawFd, os::unix::fs::FileExt, sync::atomic::{AtomicUsize, Ordering::Relaxed}};

fn bad<T>(s: impl Into<String>) -> Result<T> { Err(Error::Format(format!("Nano: {}", s.into()))) }
fn ze(e: impl std::fmt::Display) -> Error { Error::Format(format!("Level Zero: {e}")) }

/// Q8_0 aus der Datei (Blöcke zu 34 Bytes) hinter die schon geschriebenen Zeilen von `out` [n][k] + Skalen.
fn split_q8(raw: &[u8], values: &mut [u8], scales: &mut [u8]) {
    for ((b, v), s) in raw.as_chunks::<34>().0.iter().zip(values.as_chunks_mut::<32>().0).zip(scales.as_chunks_mut::<2>().0) {
        s.copy_from_slice(&b[..2]);
        v.copy_from_slice(&b[2..]);
    }
}

/// MXFP4 (Exponent, dann 16 Bytes mit Wert i unten und i + 16 oben) in Halbbytes der Reihe nach und getrennte Exponenten.
fn split_mx(raw: &[u8], values: &mut [u8], exps: &mut [u8]) {
    for ((b, v), e) in raw.as_chunks::<17>().0.iter().zip(values.as_chunks_mut::<16>().0).zip(exps) {
        *e = b[0];
        for p in 0..8 {
            let w = u16::from_le_bytes([b[1 + 2 * p], b[2 + 2 * p]]);
            v[p] = (w & 15 | w >> 4 & 0xf0) as u8;
            v[p + 8] = (w >> 4 & 15 | w >> 8 & 0xf0) as u8;
        }
    }
}

/// `Short`: FP32 in der Datei, aber jeder Wert passt genau in BF16.
enum Source<'a> { Q8(Vec<&'a Tensor>), Raw(&'a Tensor), Short(&'a Tensor), Values(Vec<f32>) }

/// Eine dichte Matrix auf der Karte: `n` Zeilen zu `k` Werten. Bei `q8` stehen die Skalen dahinter, sonst FP32, beim Router BF16.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mat { pub ptr: *const c_void, pub n: u32, pub k: u32, pub q8: bool }

pub struct NanoModel {
    pub dataset: Dataset, pub catalog: Catalog,
    dense: DevicePtr,
    at: HashMap<String, (usize, u32, u32, bool)>,
    /// Je MoE-Schicht der Reihe nach, die MTP-Schicht zuletzt.
    pub arena: Arena,
    /// `down` der Experten liegt spaltenweise, die Kernel überspringen Nullen.
    pub columns: bool,
    embd: Vec<u8>,
    /// Zuletzt, damit Puffer vor dem Kontext freigegeben werden.
    pub device: Device,
}
// SAFETY: nach dem Laden nur noch gelesen.
unsafe impl Send for NanoModel {}
unsafe impl Sync for NanoModel {}

/// Name auf der Karte und Quelle aller dichten Gewichte.
fn plan<'a>(ds: &Dataset, c: &'a Catalog) -> Result<Vec<(String, Source<'a>)>> {
    use Source::*;
    let mut v = vec![("head".into(), Q8(vec![&c.output])), ("head_norm".into(), Raw(&c.output_norm)), ("head_read".into(), Raw(&c.head_read))];
    for l in &c.layers {
        let mut add = |n: &str, s| v.push((format!("{}.{n}", l.index), s));
        for (w, h) in [("mixer", l.hc.as_ref()), ("ffn", l.ffn.as_ref().and_then(|f| f.hc.as_ref()))] {
            if let Some(h) = h { add(&format!("{w}.read"), Raw(&h.read)); add(&format!("{w}.write"), Raw(&h.write)); add(&format!("{w}.mix"), Values(mix_diagonal(ds, h)?)); }
        }
        add("mixer.norm", Raw(&l.norm));
        match &l.mixer {
            Mixer::DeltaProduct(d) => {
                add("dp", Q8(vec![&d.q, &d.k, &d.v, &d.gate, &d.alpha, &d.beta]));
                add("out", Q8(vec![&d.out]));
                for (n, t) in [("conv", &d.conv1d), ("a", &d.a), ("dt", &d.dt_bias), ("dp_norm", &d.norm)] { add(n, Raw(t)); }
            }
            Mixer::Attention(a) => {
                let x = &a.indexer;
                // Die MTP-Schicht braucht für bestätigte Token nur K, V und Indexschlüssel.
                if l.nextn.is_none() { add("at", Q8(vec![&a.q, &a.k, &a.v, &x.k, &x.head_weight])); }
                else { add("kvi", Q8(vec![&a.k, &a.v, &x.k])); add("q", Q8(vec![&a.q, &x.head_weight])); }
                add("out", Q8(vec![&a.out]));
                add("iq", Q8(vec![&x.q]));
                for (n, t) in [("qn", &x.q_norm), ("qb", &x.q_norm_bias), ("kn", &x.k_norm), ("kb", &x.k_norm_bias)] { add(n, Raw(t)); }
            }
        }
        if let Some(f) = &l.ffn {
            add("ffn.norm", Raw(&f.norm));
            match &f.kind {
                FfnKind::Dense { up, down } => { add("up", Q8(vec![up])); add("down", Q8(vec![down])); }
                FfnKind::Moe(m) => {
                    for (n, t) in [("ld", &m.latent_down), ("lu", &m.latent_up), ("us", &m.up_sh), ("ds", &m.down_sh)] { add(n, Q8(vec![t])); }
                    for (n, t) in [("bias", &m.router_bias), ("moe.norm", &m.pre_norm), ("lnorm", &m.routed_norm)] { add(n, Raw(t)); }
                    add("router", Short(&m.router));
                    if let Some(r) = &m.read { add("moe.read", Raw(r)); }
                }
            }
        }
        if let Some(n) = &l.nextn {
            add("eh", Q8(vec![&n.eh_proj]));
            for (k, t) in [("enorm", &n.enorm), ("hnorm", &n.hnorm), ("mtp_norm", &n.head_norm)] { add(k, Raw(t)); }
        }
    }
    Ok(v)
}

fn shape(s: &Source) -> Result<(u32, u32, bool, usize)> {
    Ok(match s {
        Source::Values(v) => (1, v.len() as u32, false, v.len() * 4),
        Source::Raw(t) | Source::Short(t) => {
            if t.ty != Ty::F32 { return bad(format!("{}: {:?}, erwartet F32", t.name, t.ty)); }
            (t.dims.get(1).copied().unwrap_or(1) as u32, t.dims[0] as u32, false, if matches!(s, Source::Short(_)) { t.bytes / 2 } else { t.bytes } as usize)
        }
        Source::Q8(ts) => {
            let k = ts[0].dims[0];
            if let Some(t) = ts.iter().find(|t| t.ty != Ty::Q8_0 || t.dims[0] != k || !k.is_multiple_of(256)) { return bad(format!("{}: {:?} {:?}, erwartet Q8_0 mit durch 256 teilbarer Breite", t.name, t.ty, t.dims)); }
            let n: u64 = ts.iter().map(|t| t.dims[1]).sum();
            if !n.is_multiple_of(4) { return bad(format!("{}: {n} Zeilen", ts[0].name)); }
            (n as u32, k as u32, true, (n * k / 32 * 34) as usize)
        }
    })
}

impl NanoModel {
    pub fn load(path: &std::path::Path, pci_device_id: u32, threads: usize) -> Result<Self> {
        let dataset = Dataset::open(path)?;
        let catalog = Catalog::build(&dataset)?;
        let files = dataset.shards.iter().map(|s| File::open(&s.path)).collect::<std::io::Result<Vec<_>>>()?;
        let device = Device::open(pci_device_id).map_err(ze)?;
        let mut m = NanoModel { dataset, catalog, dense: DevicePtr { ptr: std::ptr::null_mut(), size: 0 }, at: HashMap::new(), arena: Arena { layers: Vec::new() }, columns: std::env::var("IKARUS_NANO_SPALTEN").is_ok_and(|v| v == "1"), embd: Vec::new(), device };
        m.fill(&files, threads)?;
        Ok(m)
    }

    fn fill(&mut self, files: &[File], threads: usize) -> Result<()> {
        let (d, c, experts) = (&self.device, &self.catalog, self.catalog.config.n_expert);
        let ex = c.expert_tensors();
        for (i, up, down) in &ex {
            for t in [up, down] { if t.ty != Ty::MXFP4 || !t.dims[0].is_multiple_of(256) || !t.dims[1].is_multiple_of(4) { return bad(format!("Schicht {i}: Experten {:?} {:?}, erwartet MXFP4", t.ty, t.dims)); } }
        }
        if self.columns && ex.iter().any(|(_, up, down)| up.dims[..2] != [768, 4096] || down.dims[..2] != [4096, 768]) { return bad("IKARUS_NANO_SPALTEN: Form der Experten"); }
        let shapes: Vec<Shape> = ex.iter().map(|(_, up, down)| Shape::two(experts, up, down)).collect();
        let (need, free) = (shapes.iter().map(|s| (s.bytes * experts) as u64).sum::<u64>() + c.token_embd.bytes, mem_available());
        if need + RAM_RESERVE > free { return bad(format!("Experten brauchen {:.1} GiB RAM und {} GiB Reserve, verfügbar {:.1} GiB (nichts geladen)", need as f64 / 2f64.powi(30), RAM_RESERVE >> 30, free as f64 / 2f64.powi(30))); }
        let src = plan(&self.dataset, c)?;
        let mut total = 0;
        for (name, s) in &src {
            let (n, k, q8, bytes) = shape(s)?;
            self.at.insert(name.clone(), (total, n, k, q8));
            total += bytes.next_multiple_of(4096);
        }
        self.dense = d.alloc_device(total + 4096, 1 << 21).map_err(ze)?;
        let list = d.immediate_list(d.copy_group().ok_or_else(|| Error::Format("keine Copy-Engine".into()))?, 0).map_err(ze)?;
        let read = |t: &Tensor| -> Result<Vec<u8>> { let mut b = vec![0; t.bytes as usize]; files[t.shard].read_exact_at(&mut b, t.file_offset)?; Ok(b) };
        let mut stage = d.alloc_host(64 << 20, 4096).map_err(ze)?;
        for (name, s) in &src {
            let data = match s {
                Source::Values(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
                Source::Raw(t) => read(t)?,
                Source::Short(t) => {
                    let raw = read(t)?;
                    let v = raw.as_chunks::<4>().0;
                    if v.iter().any(|b| b[0] | b[1] != 0) { return bad(format!("{}: Werte passen nicht genau in BF16", t.name)); }
                    v.iter().flat_map(|b| [b[2], b[3]]).collect()
                }
                Source::Q8(ts) => {
                    let (n, k, _, bytes) = shape(s)?;
                    let mut out = vec![0; bytes];
                    let (mut v, mut e) = out.split_at_mut(n as usize * k as usize);
                    for t in ts {
                        let (rows, k) = (t.dims[1] as usize, k as usize);
                        let ((v0, v1), (e0, e1)) = (v.split_at_mut(rows * k), e.split_at_mut(rows * k / 16));
                        split_q8(&read(t)?, v0, e0);
                        (v, e) = (v1, e1);
                    }
                    out
                }
            };
            let mut at = self.at[name].0;
            for p in data.chunks(stage.size) {
                stage.as_mut_slice()[..p.len()].copy_from_slice(p);
                // SAFETY: Ziel liegt in `dense`, der Zwischenspeicher bleibt bis zum `sync` unverändert.
                unsafe { list.copy(self.dense.ptr.wrapping_byte_add(at), stage.ptr as _, p.len(), None) }.map_err(ze)?;
                list.sync().map_err(ze)?;
                at += p.len();
            }
        }
        unsafe { d.free(stage.ptr as _) }.map_err(ze)?;
        self.embd = read(&c.token_embd)?;
        for s in shapes { self.arena.layers.push((d.alloc_host(s.bytes * experts, 4096).map_err(ze)?, s)); }
        let (arena, next, columns) = (&self.arena, AtomicUsize::new(0), self.columns);
        const STEP: usize = 16;
        std::thread::scope(|sc| {
            let hs: Vec<_> = (0..threads.max(1)).map(|_| sc.spawn(|| -> Result<()> {
                let (mut raw, mut rows) = (Vec::new(), vec![0u8; if columns { ikarus_cpu::nano::BYTES } else { 0 }]);
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    let (layer, first) = (i / (experts.div_ceil(STEP)), i % experts.div_ceil(STEP) * STEP);
                    let Some((_, up, down)) = ex.get(layer) else { return Ok(()) };
                    let (sh, count) = (arena.shape(layer), STEP.min(experts - first));
                    for (p, t, turn) in [(sh.part[1], up, false), (sh.part[2], down, columns)] {
                        let one = t.bytes as usize / experts;
                        raw.resize(one * count, 0);
                        let from = t.file_offset + (first * one) as u64;
                        files[t.shard].read_exact_at(&mut raw, from)?;
                        unsafe { libc::posix_fadvise(files[t.shard].as_raw_fd(), from as _, raw.len() as _, libc::POSIX_FADV_DONTNEED); }
                        for (j, r) in raw.chunks_exact(one).enumerate() {
                            // SAFETY: Jeder Experte gehört genau einem Faden, die Teile überlappen nicht.
                            let dst = unsafe { std::slice::from_raw_parts_mut((arena.expert(layer, first + j) as *mut u8).add(p), one) };
                            let (v, e) = if turn { &mut rows[..] } else { &mut *dst }.split_at_mut(one / 17 * 16);
                            split_mx(r, v, e);
                            if turn { ikarus_cpu::nano::by_columns(&rows, dst); }
                        }
                    }
                }
            })).collect();
            hs.into_iter().try_for_each(|h| h.join().unwrap_or_else(|_| bad("Ladefaden abgebrochen")))
        })
    }

    pub fn mat(&self, name: &str) -> Mat {
        let &(at, n, k, q8) = self.at.get(name).unwrap_or_else(|| panic!("Nano: Gewicht {name} fehlt"));
        Mat { ptr: self.dense.ptr.wrapping_byte_add(at), n, k, q8 }
    }
    pub fn layer(&self, i: usize, name: &str) -> Mat { self.mat(&format!("{i}.{name}")) }
    pub fn dense_bytes(&self) -> usize { self.dense.size }

    /// Entpackt die Embedding-Zeilen `ids` nach `out` [ids][Breite].
    pub fn embed(&self, ids: &[u32], out: &mut [f32]) -> Result<()> {
        let w = self.catalog.config.n_embd;
        if let Some(id) = ids.iter().find(|&&i| i as usize >= self.catalog.config.n_vocab) { return bad(format!("Token {id}")); }
        assert_eq!(out.len(), ids.len() * w);
        let one = |(id, o): (&u32, &mut [f32])| {
            let bytes = w / 32 * 34;
            for (b, o) in self.embd[*id as usize * bytes..][..bytes].as_chunks::<34>().0.iter().zip(o.as_chunks_mut::<32>().0) {
                let s = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                for i in 0..32 { o[i] = b[2 + i] as i8 as f32 * s; }
            }
        };
        if ids.len() < 256 { ids.iter().zip(out.chunks_mut(w)).for_each(one); return Ok(()); }
        std::thread::scope(|s| for (i, o) in ids.chunks(ids.len().div_ceil(8)).zip(out.chunks_mut(ids.len().div_ceil(8) * w)) { s.spawn(move || i.iter().zip(o.chunks_mut(w)).for_each(one)); });
        Ok(())
    }
}

impl Drop for NanoModel {
    fn drop(&mut self) {
        // SAFETY: Die Engine leiht das Modell, danach nutzt niemand die Puffer.
        unsafe {
            if !self.dense.ptr.is_null() { let _ = self.device.free(self.dense.ptr); }
            for (b, _) in self.arena.layers.drain(..) { let _ = self.device.free(b.ptr as _); }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mxfp4_keeps_order_and_exponent() {
        let mut raw = [0u8; 17];
        raw[0] = 77;
        for i in 0..16 { raw[1 + i] = i as u8 | (15 - i as u8) << 4; }
        let (mut v, mut e) = ([0u8; 16], [0u8; 1]);
        split_mx(&raw, &mut v, &mut e);
        let codes: Vec<u8> = v.iter().flat_map(|b| [b & 15, b >> 4]).collect();
        assert_eq!(codes, (0..16).chain((0..16).rev()).collect::<Vec<u8>>());
        assert_eq!(e[0], 77);
    }
    /// Kopf der echten Datei: Jedes dichte Gewicht kommt genau einmal vor. Keine Karte.
    #[test]
    fn plan_covers_the_real_file() {
        let p = std::path::Path::new("/path/to/model");
        if !p.exists() { eprintln!("übersprungen: Modelldatei fehlt"); return; }
        let ds = Dataset::open(p).unwrap();
        let c = Catalog::build(&ds).unwrap();
        let src = plan(&ds, &c).unwrap();
        let mut seen = std::collections::HashSet::new();
        let mut mixes = 0;
        for (name, s) in &src {
            shape(s).unwrap();
            match s { Source::Q8(v) => for t in v { assert!(seen.insert(&t.name), "{name}"); }, Source::Raw(t) | Source::Short(t) => assert!(seen.insert(&t.name), "{name}"), Source::Values(v) => { assert_eq!(v.len(), 3); mixes += 1; } }
        }
        assert_eq!(seen.len() + mixes + 1, c.dense_tensors(true).len(), "dazu token_embd");
        assert_eq!(src.iter().map(|s| &s.0).collect::<std::collections::HashSet<_>>().len(), src.len());
    }
}
