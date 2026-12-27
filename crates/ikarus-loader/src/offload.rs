//! Modelle, deren Experten nicht auf die Karte passen (Qwen3.8-Flash-Next).
//!
//! - Dichte Gewichte liegen einzeln im VRAM. Beim Laden werden zeilenweise getrennte BF16-Teile verbunden
//!   (`down`+`inject`, `beta`+`alpha`) und Faltungen und Shared-Router (F16, BF16) nach F32 gewandelt, die Engine sieht dann dieselbe Form wie bei Qwen4.
//! - Alle Experten liegen im GGUF-Format in einer gepinnten Arena im RAM, je Experte gate|up|down hintereinander.
//! - `token_embd` bleibt verpackt im RAM, die Engine entpackt nur die gebrauchten Zeilen.
//! - Die PLE-Tabelle bleibt auf der SSD (`ple.rs`).

use crate::catalog::{Catalog, Mixer, Tensor};
use crate::ggml::GgmlType as Ty;
use crate::gguf::{Error, Result};
use ikarus_l0::{CmdList, Device, DevicePtr, HostBuf};
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;

/// Raster der Teile in Arena und VRAM-Pool. Kernel adressieren Pool-Plätze als u32 in dieser Einheit.
pub const UNIT: usize = 64;
/// RAM, der nach dem Anlegen der Arena frei bleiben muss.
pub(crate) const RAM_RESERVE: u64 = 12 << 30;

fn bad<T>(s: impl Into<String>) -> Result<T> { Err(Error::Format(format!("Auslagerung: {}", s.into()))) }
fn ze(e: impl std::fmt::Display) -> Error { Error::Format(format!("Level Zero: {e}")) }

/// Experten einer Schicht: `bytes` je Experte (auf `UNIT` gerundet), Teile bei `part` (gate, up, down).
#[derive(Clone, Copy, Debug)]
pub struct Shape { pub bytes: usize, pub part: [usize; 3], len: [usize; 3] }

impl Shape {
    fn new(experts: usize, ts: [&Tensor; 3]) -> Self {
        let len = ts.map(|t| t.bytes as usize / experts);
        let up = len[0].next_multiple_of(UNIT);
        let down = up + len[1].next_multiple_of(UNIT);
        Shape { bytes: down + len[2].next_multiple_of(UNIT), part: [0, up, down], len }
    }
    /// Experten ohne Gate (Nano): `up` am Anfang, dahinter `down`.
    pub(crate) fn two(experts: usize, up: &Tensor, down: &Tensor) -> Self {
        let len = [0, up.bytes as usize / experts, down.bytes as usize / experts];
        let at = len[1].next_multiple_of(UNIT);
        Shape { bytes: at + len[2].next_multiple_of(UNIT), part: [0, 0, at], len }
    }
}

pub struct Arena { pub(crate) layers: Vec<(HostBuf, Shape)> }
// SAFETY: nach dem Laden nur noch gelesen.
unsafe impl Sync for Arena {}

impl Arena {
    pub fn shape(&self, layer: usize) -> Shape { self.layers[layer].1 }
    /// Gepinnte Adresse eines Experten, `shape(layer).bytes` lang.
    pub fn expert(&self, layer: usize, expert: usize) -> *const c_void {
        let (b, s) = &self.layers[layer];
        assert!((expert + 1) * s.bytes <= b.size);
        b.ptr.wrapping_add(expert * s.bytes) as _
    }
    pub fn bytes(&self) -> usize { self.layers.iter().map(|l| l.0.size).sum() }
}

pub struct Offload {
    dense: DevicePtr,
    /// Dateiversatz (bei verbundenen Tensoren der des ersten Teils) → Versatz in `dense`, Bytes.
    at: HashMap<u64, (usize, usize)>,
    pub arena: Arena,
    /// `token_embd`, Zeile für Zeile wie im GGUF.
    pub embd: Vec<u8>,
    /// Woher der MTP-Kopf stammt. Er ist dann die letzte Schicht des Katalogs und liegt ganz in `dense`.
    pub mtp_head: Option<std::path::PathBuf>,
}

/// Quelle eines Gerätetensors: Teile hintereinander, danach wahlweise F16 oder BF16 → F32.
struct Source { parts: Vec<(u64, u64)>, widen: Option<Ty>, bytes: usize }

fn append(a: &mut Tensor, b: Option<Tensor>, parts: &mut HashMap<u64, Vec<(u64, u64)>>) -> Result<()> {
    let Some(b) = b else { return Ok(()) };
    if a.ty != b.ty || a.dims[0] != b.dims[0] || a.shard != b.shard { return bad(format!("{} und {} nicht verbindbar", a.name, b.name)); }
    parts.insert(a.file_offset, vec![(a.file_offset, a.bytes), (b.file_offset, b.bytes)]);
    a.dims[1] += b.dims[1];
    a.bytes += b.bytes;
    Ok(())
}

/// Bringt den Katalog auf die Form nach dem Laden und liefert die Quellen der dichten Tensoren.
fn plan(cat: &mut Catalog) -> Result<Vec<(u64, Source)>> {
    let mut parts = HashMap::new();
    let mut widen = HashMap::new();
    for l in &mut cat.layers {
        for hc in [&mut l.hc_attn, &mut l.hc_ffn] { let i = hc.inject.take(); append(&mut hc.down_inject, i, &mut parts)?; }
        let conv = match &mut l.mixer {
            Mixer::Gdn(g) => { let a = g.alpha.take(); append(&mut g.beta_alpha, a, &mut parts)?; Some(&mut g.conv1d) }
            Mixer::Qsa(_) => None,
        };
        // Für diese Tensoren gibt es nur F32-Kernel.
        for t in conv.into_iter().chain(l.ple.as_mut().map(|p| &mut p.conv1d)).chain([&mut l.moe.shared_router]) {
            if matches!(t.ty, Ty::F16 | Ty::BF16) { widen.insert(t.file_offset, t.ty); t.ty = Ty::F32; t.bytes *= 2; }
        }
    }
    let skip: std::collections::HashSet<u64> = cat.layers.iter().flat_map(|l| [&l.moe.gate_exps, &l.moe.up_exps, &l.moe.down_exps])
        .chain([&cat.token_embd]).map(|t| t.file_offset).collect();
    cat.device_tensors(true).into_iter().filter(|t| !skip.contains(&t.file_offset)).map(|t| {
        if t.shard != 0 { return bad(format!("{} liegt nicht in Shard 0", t.name)); }
        let w = widen.get(&t.file_offset).copied();
        let parts = parts.remove(&t.file_offset).unwrap_or_else(|| vec![(t.file_offset, if w.is_some() { t.bytes / 2 } else { t.bytes })]);
        Ok((t.file_offset, Source { parts, widen: w, bytes: t.bytes as usize }))
    }).collect()
}

fn read(f: &File, src: &Source) -> Result<Vec<u8>> {
    let mut v = vec![0u8; src.parts.iter().map(|p| p.1 as usize).sum()];
    let mut at = 0;
    for &(o, n) in &src.parts { f.read_exact_at(&mut v[at..at + n as usize], o)?; at += n as usize; }
    if let Some(ty) = src.widen {
        let f = |b: &[u8; 2]| { let h = u16::from_le_bytes(*b); if ty == Ty::BF16 { f32::from_bits((h as u32) << 16) } else { f16_to_f32(h) } };
        v = v.as_chunks::<2>().0.iter().flat_map(|b| f(b).to_le_bytes()).collect();
    }
    if v.len() != src.bytes { return bad("Länge eines dichten Tensors"); }
    Ok(v)
}

pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, (h >> 10 & 31) as u32, (h & 1023) as u32);
    let v = match e { 0 => m as f32 * 2f32.powi(-24), 31 => return f32::from_bits(s << 31 | 0x7f80_0000 | m << 13), _ => f32::from_bits((e + 112) << 23 | m << 13) };
    if s == 1 { -v } else { v }
}

pub(crate) fn mem_available() -> u64 {
    std::fs::read_to_string("/proc/meminfo").ok().and_then(|s| s.lines().find_map(|l| l.strip_prefix("MemAvailable:")?.split_whitespace().next()?.parse::<u64>().ok()))
        .map_or(0, |k| k * 1024)
}

impl Offload {
    /// Füllt Arena und dichte Gewichte. Ändert `cat` auf die geladene Form. Vor dem ersten Anlegen steht die RAM-Prüfung.
    pub fn load(d: &Device, cat: &mut Catalog, path: &std::path::Path, threads: usize, mtp: Option<&std::path::Path>) -> Result<Self> {
        let head = mtp.map(|p| crate::mtp_head::load(p, cat.layers.len())).transpose()?;
        let experts = cat.config.n_expert;
        let shapes: Vec<Shape> = cat.layers.iter().map(|l| Shape::new(experts, [&l.moe.gate_exps, &l.moe.up_exps, &l.moe.down_exps])).collect();
        let need: u64 = shapes.iter().map(|s| (s.bytes * experts) as u64).sum();
        let free = mem_available();
        if need + RAM_RESERVE > free {
            return bad(format!("Expertenarena braucht {:.1} GiB RAM und {} GiB Reserve, verfügbar {:.1} GiB (nichts geladen)",
                need as f64 / (1u64 << 30) as f64, RAM_RESERVE >> 30, free as f64 / (1u64 << 30) as f64));
        }
        let sources = plan(cat)?;
        let file = File::open(path)?;
        let mut embd = vec![0u8; cat.token_embd.bytes as usize];
        file.read_exact_at(&mut embd, cat.token_embd.file_offset)?;
        let mut o = Offload { dense: DevicePtr { ptr: std::ptr::null_mut(), size: 0 }, at: HashMap::new(), arena: Arena { layers: Vec::new() }, embd, mtp_head: mtp.map(Into::into) };
        let extra = head.as_ref().map_or(&[][..], |h| &h.data);
        let r = o.fill(d, cat, &file, &sources, extra, shapes, threads);
        if let Err(e) = r { o.free(d); return Err(e); }
        // Erst jetzt: Die Arena gilt nur für die Schichten des Modells.
        cat.layers.extend(head.map(|h| h.layer));
        Ok(o)
    }

    fn fill(&mut self, d: &Device, cat: &Catalog, file: &File, sources: &[(u64, Source)], extra: &[(u64, Vec<u8>)], shapes: Vec<Shape>, threads: usize) -> Result<()> {
        let mut total = 0;
        for (key, s) in sources { self.at.insert(*key, (total, s.bytes)); total += s.bytes.next_multiple_of(4096); }
        for (key, b) in extra { self.at.insert(*key, (total, b.len())); total += b.len().next_multiple_of(4096); }
        // Rand: Die Zeilenkernel lesen in festen Blöcken, bis 128 Bytes hinter den letzten Tensor.
        self.dense = d.alloc_device(total + 4096, 1 << 21).map_err(ze)?;
        let list = d.immediate_list(d.copy_group().ok_or_else(|| Error::Format("keine Copy-Engine".into()))?, 0).map_err(ze)?;
        let mut stage = d.alloc_host(64 << 20, 4096).map_err(ze)?;
        let sent = sources.iter().try_for_each(|(key, s)| self.send(&list, &mut stage, self.at[key].0, &read(file, s)?))
            .and_then(|()| extra.iter().try_for_each(|(key, b)| self.send(&list, &mut stage, self.at[key].0, b)));
        // Nach einem Fehler beim Kopieren kann die Karte den Puffer noch lesen, dann bleibt er belegt.
        if sent.is_ok() || list.sync().is_ok() { unsafe { d.free(stage.ptr as _) }.map_err(ze)?; }
        sent?;
        for s in shapes {
            self.arena.layers.push((d.alloc_host(s.bytes * cat.config.n_expert, 4096).map_err(ze)?, s));
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let (arena, next) = (&self.arena, &next);
        std::thread::scope(|sc| {
            let hs: Vec<_> = (0..threads.max(1)).map(|_| sc.spawn(move || -> Result<()> {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(l) = cat.layers.get(i) else { return Ok(()) };
                    let sh = arena.shape(i);
                    for (p, t) in [&l.moe.gate_exps, &l.moe.up_exps, &l.moe.down_exps].into_iter().enumerate() {
                        for e in 0..cat.config.n_expert {
                            // SAFETY: Jede Schicht gehört genau einem Faden, die Teile überlappen nicht.
                            let dst = unsafe { std::slice::from_raw_parts_mut((arena.expert(i, e) as *mut u8).add(sh.part[p]), sh.len[p]) };
                            file.read_exact_at(dst, t.file_offset + (e * sh.len[p]) as u64)?;
                        }
                        // Die Arena ist die einzige RAM-Kopie, der Seitencache der Datei wird nicht gebraucht.
                        unsafe { libc::posix_fadvise(file.as_raw_fd(), t.file_offset as _, t.bytes as _, libc::POSIX_FADV_DONTNEED); }
                    }
                }
            })).collect();
            hs.into_iter().try_for_each(|h| h.join().unwrap_or_else(|_| bad("Ladefaden abgebrochen")))
        })
    }

    fn send(&self, l: &CmdList, stage: &mut HostBuf, at: usize, data: &[u8]) -> Result<()> {
        let mut off = at;
        for c in data.chunks(stage.size) {
            stage.as_mut_slice()[..c.len()].copy_from_slice(c);
            // SAFETY: Ziel liegt in `dense`, der Puffer bleibt bis zum `sync` unverändert.
            unsafe { l.copy((self.dense.ptr as *mut u8).add(off) as _, stage.ptr as _, c.len(), None) }.map_err(ze)?;
            l.sync().map_err(ze)?;
            off += c.len();
        }
        Ok(())
    }

    pub fn device_ptr(&self, t: &Tensor) -> Option<*mut c_void> {
        let &(at, bytes) = self.at.get(&t.file_offset)?;
        (bytes as u64 == t.bytes).then(|| (self.dense.ptr as *mut u8).wrapping_add(at) as _)
    }
    pub fn dense_bytes(&self) -> usize { self.dense.size }

    pub(crate) fn free(&mut self, d: &Device) {
        // SAFETY: Aufrufer ist der Drop des Modells, danach nutzt niemand die Puffer.
        unsafe {
            if !self.dense.ptr.is_null() { let _ = d.free(self.dense.ptr); }
            for (b, _) in self.arena.layers.drain(..) { let _ = d.free(b.ptr as _); }
        }
        self.dense.ptr = std::ptr::null_mut();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_widening_covers_every_value() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert!(f16_to_f32(0x7c01).is_nan() && f16_to_f32(0xfc00) == f32::NEG_INFINITY);
    }

    /// Nur Kopfdaten der echten Datei, keine Karte.
    #[test]
    fn plan_matches_the_real_file() {
        let p = std::path::Path::new("/path/to/models/qwen3.8-flash-next/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf");
        if !p.exists() { eprintln!("übersprungen: Modelldatei fehlt"); return; }
        let ds = crate::Dataset::open(p).unwrap();
        let mut cat = Catalog::build(&ds).unwrap();
        let shapes: Vec<Shape> = cat.layers.iter().map(|l| Shape::new(512, [&l.moe.gate_exps, &l.moe.up_exps, &l.moe.down_exps])).collect();
        let src = plan(&mut cat).unwrap();
        let gib = |n: usize| n as f64 / (1u64 << 30) as f64;
        println!("dicht {:.2} GiB, Arena {:.2} GiB", gib(src.iter().map(|s| s.1.bytes).sum()), gib(shapes.iter().map(|s| s.bytes * 512).sum()));
        assert!(cat.layers.iter().all(|l| l.hc_attn.down_inject.dims == [10240, 324] && l.hc_ffn.inject.is_none()));
        let (mut lo, mut hi) = (usize::MAX, 0);
        for s in &shapes { assert!(s.part.iter().all(|p| p % UNIT == 0)); lo = lo.min(s.bytes); hi = hi.max(s.bytes); }
        println!("Experte {lo}..{hi} Bytes");
        for (k, s) in &src { assert_eq!(s.parts[0].0, *k); assert_eq!(s.parts.iter().map(|p| p.1 as usize).sum::<usize>() * if s.widen.is_some() { 2 } else { 1 }, s.bytes); }
        assert_eq!(cat.layers[1].ple.as_ref().unwrap().conv1d.ty, Ty::F32);
    }
}
