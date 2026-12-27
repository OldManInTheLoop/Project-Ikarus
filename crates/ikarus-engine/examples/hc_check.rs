//! Prüft Embedding und HC-Mix/Scatter (Schicht 0, hc_attn) auf der B70 gegen eine CPU-Rechnung,
//! die forward.rs `mix`/`scatter` (Codex) Schritt für Schritt nachbildet.
//! Aufruf: hc_check <erster-shard.gguf> [Zeilen]
use ikarus_engine::{Glue, Proj, H, HC};
use ikarus_l0::{Device, DevicePtr};
use ikarus_loader::{Dataset, GgmlType};
use std::{ffi::c_void, fs::File, os::unix::fs::FileExt};

fn read(ds: &Dataset, files: &[File], name: &str) -> (GgmlType, Vec<u8>, Vec<u64>) {
    let t = ds.tensor(name).unwrap_or_else(|| panic!("{name}"));
    let mut b = vec![0u8; t.info.bytes as usize];
    files[t.shard].read_exact_at(&mut b, t.file_offset).unwrap();
    (t.info.ty, b, t.info.dims.clone())
}
fn f32s(b: &[u8]) -> Vec<f32> { b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect() }
fn q8_rows(b: &[u8], n: usize, k: usize) -> Vec<f32> {
    let mut w = Vec::with_capacity(n * k);
    for blk in b.as_chunks::<34>().0 { w.extend(ikarus_decode::reference::dequant_q8_0_block(blk)); }
    assert_eq!(w.len(), n * k);
    w
}
fn matvec(w: &[f32], x: &[f32], n: usize) -> Vec<f32> {
    let k = x.len();
    (0..n).map(|o| w[o * k..(o + 1) * k].iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32).collect()
}
fn sigmoid(x: f32) -> f32 { 1. / (1. + (-x).exp()) }
fn norm(x: &mut [f32], w: &[f32]) {
    let d: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
    let inv = ((d as f32) / x.len() as f32 + 1e-6).sqrt().recip();
    for (v, s) in x.iter_mut().zip(w) { *v *= inv * s; }
}

struct Buf<'a> { d: &'a Device, p: DevicePtr }
impl<'a> Buf<'a> {
    fn new(d: &'a Device, bytes: usize) -> Self { Buf { d, p: d.alloc_device(bytes.max(64), 64).unwrap() } }
    fn ptr(&self) -> *const c_void { self.p.ptr }
}
impl Drop for Buf<'_> { fn drop(&mut self) { unsafe { self.d.free(self.p.ptr).unwrap() } } }

fn put(d: &Device, l: &ikarus_l0::CmdList, b: &Buf, data: &[u8]) {
    let mut h = d.alloc_host(data.len(), 64).unwrap();
    h.as_mut_slice().copy_from_slice(data);
    unsafe { l.copy(b.p.ptr, h.ptr as *const c_void, data.len(), None).unwrap() };
    l.sync().unwrap();
    unsafe { d.free(h.ptr as *mut c_void).unwrap() };
}
fn get(d: &Device, l: &ikarus_l0::CmdList, b: &Buf, n: usize) -> Vec<f32> {
    let h = d.alloc_host(n * 4, 64).unwrap();
    unsafe { l.copy(h.ptr as *mut c_void, b.p.ptr, n * 4, None).unwrap() };
    l.sync().unwrap();
    let v = f32s(h.as_slice());
    unsafe { d.free(h.ptr as *mut c_void).unwrap() };
    v
}
use ikarus_engine::buf::cmp;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let gguf = a.get(1).expect("Aufruf: hc_check <erster-shard.gguf> [Zeilen]");
    let rows: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(37);
    let (h, hc) = (H as usize, HC as usize);
    let ds = Dataset::open(gguf).unwrap();
    let files: Vec<File> = ds.shards.iter().map(|s| File::open(&s.path).unwrap()).collect();
    let d = Device::open(0xe223).unwrap();
    println!("{} · Zwischenkernel:\n{}", d.info.name, ikarus_engine::glue::GATE.trim_end());
    let glue = Glue::load(&d).unwrap();
    let proj = Proj::load(&d).unwrap();
    let l = d.compute_list(true).unwrap();

    let (ety, emb, edims) = read(&ds, &files, "token_embd.weight");
    assert_eq!((ety, edims[0] as usize), (GgmlType::BF16, h));
    let (_, nw, _) = read(&ds, &files, "blk.0.hc_attn_norm.weight");
    let (dty, down, _) = read(&ds, &files, "blk.0.hc_attn_down_inject.weight");
    let (uty, up, _) = read(&ds, &files, "blk.0.hc_attn_up.weight");
    assert_eq!((dty, uty), (GgmlType::Q8_0, GgmlType::Q8_0));
    let ids: Vec<u32> = (0..rows as u32).map(|r| (r * 7919 + 13) % 248320).collect();

    let b_emb = Buf::new(&d, emb.len()); put(&d, &l, &b_emb, &emb);
    let b_nw = Buf::new(&d, nw.len()); put(&d, &l, &b_nw, &nw);
    let b_down = Buf::new(&d, down.len()); put(&d, &l, &b_down, &down);
    let b_up = Buf::new(&d, up.len()); put(&d, &l, &b_up, &up);
    let mut idb = d.alloc_host(rows * 4, 64).unwrap();
    for (c, v) in idb.as_mut_slice().as_chunks_mut::<4>().0.iter_mut().zip(&ids) { *c = v.to_le_bytes(); }
    let hc_b = Buf::new(&d, rows * hc * h * 4);
    let xn = Buf::new(&d, rows * hc * h * 4);
    let p = Buf::new(&d, rows * 260 * 4);
    let lo = Buf::new(&d, rows * 256 * 4);
    let inj = Buf::new(&d, rows * 4 * 4);
    let g = Buf::new(&d, rows * hc * h * 4);
    let x = Buf::new(&d, rows * h * 4);
    let (r, hh) = (rows as u32, H);

    // Gerät: Embedding → Norm → down_inject → pre → up → Mix → Scatter (y = x).
    let t0 = std::time::Instant::now();
    glue.embed_bf16(&l, b_emb.ptr(), idb.ptr as *const c_void, hc_b.ptr(), r, hh).unwrap();
    glue.rmsnorm(&l, hc_b.ptr(), b_nw.ptr(), xn.ptr(), r, HC, hh, HC * hh, hh, hh).unwrap();
    proj.mm(&l, dty, b_down.ptr(), xn.ptr(), p.ptr(), r, 260, HC * hh).unwrap();
    glue.hc_pre(&l, p.ptr(), lo.ptr(), inj.ptr(), r, 260, 256).unwrap();
    proj.mm(&l, uty, b_up.ptr(), lo.ptr(), g.ptr(), r, HC * hh, 256).unwrap();
    glue.hc_mix(&l, xn.ptr(), g.ptr(), x.ptr(), r, hh).unwrap();
    glue.hc_scatter(&l, hc_b.ptr(), x.ptr(), inj.ptr(), r, hh).unwrap();
    l.sync().unwrap();
    println!("Gerät: {rows} Zeilen, 7 Starts, eine Synchronisation, {:.2} ms (kalt)", t0.elapsed().as_secs_f64() * 1e3);
    let gx = get(&d, &l, &x, rows * h);
    let ginj = get(&d, &l, &inj, rows * 4);
    let ghc = get(&d, &l, &hc_b, rows * hc * h);

    // CPU nach forward.rs.
    let wn = f32s(&nw);
    let wd = q8_rows(&down, 260, hc * h);
    let wu = q8_rows(&up, hc * h, 256);
    let (mut cx, mut cinj, mut chc) = (Vec::new(), Vec::new(), Vec::new());
    for &id in &ids {
        let e: Vec<f32> = emb[id as usize * h * 2..(id as usize + 1) * h * 2].as_chunks::<2>().0.iter()
            .map(|b| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16)).collect();
        let row = e.repeat(4);
        let mut xr = row.clone();
        for (s, w) in xr.chunks_mut(h).zip(wn.chunks(h)) { norm(s, w); }
        let mut pr = matvec(&wd, &xr, 260);
        let ij: Vec<f32> = pr[256..].to_vec();
        pr.truncate(256);
        for v in &mut pr { *v *= 0.25; *v *= sigmoid(*v); }
        let gates = matvec(&wu, &pr, hc * h);
        let mut out = vec![0f32; h];
        for (i, (&v, &gg)) in xr.iter().zip(&gates).enumerate() { out[i % h] += v * sigmoid(gg) * 0.25; }
        let mut nr = row.clone();
        for (s, (st, &v)) in nr.chunks_mut(h).zip(&ij).enumerate() {
            let _ = s;
            let scale = 2. * sigmoid(v * 0.25);
            for (a, &o) in st.iter_mut().zip(&out) { *a += o * scale; }
        }
        cx.extend(out); cinj.extend(ij); chc.extend(nr);
    }
    let worst = [cmp("mix x", &gx, &cx), cmp("inject", &ginj, &cinj), cmp("hc neu", &ghc, &chc)]
        .into_iter().fold(0f32, f32::max);
    println!("{}", if worst < 1e-4 { "BESTANDEN (rel_rms < 1e-4)" } else { "ABWEICHUNG" });
    unsafe { d.free(idb.ptr as *mut c_void).unwrap() };
    if worst >= 1e-4 { std::process::exit(1) }
}
