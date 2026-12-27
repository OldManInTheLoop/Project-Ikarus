//! Prüft jeden Zwischenkernel auf der B70 gegen die Formeln aus ikarus-prefill/src/forward.rs (Codex),
//! mit synthetischen Werten in realen Formen. Faltungen über zwei Abschnitte (Zustand wird fortgeschrieben).
use ikarus_engine::{buf::{cmp, Buf}, Glue};
use ikarus_l0::Device;
use std::ptr::null;

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2. - 1. }
    fn v(&mut self, n: usize, s: f32) -> Vec<f32> { (0..n).map(|_| self.f() * s).collect() }
}
fn sigmoid(x: f32) -> f32 { 1. / (1. + (-x).exp()) }
fn dot(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum::<f64>() as f32 }
fn norm(x: &mut [f32], w: &[f32]) { let inv = (dot(x, x) / x.len() as f32 + 1e-6).sqrt().recip(); for (v, s) in x.iter_mut().zip(w) { *v *= inv * s; } }
fn rotate(x: &mut [f32], pos: usize) {
    for d in 0..32 {
        let (s, c) = (pos as f64 * 1e7f64.powf(-(d as f64) / 32.)).sin_cos();
        let (a, b) = (f64::from(x[d]), f64::from(x[d + 32]));
        x[d] = (a * c - b * s) as f32; x[d + 32] = (a * s + b * c) as f32;
    }
}
/// forward.rs `History::push` über eine ganze Folge (Zeilen x[t][c]), w[c*4+j].
fn conv_seq(x: &[Vec<f32>], w: &[f32], d: usize) -> Vec<Vec<f32>> {
    (0..x.len()).map(|n| (0..x[0].len()).map(|i| {
        let mut v = 0.;
        for j in 0..4 { if let Some(at) = n.checked_sub((3 - j) * d) { v += w[i * 4 + j] * x[at][i]; } }
        v * sigmoid(v)
    }).collect()).collect()
}
fn bf16(v: f32) -> u16 { (v.to_bits() >> 16) as u16 }
fn unbf16(b: u16) -> f32 { f32::from_bits((b as u32) << 16) }

fn main() {
    let d = Device::open(0xe223).unwrap();
    let g = Glue::load(&d).unwrap();
    let l = d.compute_list(true).unwrap();
    let mut rng = Rng(0x9e3779b97f4a7c15);
    let mut worst = 0f32;
    let mut w = |x: f32| worst = worst.max(x);
    let (r1, r2) = (5usize, 11usize);
    let rows = r1 + r2;

    // norm_gate: GDN-Ausgang [R][32×128], z aus qkvz [R][12288] ab 8192.
    {
        let x = rng.v(rows * 4096, 3.); let wn = rng.v(128, 1.); let z = rng.v(rows * 12288, 4.);
        let (bx, bw, bz, by) = (Buf::new(&d, x.len() * 4), Buf::new(&d, 512), Buf::new(&d, z.len() * 4), Buf::new(&d, x.len() * 4));
        bx.put(&l, &x); bw.put(&l, &wn); bz.put(&l, &z);
        g.norm_gate(&l, bx.ptr(), bw.ptr(), bz.p.ptr.wrapping_byte_add(8192 * 4), by.ptr(), rows as u32, 32, 128, 4096, 12288).unwrap();
        let gy: Vec<f32> = by.get(&l, x.len());
        let mut c = x.clone();
        for r in 0..rows { for h in 0..32 {
            let o = &mut c[r * 4096 + h * 128..r * 4096 + (h + 1) * 128]; norm(o, &wn);
            for (i, v) in o.iter_mut().enumerate() { *v *= sigmoid(z[r * 12288 + 8192 + h * 128 + i]); }
        } }
        w(cmp("norm_gate", &gy, &c));
    }

    // PLE: Gate + Faltung d=3 (bf16-Gewicht) mit x += gated + conv, über zwei Abschnitte.
    {
        let dim = 2048usize; let c4 = 4 * dim;
        let kn = rng.v(rows * c4, 1.); let qn = rng.v(rows * c4, 1.); let v = rng.v(rows * dim, 2.);
        let wconv: Vec<u16> = rng.v(c4 * 4, 0.5).into_iter().map(bf16).collect();
        let wn = rng.v(c4, 1.);
        let x0 = rng.v(rows * c4, 1.);
        let (bk, bq, bv) = (Buf::new(&d, kn.len() * 4), Buf::new(&d, qn.len() * 4), Buf::new(&d, v.len() * 4));
        let (bg, bn, bwc, bwn, bx, bs) = (Buf::new(&d, kn.len() * 4), Buf::new(&d, kn.len() * 4), Buf::new(&d, wconv.len() * 2),
            Buf::new(&d, c4 * 4), Buf::new(&d, x0.len() * 4), Buf::new(&d, 9 * c4 * 4));
        bk.put(&l, &kn); bq.put(&l, &qn); bv.put(&l, &v); bwc.put(&l, &wconv); bwn.put(&l, &wn); bx.put(&l, &x0);
        unsafe { l.zero(bs.p.ptr, 9 * c4 * 4).unwrap() };
        for (off, n) in [(0usize, r1), (r1, r2)] {
            let o = |b: &Buf, w: usize| b.p.ptr.wrapping_byte_add(off * w * 4);
            g.ple_gate(&l, o(&bk, c4), o(&bq, c4), o(&bv, dim), o(&bg, c4), n as u32, dim as u32).unwrap();
            g.rmsnorm(&l, o(&bg, c4), bwn.ptr(), o(&bn, c4), n as u32, 4, dim as u32, c4 as u32, dim as u32, dim as u32).unwrap();
            g.conv4_silu(&l, 3, o(&bn, c4), c4 as u32, bs.ptr(), bwc.ptr(), true, o(&bx, c4), c4 as u32, o(&bg, c4), true, c4 as u32, n as u32).unwrap();
        }
        let gx: Vec<f32> = bx.get(&l, x0.len());
        let gs: Vec<f32> = bs.get(&l, 9 * c4);
        let wf: Vec<f32> = wconv.iter().map(|&b| unbf16(b)).collect();
        let mut gated = Vec::new(); let mut normed = Vec::new();
        for r in 0..rows {
            let mut gr = Vec::with_capacity(c4);
            for s in 0..4 {
                let k = &kn[r * c4 + s * dim..r * c4 + (s + 1) * dim]; let q = &qn[r * c4 + s * dim..r * c4 + (s + 1) * dim];
                let sc = dot(k, q) / (dim as f32).sqrt();
                let gate = if sc == 0. { 0.5 } else { sigmoid(sc.abs().max(1e-6).sqrt().copysign(sc)) };
                gr.extend(v[r * dim..(r + 1) * dim].iter().map(|x| x * gate));
            }
            let mut nr = gr.clone();
            for (s, ws) in nr.chunks_mut(dim).zip(wn.chunks(dim)) { norm(s, ws); }
            gated.push(gr); normed.push(nr);
        }
        let conv = conv_seq(&normed, &wf, 3);
        let mut cx = x0.clone();
        for r in 0..rows { for i in 0..c4 { cx[r * c4 + i] += gated[r][i] + conv[r][i]; } }
        w(cmp("ple x", &gx, &cx));
        let cs: Vec<f32> = (rows - 9..rows).flat_map(|r| normed[r].clone()).collect();
        w(cmp("ple Zustand", &gs, &cs));
    }

    // GDN: Faltung d=1 (f32) von qkvz[..8192] (Stride 12288) nach packed (Stride 8256), dann prep.
    {
        let qkvz = rng.v(rows * 12288, 2.); let ab = rng.v(rows * 64, 3.);
        let wc = rng.v(8192 * 4, 0.7); let a = rng.v(32, 1.).into_iter().map(|x| -x.abs() - 0.1).collect::<Vec<_>>();
        let bias = rng.v(32, 1.);
        let (bq, bab, bwc, ba, bb, bp, bs) = (Buf::new(&d, qkvz.len() * 4), Buf::new(&d, ab.len() * 4), Buf::new(&d, wc.len() * 4),
            Buf::new(&d, 128), Buf::new(&d, 128), Buf::new(&d, rows * 8256 * 4), Buf::new(&d, 3 * 8192 * 4));
        bq.put(&l, &qkvz); bab.put(&l, &ab); bwc.put(&l, &wc); ba.put(&l, &a); bb.put(&l, &bias);
        unsafe { l.zero(bs.p.ptr, 3 * 8192 * 4).unwrap() };
        for (off, n) in [(0usize, r1), (r1, r2)] {
            let pp = bp.p.ptr.wrapping_byte_add(off * 8256 * 4);
            g.conv4_silu(&l, 1, bq.p.ptr.wrapping_byte_add(off * 12288 * 4), 12288, bs.ptr(), bwc.ptr(), false, pp, 8256, null(), false, 8192, n as u32).unwrap();
            g.gdn_prep(&l, pp, bab.p.ptr.wrapping_byte_add(off * 64 * 4), ba.ptr(), bb.ptr(), n as u32).unwrap();
        }
        let gp: Vec<f32> = bp.get(&l, rows * 8256);
        let src: Vec<Vec<f32>> = (0..rows).map(|r| qkvz[r * 12288..r * 12288 + 8192].to_vec()).collect();
        let conv = conv_seq(&src, &wc, 1);
        let mut cp = Vec::new();
        for (r, mut mix) in conv.into_iter().enumerate() {
            for h in mix[..4096].chunks_mut(128) { let inv = (dot(h, h) + 1e-6).sqrt().recip(); for v in h { *v *= inv; } }
            for &v in &ab[r * 64..r * 64 + 32] { mix.push(sigmoid(v)); }
            for h in 0..32 { let u = ab[r * 64 + 32 + h] + bias[h]; mix.push((a[h] * (u.max(0.) + (-u.abs()).exp().ln_1p())).exp()); }
            cp.extend(mix);
        }
        w(cmp("gdn packed", &gp, &cp));
    }

    // QSA: q [R][16×512] Norm+RoPE auf den ersten 256 je Kopf, Positionen nahe 256K.
    {
        let pos0 = 262_100u32;
        let q = rng.v(rows * 8192, 2.); let wq = rng.v(256, 1.);
        let (bq, bw) = (Buf::new(&d, q.len() * 4), Buf::new(&d, 1024));
        bq.put(&l, &q); bw.put(&l, &wq);
        g.norm_rope(&l, bq.ptr(), bw.ptr(), rows as u32, 16, 256, 8192, 512, (pos0, std::ptr::null())).unwrap();
        let gq: Vec<f32> = bq.get(&l, q.len());
        let mut c = q.clone();
        for r in 0..rows { for h in 0..16 { let o = &mut c[r * 8192 + h * 512..r * 8192 + h * 512 + 256]; norm(o, &wq); rotate(o, pos0 as usize + r); } }
        w(cmp("q norm+rope", &gq, &c));
    }

    // MoE: Router Top-8 + Shared-Gate, Combine, SwiGLU.
    {
        let dim = 2048usize;
        let mut logits = rng.v(rows * 256, 3.);
        logits[7] = logits[3]; // Gleichstand
        let x = rng.v(rows * dim, 1.); let wsh = rng.v(dim, 0.1);
        let (bl, bx, bw, bi, btw, bsw) = (Buf::new(&d, logits.len() * 4), Buf::new(&d, x.len() * 4), Buf::new(&d, dim * 4),
            Buf::new(&d, rows * 32), Buf::new(&d, rows * 32), Buf::new(&d, rows * 4));
        bl.put(&l, &logits); bx.put(&l, &x); bw.put(&l, &wsh);
        g.router_top8(&l, bl.ptr(), bx.ptr(), bw.ptr(), bi.ptr(), btw.ptr(), bsw.ptr(), rows as u32, dim as u32).unwrap();
        let gi: Vec<u32> = bi.get(&l, rows * 8); let gtw: Vec<f32> = btw.get(&l, rows * 8); let gsw: Vec<f32> = bsw.get(&l, rows);
        let (mut ci, mut ctw, mut csw) = (Vec::new(), Vec::new(), Vec::new());
        for r in 0..rows {
            let lg = &logits[r * 256..(r + 1) * 256];
            let mut ids: Vec<usize> = (0..256).collect();
            ids.sort_by(|&a, &b| lg[b].partial_cmp(&lg[a]).unwrap());
            let max = lg[ids[0]];
            let sum: f32 = ids[..8].iter().map(|&i| (lg[i] - max).exp()).sum();
            for &id in &ids[..8] { ci.push(id as u32); ctw.push((lg[id] - max).exp() / sum); }
            csw.push(sigmoid(dot(&wsh, &x[r * dim..(r + 1) * dim])));
        }
        let same = gi == ci;
        println!("  {:14} Top-8-IDs {}", "router", if same { "gleich" } else { "VERSCHIEDEN" });
        if !same { w(f32::INFINITY); }
        w(cmp("router w", &gtw, &ctw)); w(cmp("shared w", &gsw, &csw));

        let eo = rng.v(rows * 8 * dim, 1.); let so = rng.v(rows * dim, 1.);
        let (be, bso, by) = (Buf::new(&d, eo.len() * 4), Buf::new(&d, so.len() * 4), Buf::new(&d, rows * dim * 4));
        be.put(&l, &eo); bso.put(&l, &so);
        g.moe_combine(&l, be.ptr(), btw.ptr(), bso.ptr(), bsw.ptr(), by.ptr(), rows as u32, dim as u32).unwrap();
        let gy: Vec<f32> = by.get(&l, rows * dim);
        let mut cy = vec![0f32; rows * dim];
        for r in 0..rows { for i in 0..dim {
            let mut acc = gsw[r] * so[r * dim + i];
            for k in 0..8 { acc += gtw[r * 8 + k] * eo[(r * 8 + k) * dim + i]; }
            cy[r * dim + i] = acc;
        } }
        w(cmp("combine", &gy, &cy));

        let (gg, uu) = (rng.v(rows * 512, 4.), rng.v(rows * 512, 2.));
        let (bg, bu, bo) = (Buf::new(&d, gg.len() * 4), Buf::new(&d, uu.len() * 4), Buf::new(&d, gg.len() * 4));
        bg.put(&l, &gg); bu.put(&l, &uu);
        g.swiglu(&l, bg.ptr(), bu.ptr(), bo.ptr(), rows as u32, 512).unwrap();
        let go: Vec<f32> = bo.get(&l, gg.len());
        let co: Vec<f32> = gg.iter().zip(&uu).map(|(&a, &b)| a * sigmoid(a) * b).collect();
        w(cmp("swiglu", &go, &co));
    }
    println!("{}", if worst < 1e-4 { "BESTANDEN (rel_rms < 1e-4)" } else { "ABWEICHUNG" });
    if worst >= 1e-4 { std::process::exit(1) }
}
