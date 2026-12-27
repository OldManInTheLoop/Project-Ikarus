//! ik_hc_update / ik_hc_mix_inv gegen die getrennten Kernel (moe_combine, hc_scatter, group_rmsnorm, hc_mix).
use ikarus_engine::{buf::{cmp, Buf}, Glue};
use ikarus_l0::Device;
use std::ptr::null;
struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2. - 1. }
    fn v(&mut self, n: usize, s: f32) -> Vec<f32> { (0..n).map(|_| self.f() * s).collect() }
}
/// Streuen + Norm: ein Start gegen zwei, beide Modellbreiten. Muss bitgleich sein. Zeiten von der Uhr der Karte.
fn scatter_norm(d: &Device, flash: bool) -> bool {
    let (g, l, dim) = (Glue::load_for(d, flash).unwrap(), d.compute_list(true).unwrap(), if flash { 2560 } else { 2048 });
    let (mut rng, mut same) = (Rng(11), true);
    for rows in [1usize, 2, 4, 8, 63, 512] {
        let (mut hc, y, inj, nw) = (rng.v(rows * 4 * dim, 3.), rng.v(rows * dim, 0.001), rng.v(rows * 4, 2.), rng.v(4 * dim, 1.));
        // Jeder Strom in eigener Größe (2^-12 bis 4): Bei den kleinen Werten des Modells zählt eps mit, erst dort zeigt sich anderes Runden.
        for g in hc.chunks_mut(dim) { let k = (rng.f() * 7. - 5.).exp2(); for v in g { *v *= k; } }
        let b = |v: &Vec<f32>| { let x = Buf::new(d, v.len() * 4); x.put(&l, v); x };
        let (ha, hb, y, inj, nw, xa, xb) = (b(&hc), b(&hc), b(&y), b(&inj), b(&nw), b(&hc), b(&hc));
        let (r, n) = (rows as u32, dim as u32);
        let mut ns = [0f64; 2];
        for i in 0..50 {
            if i == 20 { l.sync().unwrap(); ikarus_l0::trace::start(d, 200).unwrap(); }
            g.hc_scatter(&l, ha.ptr(), y.ptr(), inj.ptr(), r, n).unwrap();
            g.rmsnorm(&l, ha.ptr(), nw.ptr(), xa.ptr(), r, 4, n, 4 * n, n, n).unwrap();
            g.hc_scatter_norm(&l, hb.ptr(), y.ptr(), inj.ptr(), nw.ptr(), xb.ptr(), r).unwrap();
        }
        l.sync().unwrap();
        for s in ikarus_l0::trace::take(d).unwrap() { ns[usize::from(s.name.contains("scatter_norm"))] += (s.end - s.start) / 30.; }
        let bits = |b: &Buf| b.get::<f32>(&l, rows * 4 * dim).iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let ok = bits(&ha) == bits(&hb) && bits(&xa) == bits(&xb) && bits(&xa).iter().any(|&v| v != 0);
        same &= ok;
        println!("Breite {dim}, {rows:2} Zeilen: {}, getrennt {:.2} µs, gemeinsam {:.2} µs", if ok { "bitgleich" } else { "ABWEICHUNG" }, ns[0] / 1e3, ns[1] / 1e3);
    }
    same
}

#[allow(clippy::needless_range_loop)]
fn main() {
    let d = Device::open(0xe223).unwrap();
    assert!(scatter_norm(&d, false) & scatter_norm(&d, true), "Streuen + Norm nicht bitgleich");
    let g = Glue::load(&d).unwrap();
    let l = d.compute_list(true).unwrap();
    let mut rng = Rng(7);
    let mut worst = 0f32;
    for &rows in &[1usize, 70, 133] {
        let (hc0, y, inj, eo, tw, so, sw, nw, gg) = (rng.v(rows * 8192, 3.), rng.v(rows * 2048, 1.), rng.v(rows * 4, 2.),
            rng.v(rows * 8 * 2048, 1.), rng.v(rows * 8, 0.3), rng.v(rows * 2048, 1.), rng.v(rows, 1.), rng.v(8192, 1.), rng.v(rows * 8192, 2.));
        let b = |v: &Vec<f32>| { let x = Buf::new(&d, v.len() * 4); x.put(&l, v); x };
        let (ha, hb, by, binj, beo, btw, bso, bsw, bnw, bg) = (b(&hc0), b(&hc0), b(&y), b(&inj), b(&eo), b(&tw), b(&so), b(&sw), b(&nw), b(&gg));
        let (ya, xna, xnb, inv, xa, xb) = (Buf::new(&d, rows * 8192), Buf::new(&d, rows * 32768), Buf::new(&d, rows * 32768),
            Buf::new(&d, rows * 16), Buf::new(&d, rows * 8192), Buf::new(&d, rows * 8192));
        let x16 = Buf::new(&d, rows.next_multiple_of(8) * 8192 * 2);
        let r32 = rows.next_multiple_of(32);
        let (a8, asc) = (Buf::new(&d, r32 * 8192), Buf::new(&d, r32 * 256 * 4));
        a8.put(&l, &vec![0x55u8; r32 * 8192]);
        asc.put(&l, &vec![7f32; r32 * 256]);
        let r = rows as u32;
        for combine in [false, true] {
            // alt
            if combine { g.moe_combine(&l, beo.ptr(), btw.ptr(), bso.ptr(), bsw.ptr(), ya.ptr(), r, 2048).unwrap(); }
            let yy = if combine { ya.ptr() } else { by.ptr() };
            g.hc_scatter(&l, ha.ptr(), yy, binj.ptr(), r, 2048).unwrap();
            g.rmsnorm(&l, ha.ptr(), bnw.ptr(), xna.ptr(), r, 4, 2048, 8192, 2048, 2048).unwrap();
            g.hc_mix(&l, xna.ptr(), bg.ptr(), xa.ptr(), r, 2048).unwrap();
            // neu
            let (yn, e, t, s) = if combine { (bso.ptr(), beo.ptr(), btw.ptr(), bsw.ptr()) } else { (by.ptr(), null(), null(), null()) };
            g.hc_update(&l, hb.ptr(), yn, binj.ptr(), e, t, s, bnw.ptr(), xnb.ptr(), x16.ptr(), inv.ptr(), 1 | 4 | if combine { 2 } else { 0 }, r, a8.ptr(), asc.ptr(), null(), null()).unwrap();
            g.hc_mix_inv(&l, hb.ptr(), bnw.ptr(), inv.ptr(), bg.ptr(), xb.ptr(), r, 2048, false).unwrap();
            // ik_hc_mix_inv8 (float8, INT8-A sc = 128) gegen ik_hc_mix_inv
            let x8b = Buf::new(&d, rows * 8192);
            let (q8, s8) = (Buf::new(&d, r32 * 2048), Buf::new(&d, r32 * 16 * 4));
            q8.put(&l, &vec![0x55u8; r32 * 2048]);
            s8.put(&l, &vec![7f32; r32 * 16]);
            g.hc_mix_inv8(&l, hb.ptr(), bnw.ptr(), inv.ptr(), bg.ptr(), x8b.ptr(), r, false, q8.ptr(), s8.ptr()).unwrap();
            let (xo, x8v): (Vec<f32>, Vec<f32>) = (xb.get(&l, rows * 2048), x8b.get(&l, rows * 2048));
            let same = xo.iter().zip(&x8v).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
            if same != xo.len() { worst = 1.0; }
            let e = cmp(&format!("R={rows} combine={combine} x (mix_inv8)"), &xo, &x8v); worst = worst.max(e);
            println!("  R={rows} combine={combine} mix_inv8 bitgleich {same}/{}", rows * 2048);
            let qv: Vec<i8> = q8.get(&l, r32 * 2048);
            let sv: Vec<f32> = s8.get(&l, r32 * 16);
            assert!(ikarus_engine::buf::finite_row(&sv));
            let (mut off1, mut bad, mut scm) = (0usize, 0usize, 0f32);
            for rr in 0..rows.next_multiple_of(8) { for kb in 0..16 {
                let vs: Vec<f32> = (0..128).map(|c| if rr < rows { x8v[rr * 2048 + kb * 128 + c] } else { 0.0 }).collect();
                let mx = vs.iter().fold(0f32, |m, v| m.max(v.abs()));
                let inv = if mx > 1e-12 { 127.0f32 / mx } else { 0.0 };
                let s_ref = if rr < rows { mx * (1.0f32 / 127.0) } else { 0.0 };
                scm = scm.max((sv[((rr / 8) * 16 + kb) * 8 + rr % 8] - s_ref).abs() / s_ref.abs().max(1e-30));
                for c in 0..128 {
                    let col = kb * 128 + c;
                    let want = (vs[c] * inv).round_ties_even().clamp(-128.0, 127.0) as i32;
                    let got = qv[((rr / 8) * 64 + col / 32) * 256 + (rr % 8) * 32 + col % 32] as i32;
                    if got != want { if (got - want).abs() == 1 { off1 += 1 } else { bad += 1 } }
                }
            } }
            println!("  R={rows} combine={combine} int8 sc128: ±1 {off1}, schlimmer {bad}, Scale max rel {scm:.1e}");
            if bad > 0 || off1 > rows * 8 || scm > 1e-6 { worst = 1.0; }
            let n = rows * 8192;
            for (name, a, bb, k) in [("hc", &ha, &hb, n), ("xn", &xna, &xnb, n), ("x", &xa, &xb, rows * 2048)] {
                let (va, vb): (Vec<f32>, Vec<f32>) = (a.get(&l, k), bb.get(&l, k));
                let e = cmp(&format!("R={rows} combine={combine} {name}"), &va, &vb); worst = worst.max(e);
            }
            // FP16-Format
            let va: Vec<f32> = xna.get(&l, n);
            let vh: Vec<u16> = x16.get(&l, rows.next_multiple_of(8) * 8192);
            assert!(ikarus_engine::buf::finite_row(&va));
            let mut m = 0f32;
            for rr in 0..rows { for c in 0..8192 {
                let i = ((rr / 8) * 512 + c / 16) * 128 + (rr % 8) * 16 + c % 16;
                let h = half(vh[i]); assert!(h.is_finite(), "invalid FP16 at {i}"); m = m.max((h - va[rr * 8192 + c]).abs() / va[rr * 8192 + c].abs().max(1e-3));
            } }
            println!("  R={rows} combine={combine} xn16 max rel {m:.2e}"); if m > 1e-3 { worst = 1.0; }
            // INT8-A-Format (mm_w8a8_sc32_packed) gegen Host-Quantisierung des f32-xn (Regel wie prefill_pack_dense_a_w8a8_sc32).
            let q: Vec<i8> = a8.get(&l, r32 * 8192);
            let sc: Vec<f32> = asc.get(&l, r32 * 256);
            assert!(ikarus_engine::buf::finite_row(&sc));
            let (mut off1, mut bad, mut scm) = (0usize, 0usize, 0f32);
            for rr in 0..rows.next_multiple_of(8) { for kt in 0..256 {
                let t = (rr / 8) * 256 + kt;
                let vs: Vec<f32> = (0..32).map(|c| if rr < rows { va[rr * 8192 + kt * 32 + c] } else { 0.0 }).collect();
                let mx = vs.iter().fold(0f32, |m, v| m.max(v.abs()));
                let inv = if mx > 1e-12 { 127.0f32 / mx } else { 0.0 };
                let s_ref = if rr < rows { mx * (1.0f32 / 127.0) } else { 0.0 };
                scm = scm.max((sc[t * 8 + rr % 8] - s_ref).abs() / s_ref.abs().max(1e-30));
                for c in 0..32 {
                    let want = (vs[c] * inv).round_ties_even().clamp(-128.0, 127.0) as i32;
                    let got = q[t * 256 + (rr % 8) * 32 + c] as i32;
                    if got != want { if (got - want).abs() == 1 { off1 += 1 } else { bad += 1 } }
                }
            } }
            println!("  R={rows} combine={combine} int8: ±1 {off1}, schlimmer {bad}, Scale max rel {scm:.1e}");
            if bad > 0 || off1 > rows * 8 || scm > 1e-6 { worst = 1.0; }
        }
    }
    println!("{}", if worst < 1e-5 { "BESTANDEN" } else { "ABWEICHUNG" });
    if !worst.is_finite() || worst >= 1e-5 { std::process::exit(1); }
}
fn half(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as i32, (h & 1023) as f32);
    if e == 31 {
        return f32::from_bits((s << 31) | 0x7f80_0000 | ((h as u32 & 1023) << 13));
    }
    let v = if e == 0 { m * 2f32.powi(-24) } else { (1. + m / 1024.) * 2f32.powi(e - 15) };
    if s == 1 { -v } else { v }
}

#[test]
fn half_special_values_and_boundaries() {
    for h in 0u16..=u16::MAX {
        let v = half(h);
        assert_eq!(v.is_finite(), h & 0x7c00 != 0x7c00, "{h:04x}");
        assert_eq!(v.is_infinite(), h & 0x7fff == 0x7c00);
        if !v.is_nan() { assert_eq!(v.is_sign_negative(), h & 0x8000 != 0); }
    }
    assert_eq!(half(1), 2f32.powi(-24));
    assert_eq!(half(0x7bff), 65504.);
}
