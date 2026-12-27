//! HC-Mix aus dem INT8-Strom (IKARUS_HC_MIX_I8) gegen den FP32-Kernel.
//! 1. Rechnet der Kernel richtig? Der FP32-Kernel bekommt die zurückgerechneten INT8-Werte (inv = nw = 1): Beide müssen übereinstimmen.
//! 2. Wie viel macht die INT8-Rundung aus? Der FP32-Kernel bekommt den echten Strom.
//! Aufruf: mix_check [hc.f32 nw.f32]   Ohne Dateien Zufallswerte mit einzelnen Ausreißern; hc = [Zeilen][8192].
use ikarus_engine::{buf::Buf, Glue};
use ikarus_l0::Device;
use ikarus_prefill::xmx::{W8DenseWeight, Xmx};
use std::ptr::null;

struct Rng(u64);
impl Rng {
    fn u(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
    fn f(&mut self) -> f32 { ((self.u() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 }
}

fn main() {
    let d = Device::open(0xe223).unwrap();
    let g = Glue::load(&d).unwrap();
    let mut xmx = Xmx::load(&d).unwrap();
    let l = d.compute_list(true).unwrap();
    let mut rng = Rng(7);
    let a: Vec<String> = std::env::args().skip(1).collect();
    let file = |p: &str| std::fs::read(p).unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect::<Vec<f32>>();
    let real = (a.len() == 2).then(|| (file(&a[0]), file(&a[1])));
    let w8: Vec<i8> = (0..8192 * 256).map(|_| (rng.u() >> 56) as i8).collect();
    let sc = vec![0x1a25u16; 8192 / 16 * 2 * 16];
    let up = |v: &[f32]| { let b = Buf::new(&d, v.len() * 4); b.put(&l, v); b };
    let (bw, bs) = (Buf::new(&d, w8.len()), Buf::new(&d, sc.len() * 2));
    bw.put(&l, &w8);
    bs.put(&l, &sc);
    let w = W8DenseWeight { w8: bw.ptr(), sc: bs.ptr(), n: 8192, k: 256 };
    let sizes = real.as_ref().map_or(vec![1usize, 8, 70, 193, 1029], |r| vec![r.0.len() / 8192]);
    for rows in sizes {
        let (hc, nw) = real.clone().unwrap_or_else(|| {
            let hc = (0..rows * 8192).map(|i| rng.f() * if i % 977 == 0 { 60.0 } else { 3.0 }).collect();
            (hc, (0..8192).map(|_| rng.f()).collect())
        });
        let lo: Vec<f32> = (0..rows * 256).map(|_| rng.f()).collect();
        let (r, r32) = (rows as u32, rows.next_multiple_of(32));
        let (bhc, bnw, blo, one, inv1) = (up(&hc), up(&nw), up(&lo), up(&vec![1f32; 8192]), up(&vec![1f32; rows * 4]));
        let (inv, q, qs) = (Buf::new(&d, rows * 16), Buf::new(&d, r32 * 8192), Buf::new(&d, r32 * 1024));
        g.hc_update(&l, bhc.ptr(), null(), null(), null(), null(), null(), bnw.ptr(), null(), null(), inv.ptr(), 4, r, q.ptr(), qs.ptr(), null(), null()).unwrap();
        let (qv, sv): (Vec<i8>, Vec<f32>) = (q.get(&l, r32 * 8192), qs.get(&l, r32 * 256));
        let back: Vec<f32> = (0..rows * 8192).map(|i| {
            let (row, c) = (i / 8192, i % 8192);
            let t = (row / 8) * 256 + c / 32;
            qv[t * 256 + (row % 8) * 32 + c % 32] as f32 * sv[t * 8 + row % 8]
        }).collect();
        let bback = up(&back);
        let mut run = |hc: &Buf, nw: &Buf, inv: &Buf, fmt: u8| -> (Vec<f32>, Vec<i8>, Vec<f32>) {
            let (x, x8, xs) = (Buf::new(&d, rows * 8192), Buf::new(&d, r32 * 2048), Buf::new(&d, r32 * 64));
            unsafe { xmx.hc_up_mix_w8a8(&l, r, blo.ptr(), w, hc.ptr(), nw.ptr(), inv.ptr(), x.ptr(), x8.ptr(), xs.ptr(), null(), fmt).unwrap() };
            let n8 = rows.next_multiple_of(8);
            (x.get(&l, rows * 2048), x8.get(&l, n8 * 2048), xs.get(&l, n8 * 16))
        };
        let neu = run(&q, &bnw, &qs, 3);
        let soll = run(&bback, &one, &inv1, 0);
        let alt = run(&bhc, &bnw, &inv, 0);
        let rel = |a: &[f32], b: &[f32]| (a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>() / b.iter().map(|y| (*y as f64).powi(2)).sum::<f64>()).sqrt();
        let lsb = neu.1.iter().zip(&soll.1).map(|(a, b)| (*a as i32 - *b as i32).abs()).max().unwrap();
        // Zum Vergleich der Fehler, den schon das Einpacken von x in INT8 (128er-Blöcke) macht.
        let pack: Vec<f32> = (0..rows * 2048).map(|i| {
            let (row, c) = (i / 2048, i % 2048);
            alt.1[((row / 8) * 64 + c / 32) * 256 + (row % 8) * 32 + c % 32] as f32 * alt.2[((row / 8) * 16 + c / 128) * 8 + row % 8]
        }).collect();
        println!("{rows} Zeilen: Kernel gegen FP32-Kernel mit denselben INT8-Werten rel {:.2e}, INT8-Ausgabe höchstens {lsb} Stufe(n), Scale rel {:.2e} | INT8-Strom gegen FP32-Strom rel {:.2e} | vorhandener Packfehler von x rel {:.2e}",
            rel(&neu.0, &soll.0), rel(&neu.2, &soll.2), rel(&neu.0, &alt.0), rel(&pack, &alt.0));
        assert!(neu.0.iter().all(|v| v.is_finite()) && rel(&neu.0, &soll.0) < 1e-5 && lsb <= 1, "Kernel rechnet falsch");
    }
}
