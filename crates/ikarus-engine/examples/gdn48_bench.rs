//! GDN-Zustand von Flash-Next über viele Zeilen: FP32 Zeile für Zeile als Referenz, `scan.cl` und `esimd_gdn48.cpp`.
//! Aufruf: gdn48_bench [Zeilen...]
use ikarus_l0::Device;
use std::{ffi::c_void, time::Instant};

fn main() {
    let rows: Vec<usize> = std::env::args().skip(1).map(|a| a.parse().unwrap()).collect();
    let rows = if rows.is_empty() { vec![37, 2048, 4096] } else { rows };
    let d = Device::open(ikarus_loader::model::B70).unwrap();
    let l = d.compute_list(true).unwrap();
    let mut x = ikarus_prefill::xmx::Xmx::load_for(&d, true).unwrap();
    let most = *rows.iter().max().unwrap();
    const W: usize = 10336;
    // Schlüssel mit Länge 1 aus 40 Richtungen, damit sich Einträge überschreiben.
    let mut z = 1u64;
    let mut rnd = || { z = z.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((z >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 };
    let dirs: Vec<f32> = (0..40 * 128).map(|_| rnd()).collect();
    let mut p = vec![0f32; most * W];
    for r in p.chunks_mut(W) {
        for h in 0..32 {
            let k = ((rnd() + 1.0) * 20.0) as usize % 40;
            let v = &mut r[h * 128..][..128];
            for (i, v) in v.iter_mut().enumerate() { *v = dirs[k * 128 + i] + 0.05 * rnd(); }
            let n = v.iter().map(|a| a * a).sum::<f32>().sqrt();
            v.iter_mut().for_each(|a| *a /= n);
        }
        for v in &mut r[4096..10240] { *v = rnd(); }
        for v in &mut r[10240..10288] { *v = 0.5 + 0.49 * rnd(); }
        for v in &mut r[10288..] { *v = 0.95 + 0.049 * rnd(); }
    }
    let st0: Vec<f32> = (0..48 * 16384).map(|_| 0.2 * rnd()).collect();
    let (dp, ds, dout) = (d.alloc_device(p.len() * 4, 64).unwrap(), d.alloc_device(st0.len() * 4, 64).unwrap(), d.alloc_device(most * 6144 * 4, 64).unwrap());
    unsafe { l.copy(dp.ptr, p.as_ptr().cast(), p.len() * 4, None).unwrap() };
    l.sync().unwrap();
    for n in rows {
        let mut base: Option<(Vec<f32>, Vec<f32>)> = None;
        for (name, scan, new) in [("FP32", false, false), ("scan.cl", true, false), ("gdn48", true, true)] {
            x.gdn48_on = new;
            let mut best = f64::MAX;
            for _ in 0..5 {
                unsafe { l.copy(ds.ptr, st0.as_ptr().cast(), st0.len() * 4, None).unwrap() };
                l.sync().unwrap();
                let t = Instant::now();
                unsafe { x.gdn(&l, scan, n as u32, ds.ptr, dp.ptr, dout.ptr).unwrap() };
                l.sync().unwrap();
                best = best.min(t.elapsed().as_secs_f64() * 1e3);
            }
            let (mut s, mut o) = (vec![0f32; st0.len()], vec![0f32; n * 6144]);
            unsafe {
                l.copy(s.as_mut_ptr().cast::<c_void>(), ds.ptr, s.len() * 4, None).unwrap();
                l.copy(o.as_mut_ptr().cast::<c_void>(), dout.ptr, o.len() * 4, None).unwrap();
            }
            l.sync().unwrap();
            let rel = |a: &[f32], b: &[f32]| (a.iter().zip(b).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() / b.iter().map(|b| (*b as f64).powi(2)).sum::<f64>()).sqrt();
            match &base {
                None => { println!("{n} Zeilen {name}: {best:.2} ms"); base = Some((s, o)); }
                Some((bs, bo)) => println!("{n} Zeilen {name}: {best:.2} ms, Ausgabe {:.1e}, Zustand {:.1e}", rel(&o, bo), rel(&s, bs)),
            }
        }
    }
    unsafe { d.free(dp.ptr).unwrap(); d.free(ds.ptr).unwrap(); d.free(dout.ptr).unwrap(); }
}
