//! Attention von Flash-Next über gewählte Gruppen: FP32 als Referenz, `sparse_mrq` und `esimd_qsa_rows.cpp`.
//! Decode: allein, als Fenster und im Stapel (Tabellen je Folge) müssen bitgleich sein, an jeder Position.
//! Aufruf: qsa_rows_bench [erste Position...]
use ikarus_l0::Device;
use ikarus_prefill::xmx::{Pool, Xmx};
use std::{ffi::c_void, time::Instant};

fn main() {
    let first: Vec<usize> = std::env::args().skip(1).map(|a| a.parse().unwrap()).collect();
    let first = if first.is_empty() { vec![0, 1000, 2048, 12288, 28672] } else { first };
    let d = Device::open(ikarus_loader::model::B70).unwrap();
    let l = d.compute_list(true).unwrap();
    let mut x = Xmx::load_for(&d, true).unwrap();
    const N: usize = 4096;
    let most = first.iter().max().unwrap() + N;
    let mut z = 1u64;
    let mut rnd = || { z = z.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (z >> 32) as u32 };
    let qg: Vec<f32> = (0..N * 24 * 512).map(|_| (rnd() as f32 / 4294967296.0 - 0.5) * 1.5).collect();
    let mut tok = vec![0u8; most * 528];
    for t in tok.chunks_mut(528) {
        for b in &mut t[..512] { *b = rnd() as u8; }
        for (i, s) in [0.08f32, 0.09, 0.07, 0.06].iter().enumerate() { t[512 + i * 4..][..4].copy_from_slice(&s.to_le_bytes()); }
    }
    let status = vec![0u32; most];
    let buf = |bytes: usize| d.alloc_device(bytes, 64).unwrap();
    let up = |p: &ikarus_l0::DevicePtr, v: *const c_void, n: usize| { unsafe { l.copy(p.ptr, v, n, None).unwrap() }; l.sync().unwrap(); };
    let (dq, dt, ds, dg, dc, dout) = (buf(qg.len() * 4), buf(tok.len()), buf(status.len() * 4), buf(N * 2048), buf(N * 4), buf(N * 24 * 1024));
    up(&dq, qg.as_ptr().cast(), qg.len() * 4);
    up(&dt, tok.as_ptr().cast(), tok.len());
    up(&ds, status.as_ptr().cast(), status.len() * 4);
    let (tab, bq, bg, bc, bo) = (buf(4096), buf(8 * 24 * 2048), buf(8 * 2048), buf(64), buf(8 * 24 * 1024));
    for f in first {
        // Nachbarzeilen wählen ähnlich: Je Zeile wechselt etwa ein Zehntel der Gruppen.
        let mut groups = vec![0u32; N * 512];
        let mut set: std::collections::BTreeSet<u32> = (0..(f as u32 / 4).min(512)).collect();
        for r in 0..N {
            let full = ((f + r + 1) / 4) as u32;
            if full <= 512 { set = (0..full).collect(); } else { for _ in 0..50 { let k = *set.iter().nth(rnd() as usize % 512).unwrap(); set.remove(&k); while set.len() < 512 { set.insert(rnd() % full); } } }
            for (o, g) in groups[r * 512..].iter_mut().zip(&set) { *o = *g; }
        }
        up(&dg, groups.as_ptr().cast(), groups.len() * 4);
        let counts: Vec<u32> = (0..N).map(|r| (((f + r + 1) / 4) as u32).min(512)).collect();
        up(&dc, counts.as_ptr().cast(), N * 4);
        let mut base: Option<Vec<f32>> = None;
        for name in ["FP32", "sparse_mrq", "qsa_rows"] {
            x.qsa_rows_on = name == "qsa_rows";
            let mut best = f64::MAX;
            for _ in 0..4 {
                let pool = Pool { tokens: dt.ptr, status: ds.ptr, groups: dg.ptr, counts: dc.ptr };
                let t = Instant::now();
                unsafe { if name == "FP32" { x.attention_f32(&l, f as u32, N as u32, dq.ptr, dout.ptr, pool).unwrap() } else { x.attention(&l, f as u32, N as u32, dq.ptr, dout.ptr, pool).unwrap() } };
                l.sync().unwrap();
                best = best.min(t.elapsed().as_secs_f64() * 1e3);
            }
            let mut o = vec![0f32; N * 24 * 256];
            unsafe { l.copy(o.as_mut_ptr().cast(), dout.ptr, o.len() * 4, None).unwrap() };
            l.sync().unwrap();
            match &base {
                None => {
                    println!("ab {f}, {N} Zeilen, {name}: {best:.2} ms");
                    // Decode: 1 bis 4 Zeilen, 64 Läufe (jeder Rest der laufenden Gruppe) gegen dieselbe Referenz.
                    for (neu, rows) in [false, true].into_iter().flat_map(|n| [1usize, 2, 3, 4].map(|r| (n, r))) {
                        x.qsa_rows_on = neu;
                        let at = |p: *mut c_void, bytes: usize| p.wrapping_byte_add(bytes);
                        let t = Instant::now();
                        for b in 0..64 {
                            let r = b * rows;
                            let pool = Pool { tokens: dt.ptr, status: ds.ptr, groups: at(dg.ptr, r * 2048), counts: at(dc.ptr, r * 4) };
                            unsafe { x.attention_decode_split(&l, (f + r) as u32, rows as u32, at(dq.ptr, r * 24 * 2048), at(dout.ptr, r * 24 * 1024), pool).unwrap() };
                        }
                        l.sync().unwrap();
                        let us = t.elapsed().as_secs_f64() * 1e6 / 64.0;
                        let mut a = vec![0f32; 64 * rows * 24 * 256];
                        unsafe { l.copy(a.as_mut_ptr().cast(), dout.ptr, a.len() * 4, None).unwrap() };
                        l.sync().unwrap();
                        let e = (a.iter().zip(&o).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() / o[..a.len()].iter().map(|b| (*b as f64).powi(2)).sum::<f64>()).sqrt();
                        println!("  Decode {rows} Zeilen, {}: {us:.1} us, Abweichung {e:.1e}", if neu { "qsa_split" } else { "bisher" });
                    }
                    // Dieselben 512 Zeilen allein, als Fenster und im Stapel, Zeilen im Stapel weit auseinander.
                    const M: usize = 512;
                    let at = |p: *mut c_void, bytes: usize| p.wrapping_byte_add(bytes);
                    for neu in [false, true] {
                        x.qsa_rows_on = neu;
                        let read = || { let mut a = vec![0u32; M * 24 * 256]; unsafe { l.copy(a.as_mut_ptr().cast(), dout.ptr, a.len() * 4, None).unwrap() }; l.sync().unwrap(); a };
                        let mut alone: Option<Vec<u32>> = None;
                        for (what, rows) in [("allein", 1usize), ("Fenster", 3), ("Fenster", 8), ("Stapel", 2), ("Stapel", 5), ("Stapel", 8)] {
                            let mut us = 0.0;
                            if what == "Stapel" {
                                // Tabellen: KV, Status, Position; Q, Gruppen und Ausgabe liegen je Stapel hintereinander.
                                for b in 0..M / rows {
                                    let pick: Vec<usize> = (0..rows).map(|j| b + j * (M / rows)).collect();
                                    let (h, st, fs): (Vec<u64>, Vec<u64>, Vec<u32>) = (vec![dt.ptr as u64; rows], vec![ds.ptr as u64; rows], pick.iter().map(|r| (f + r) as u32).collect());
                                    up(&tab, h.as_ptr().cast(), rows * 8);
                                    unsafe {
                                        l.copy(at(tab.ptr, 512), st.as_ptr().cast(), rows * 8, None).unwrap();
                                        l.copy(at(tab.ptr, 1024), fs.as_ptr().cast(), rows * 4, None).unwrap();
                                        for (j, &r) in pick.iter().enumerate() {
                                            l.copy(at(bq.ptr, j * 24 * 2048), at(dq.ptr, r * 24 * 2048), 24 * 2048, None).unwrap();
                                            l.copy(at(bg.ptr, j * 2048), at(dg.ptr, r * 2048), 2048, None).unwrap();
                                            l.copy(at(bc.ptr, j * 4), at(dc.ptr, r * 4), 4, None).unwrap();
                                        }
                                        l.sync().unwrap();
                                        let t = Instant::now();
                                        x.attention_decode_split_batch(&l, rows as u32, bq.ptr, bo.ptr, tab.ptr, at(tab.ptr, 1024), bg.ptr, bc.ptr, at(tab.ptr, 512)).unwrap();
                                        l.sync().unwrap();
                                        us += t.elapsed().as_secs_f64() * 1e6;
                                        for (j, &r) in pick.iter().enumerate() { l.copy(at(dout.ptr, r * 24 * 1024), at(bo.ptr, j * 24 * 1024), 24 * 1024, None).unwrap(); }
                                        l.sync().unwrap();
                                    }
                                }
                                us /= (M / rows) as f64;
                            } else {
                                for r in (0..M / rows * rows).step_by(rows) {
                                    let pool = Pool { tokens: dt.ptr, status: ds.ptr, groups: at(dg.ptr, r * 2048), counts: at(dc.ptr, r * 4) };
                                    let t = Instant::now();
                                    unsafe { x.attention_decode_split(&l, (f + r) as u32, rows as u32, at(dq.ptr, r * 24 * 2048), at(dout.ptr, r * 24 * 1024), pool).unwrap() };
                                    l.sync().unwrap();
                                    us += t.elapsed().as_secs_f64() * 1e6;
                                }
                                us /= (M / rows) as f64;
                            }
                            let a = read();
                            let n = M / rows * rows;
                            let e = (a[..n * 6144].iter().zip(&o).map(|(a, b)| (f32::from_bits(*a) as f64 - *b as f64).powi(2)).sum::<f64>() / o[..n * 6144].iter().map(|b| (*b as f64).powi(2)).sum::<f64>()).sqrt();
                            let w = alone.get_or_insert_with(|| a.clone());
                            let same = (0..n).filter(|r| a[r * 6144..][..6144] == w[r * 6144..][..6144]).count();
                            println!("  {} {what} {rows}: {us:.0} us mit Warten, Abweichung {e:.1e}, bitgleich zu allein {same} von {n}", if neu { "neu   " } else { "bisher" });
                        }
                    }
                    base = Some(o);
                }
                Some(b) => {
                    let e = (o.iter().zip(b).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() / b.iter().map(|b| (*b as f64).powi(2)).sum::<f64>()).sqrt();
                    println!("ab {f}, {N} Zeilen, {name}: {best:.2} ms, Abweichung {e:.1e}");
                }
            }
        }
    }
    for p in [dq, dt, ds, dg, dc, dout, tab, bq, bg, bc, bo] { unsafe { d.free(p.ptr).unwrap() } }
}
