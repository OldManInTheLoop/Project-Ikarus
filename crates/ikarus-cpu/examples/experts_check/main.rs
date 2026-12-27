//! Prüft den CPU-Kern mit echten Experten von Flash Next gegen den Kartenkernel, der dafür auf der CPU nachgebildet ist
//! (`checks/ref.cpp`), und gegen FP64. Braucht keine Karte. Aufruf über `checks/run.sh`.
use ikarus_cpu::{kernel::{self, Fmt, K, N, Tables}, pool::{Job, Model, Pool}};
use ikarus_loader::{Dataset, ggml::GgmlType as Ty};
mod plain;
use plain::Row;
use std::{collections::BTreeMap, ffi::{CString, c_void}, fs::File, os::unix::fs::FileExt, time::Duration};

type RefGu = unsafe extern "C" fn(i32, *const u8, u32, *const f32, *const u8, *mut f32, i32, extern "C" fn(f32) -> f32);
type RefDn = unsafe extern "C" fn(i32, *const u8, *const f32, *mut f32, i32);
extern "C" fn exp(x: f32) -> f32 { kernel::exp(x) }

fn fmt(t: Ty) -> Fmt {
    match t { Ty::IQ2XXS => Fmt::Iq2Xxs, Ty::IQ2XS => Fmt::Iq2Xs, Ty::IQ2S => Fmt::Iq2S, Ty::IQ3XXS => Fmt::Iq3Xxs, Ty::IQ3S => Fmt::Iq3S,
        Ty::Q2_0 => Fmt::Q2, Ty::IQ4NL => Fmt::Iq4Nl, t => panic!("{t:?}") }
}

/// Eingaben wie Aktivierungen: normalverteilt, wenige Ausreißer.
fn inputs(tokens: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut s = seed;
    let mut u = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((s >> 40) as f32 + 0.5) / 16777216.0 };
    (0..tokens).map(|_| (0..K).map(|_| { let g = (-2.0 * u().ln()).sqrt() * (6.2831853 * u()).cos(); if u() < 0.002 { g * 20.0 } else { g } }).collect()).collect()
}

fn dot64(r: &Row, a: &[f32]) -> f64 { a.iter().enumerate().map(|(i, a)| r.f[i] as f64 * r.s[i / 16] as f64 * *a as f64).sum() }
fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|v| v.to_bits()).collect() }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (gu, dn): (RefGu, RefDn) = unsafe {
        let h = libc::dlopen(CString::new(a[2].clone()).unwrap().as_ptr(), libc::RTLD_NOW);
        let f = |n: &std::ffi::CStr| { let p: *mut c_void = libc::dlsym(h, n.as_ptr()); assert!(!p.is_null(), "{n:?}"); p };
        (std::mem::transmute::<*mut c_void, RefGu>(f(c"ref_gate_up")), std::mem::transmute::<*mut c_void, RefDn>(f(c"ref_down")))
    };
    let ds = Dataset::open(&a[1]).unwrap();
    let files: Vec<File> = ds.shards.iter().map(|s| File::open(&s.path).unwrap()).collect();
    let iq = ikarus_decode::pack_iq_tables_le();
    let steps = plain::Tables::new(&iq);
    let (tables, card) = (Tables::new(&iq), ikarus_prefill::row_experts::tables(&iq));
    let mut pool = Pool::new(&[1, 3], &iq, Duration::ZERO).unwrap();
    let mut layers: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let find = |l: usize, p: &str| ds.tensor(&format!("blk.{l}.ffn_{p}_exps.weight"));
    for l in 0..64 { if let (Some(g), Some(d)) = (find(l, "gate"), find(l, "down")) { layers.entry(format!("{} + {}", g.info.ty.name(), d.info.ty.name())).or_default().push(l); } }
    println!("Format gate/up + down        Schichten  Experten  bitgleich  Fehler Karte  Fehler CPU (gegen FP64)");
    let mut bad = 0;
    for (name, ls) in &layers {
        let (mut same, mut total, mut err) = (0, 0, [0f64; 3]);
        for (i, &l) in [ls[0], *ls.last().unwrap()].iter().enumerate() {
            let t = ["gate", "up", "down"].map(|p| find(l, p).unwrap());
            let (fg, fd) = (fmt(t[0].info.ty), fmt(t[2].info.ty));
            assert_eq!(fmt(t[1].info.ty), fg);
            for e in [3 + i, 200 + i, 511 - i] {
                let part = |p: usize, size: usize| { let mut b = vec![0u8; size]; files[t[p].shard].read_exact_at(&mut b, t[p].file_offset + (e * size) as u64).unwrap(); b };
                let (sg, sd) = (N * fg.row(K), K * fd.row(N));
                let (g, u, d) = (&part(0, sg)[..], &part(1, sg)[..], &part(2, sd)[..]);
                let x = inputs(4, (l * 512 + e) as u64);
                let xs: Vec<&[f32]> = x.iter().map(|x| &x[..]).collect();
                // Karte: gate und up in einem Stück, 256 Bytes Rand, Token 10 Plätze auseinander.
                let mut w = [g, u].concat();
                w.resize(w.len() + 256, 0);
                let mut wd = d.to_vec();
                wd.resize(wd.len() + 256, 0);
                let flat = x.concat();
                for n in [1usize, 2, 4] {
                    let (mut m, mut o) = (vec![0f32; n * 10 * N], vec![0f32; n * 10 * K]);
                    unsafe {
                        gu(fg as i32, w.as_ptr(), sg as u32, flat.as_ptr(), card.as_ptr(), m.as_mut_ptr(), n as i32, exp);
                        dn((fd == Fmt::Q2) as i32, wd.as_ptr(), m.as_ptr(), o.as_mut_ptr(), n as i32);
                    }
                    let (mut m1, mut o1) = (vec![0f32; n * N], vec![0f32; n * K]);
                    unsafe {
                        kernel::gate_up::<false>(fg, g, u, &tables, &xs[..n], 0, &mut m1.chunks_exact_mut(N).collect::<Vec<_>>());
                        let mut s = m1.clone();
                        if fd == Fmt::Iq4Nl { kernel::swap_nl(&mut s); }
                        kernel::down::<false>(fd, d, &tables, &s.chunks_exact(N).collect::<Vec<_>>(), 0, &mut o1.chunks_exact_mut(K).collect::<Vec<_>>());
                    }
                    for t in 0..n {
                        total += 1;
                        same += (bits(&m[t * 10 * N..][..N]) == bits(&m1[t * N..][..N]) && bits(&o[t * 10 * K..][..K]) == bits(&o1[t * K..][..K])) as usize;
                    }
                    if n < 4 { continue; }
                    // Betriebsweg: Pool, ein Rundungsschritt weniger. Beide gegen FP64.
                    let mut o2 = vec![0f32; 4 * K];
                    pool.run(Model::Flash(fg, fd), &mut [Job { gate: g, up: u, down: d, x: &xs, out: &mut o2 }]);
                    let (mut r, mut q) = (Row::zero(), Row::zero());
                    for t in 0..4 {
                        let mut mid: Vec<f32> = Vec::new();
                        let rg = fg.row(K);
                        for i in 0..N {
                            unsafe { plain::decode(fg, &g[i * rg..][..rg], &steps, &mut r); plain::decode(fg, &u[i * rg..][..rg], &steps, &mut q); }
                            let v = dot64(&r, &x[t]);
                            mid.push((v / (1.0 + (-v).exp()) * dot64(&q, &x[t])) as f32);
                        }
                        if fd == Fmt::Iq4Nl { kernel::swap_nl(&mut mid); }
                        let rd = fd.row(N);
                        for i in 0..K {
                            unsafe { plain::decode(fd, &d[i * rd..][..rd], &steps, &mut r) };
                            let v = dot64(&r, &mid);
                            err[0] += v * v;
                            err[1] += (o[t * 10 * K + i] as f64 - v).powi(2);
                            err[2] += (o2[t * K + i] as f64 - v).powi(2);
                        }
                    }
                }
            }
        }
        let [n, card, cpu] = err;
        println!("{name:<28} {:>9} {:>9}  {same:>3}/{total:<4}   {:.1e}       {:.1e}", ls.len(), 6, (card / n).sqrt(), (cpu / n).sqrt());
        bad += (same != total || !(cpu / n).sqrt().le(&5e-7)) as usize;
    }
    println!("{}", if bad == 0 { "BESTANDEN" } else { "FEHLER" });
    std::process::exit((bad > 0) as i32);
}
