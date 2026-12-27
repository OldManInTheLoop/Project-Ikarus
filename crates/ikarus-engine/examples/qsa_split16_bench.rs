//! Decode-Attention von Qwen4: früherer OpenCL-Kernel, `IKARUS_QSA_DPAS` und `ik_qsa_split16`.
//! Abweichung gegen den FP32-Kernel `prefill_pool`; jede Zeile allein, im Fenster und im Stapel bitgleich. Zufallsdaten, die KV liegt
//! dabei im Cache der Karte: Das Tempo im Modell misst verify_rows. Aufruf: IKARUS_P1_QSA=1 qsa_split16_bench [erste Position...]
use ikarus_l0::Device;
use ikarus_prefill::xmx::{Pool, Xmx};
use std::{collections::BTreeSet, ffi::c_void, time::Instant};

const Q: usize = 16;
const N: usize = 280; // teilbar durch 1, 4, 5, 7, 8
const ROUNDS: usize = 4;

fn main() {
    assert!(std::env::var("IKARUS_P1_QSA").is_ok_and(|v| v == "1"), "IKARUS_P1_QSA=1 wie im Dienst");
    let first: Vec<usize> = std::env::args().skip(1).map(|a| a.parse().unwrap()).collect();
    let first = if first.is_empty() { vec![0, 1000, 1900, 28672] } else { first };
    let d = Device::open(ikarus_loader::model::B70).unwrap();
    let l = d.compute_list(true).unwrap();
    let mut x = Xmx::load_for(&d, false).unwrap();
    let most = first.iter().max().unwrap() + N;
    let mut z = 1u64;
    let mut rnd = || { z = z.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (z >> 32) as u32 };
    let qg: Vec<f32> = (0..N * Q * 512).map(|_| (rnd() as f32 / 4294967296.0 - 0.5) * 1.5).collect();
    let mut tok = vec![0u8; most * 528];
    for t in tok.chunks_mut(528) {
        for b in &mut t[..512] { *b = rnd() as u8; }
        for (i, s) in [0.08f32, 0.09, 0.07, 0.06].iter().enumerate() { t[512 + i * 4..][..4].copy_from_slice(&s.to_le_bytes()); }
    }
    let buf = |bytes: usize| d.alloc_device(bytes, 64).unwrap();
    let up = |p: *mut c_void, v: *const c_void, n: usize| { unsafe { l.copy(p, v, n, None).unwrap() }; l.sync().unwrap(); };
    let at = |p: *mut c_void, bytes: usize| p.wrapping_byte_add(bytes);
    let (dq, dt, ds, dg, dc, dout, tab) = (buf(qg.len() * 4), buf(tok.len()), buf(most * 4), buf(N * 2048), buf(N * 4), buf(N * Q * 1024), buf(N * 20));
    up(dq.ptr, qg.as_ptr().cast(), qg.len() * 4);
    up(dt.ptr, tok.as_ptr().cast(), tok.len());
    up(ds.ptr, vec![0u32; most].as_ptr().cast(), most * 4);
    let read = || { let mut o = vec![0u32; N * Q * 256]; unsafe { l.copy(o.as_mut_ptr().cast(), dout.ptr, o.len() * 4, None).unwrap() }; l.sync().unwrap(); o };
    let mut bad = 0;
    for f in first {
        let mut groups = vec![0u32; N * 512];
        let mut counts = vec![0u32; N];
        for r in 0..N {
            let full = ((f + r + 1) / 4) as u32;
            let mut set: BTreeSet<u32> = (0..full.min(if full > 512 { 0 } else { 512 })).collect();
            while set.len() < full.min(512) as usize { set.insert(rnd() % full); }
            counts[r] = set.len() as u32;
            for (o, g) in groups[r * 512..].iter_mut().zip(&set) { *o = *g; }
        }
        up(dg.ptr, groups.as_ptr().cast(), groups.len() * 4);
        up(dc.ptr, counts.as_ptr().cast(), N * 4);
        // Tabellen für den Stapel: KV, Status, Position je Zeile.
        let (h, st, fs): (Vec<u64>, Vec<u64>, Vec<u32>) = (vec![dt.ptr as u64; N], vec![ds.ptr as u64; N], (0..N).map(|r| (f + r) as u32).collect());
        up(tab.ptr, h.as_ptr().cast(), N * 8);
        up(at(tab.ptr, N * 8), st.as_ptr().cast(), N * 8);
        up(at(tab.ptr, N * 16), fs.as_ptr().cast(), N * 4);
        let pool = |r: usize| Pool { tokens: dt.ptr, status: ds.ptr, groups: at(dg.ptr, r * 2048), counts: at(dc.ptr, r * 4) };
        unsafe { x.attention_f32(&l, f as u32, N as u32, dq.ptr, dout.ptr, pool(0)).unwrap() };
        let want: Vec<f32> = read().into_iter().map(f32::from_bits).collect();
        for (name, split, dpas) in [("OpenCL", false, false), ("DPAS", false, true), ("neu", true, false)] {
            (x.split16_on, x.qsa_dpas_on) = (split, dpas);
            let mut alone: Option<Vec<u32>> = None;
            let (mut line, mut err) = (String::new(), 0f64);
            for (slots, rows) in [(false, 1usize), (false, 4), (false, 7), (true, 4), (true, 8)] {
                let mut best = f64::MAX;
                for _ in 0..ROUNDS {
                    let t = Instant::now();
                    for r in (0..N).step_by(rows) {
                        let (q, o) = (at(dq.ptr, r * Q * 2048), at(dout.ptr, r * Q * 1024));
                        unsafe {
                            if slots { x.attention_decode_split_batch(&l, rows as u32, q, o, at(tab.ptr, r * 8), at(tab.ptr, N * 16 + r * 4), pool(r).groups, pool(r).counts, at(tab.ptr, N * 8 + r * 8)).unwrap() }
                            else { x.attention_decode_split(&l, (f + r) as u32, rows as u32, q, o, pool(r)).unwrap() }
                        }
                    }
                    l.sync().unwrap();
                    best = best.min(t.elapsed().as_secs_f64() * 1e6 / (N / rows) as f64);
                }
                let o = read();
                let (mut e, mut s) = (0f64, 0f64);
                for (a, b) in o.iter().zip(&want) { e += (f32::from_bits(*a) as f64 - *b as f64).powi(2); s += (*b as f64).powi(2); }
                err = if e.is_finite() { err.max((e / s).sqrt()) } else { f64::INFINITY };
                let w = alone.get_or_insert_with(|| o.clone());
                let diff = (0..N).filter(|r| o[r * Q * 256..][..Q * 256] != w[r * Q * 256..][..Q * 256]).count();
                bad += usize::from(diff > 0 || err > 1e-3);
                line += &format!(" | {}{rows}: {best:6.1} us{}", if slots { "Stapel " } else { "" }, if diff > 0 { format!(" ({diff} Zeilen anders)") } else { String::new() });
            }
            println!("ab {f:5} {name:6} Abweichung {err:.1e}{line}");
        }
    }
    println!("{bad} Fehler");
    for p in [dq, dt, ds, dg, dc, dout, tab] { unsafe { d.free(p.ptr).unwrap() } }
    std::process::exit(i32::from(bad > 0));
}
