//! Dichte Kernel von Qwen4 im Decode: heute (P2, planares Q6_K) gegen die Zeilenkernel von Flash Next, je Form alle echten Matrizen.
//! Aufruf: qwen4_dense_bench <erster-shard.gguf>. Rund eine Minute, die Karte muss frei sein. Prüft auch jede Zeile gegen den Einzellauf.
use ikarus_engine::Proj;
use ikarus_l0::Device;
use ikarus_loader::{Dataset, GgmlType as Ty};
use ikarus_prefill::row_dense::{OVERREAD, RowDense};
use std::{collections::BTreeMap, ffi::c_void, fs::File, os::unix::fs::FileExt, time::Instant};
type P = *const c_void;

fn main() {
    let ds = Dataset::open(std::path::Path::new(&std::env::args().nth(1).unwrap())).unwrap();
    let files: Vec<File> = ds.shards.iter().map(|s| File::open(&s.path).unwrap()).collect();
    let d = Device::open(ikarus_loader::model::B70).unwrap();
    let l = d.compute_list(true).unwrap();
    let (new, old) = (RowDense::load(&d).unwrap(), Proj::load_for(&d, false).unwrap());
    let dev = |n: usize| d.alloc_device(n, 64).unwrap().ptr;
    let mut stage = d.alloc_host(8 << 20, 64).unwrap();
    let mut put = |to: *mut c_void, b: &[u8]| for (i, c) in b.chunks(8 << 20).enumerate() {
        stage.as_mut_slice()[..c.len()].copy_from_slice(c);
        unsafe { l.copy(to.wrapping_byte_add(i * (8 << 20)), stage.ptr as P, c.len(), None).unwrap() };
        l.sync().unwrap();
    };
    let get = |p: P, n: usize| -> Vec<f32> {
        let h = d.alloc_host(n * 4, 64).unwrap();
        unsafe { l.copy(h.ptr as *mut c_void, p, n * 4, None).unwrap() };
        l.sync().unwrap();
        let v = h.as_slice().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        unsafe { d.free(h.ptr as *mut c_void).unwrap() };
        v
    };
    let mut seed = 7u64;
    let x = dev(8 * 8192 * 4);
    put(x, &(0..8 * 8192).flat_map(|_| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (((seed >> 33) % 20001) as f32 / 10000.0 - 1.0).to_le_bytes() }).collect::<Vec<u8>>());
    let mut names = vec!["output.weight".to_string()];
    for i in 0..40 { for n in ["attn_qkv_gate", "attn_q", "attn_k", "attn_v", "attn_output", "ssm_out"] { names.push(format!("blk.{i}.{n}.weight")); } }
    // (Typ, n, k) -> Gewichte heute (Q6_K planar), Gewichte neu
    let mut forms: BTreeMap<(String, u32, u32), (Ty, usize, Vec<(P, P)>)> = BTreeMap::new();
    for name in names {
        let Some(t) = ds.tensor(&name) else { continue };
        let (ty, n, k, bytes) = (t.info.ty, t.info.dims[1] as u32, t.info.dims[0] as u32, t.info.bytes as usize);
        if !RowDense::supports(ty, n, k) { continue; }
        let mut b = vec![0u8; bytes];
        files[t.shard].read_exact_at(&mut b, t.file_offset).unwrap();
        let w = dev(bytes + OVERREAD);
        put(w, &b);
        let o = if ty == Ty::Q6K { let p = dev(bytes); old.q6_k_to_planar(&l, w, p, n, k).unwrap(); l.sync().unwrap(); p } else { w };
        let e = forms.entry((format!("{ty}"), n, k)).or_insert((ty, 0, Vec::new()));
        e.1 += bytes;
        e.2.push((o as P, w as P));
    }
    println!("ms für alle Matrizen einer Form, heute -> neu, Mittel aus 9 Läufen (Median)");
    let mut sum = [[0f64; 2]; 4];
    for ((name, n, k), (ty, bytes, ws)) in &forms {
        let (ty, n, k) = (*ty, *n, *k);
        let (a, b) = (dev(8 * n as usize * 4), dev(8 * n as usize * 4));
        // Wie `mm_any`: K nur teilen, wenn sonst zu wenige Arbeitsgruppen laufen.
        let split = if n.div_ceil(8) < 256 { 256 / n.div_ceil(8) } else { 1 };
        let heute = |w: P, x: P, o: *mut c_void, r: u32| if ty == Ty::Q6K { old.q6_k_planar_gemv(&l, w, x, o, r, n, k).unwrap() }
            else if split > 1 && ty == Ty::BF16 { old.mm_ks(&l, ty, w, x, o, r, n, k, split).unwrap() }
            else { old.mm_split_p2(&l, ty, w, x, o, r, n, k, 1, true, true, true).unwrap() };
        let neu = |w: P, x: P, o: *mut c_void, r: u32| { unsafe { new.mm(&l, ty, w, x, o, std::ptr::null(), r, n, k).unwrap() }; };
        // Kleine Formen mehrmals, damit das Warten am Ende nicht zählt.
        let rep = (400usize << 20).div_ceil(*bytes).min(40);
        let time = |f: &dyn Fn(&(P, P))| { let mut v: Vec<f64> = (0..9).map(|_| { let s = Instant::now(); for _ in 0..rep { ws.iter().for_each(f); } l.sync().unwrap(); s.elapsed().as_secs_f64() * 1e3 / rep as f64 }).collect(); v.sort_by(f64::total_cmp); v[4] };
        print!("{name:>7} {k:>5} -> {n:<6} x{:<3}", ws.len());
        for (i, r) in [1u32, 4, 5, 8].into_iter().enumerate() {
            // Abwechselnd, damit Takt und Wärme beide gleich treffen.
            let t = [time(&|w| heute(w.0, x, a, r)), time(&|w| neu(w.1, x, b, r))];
            for j in 0..2 { sum[i][j] += t[j]; }
            print!("  {r} Z. {:6.3} -> {:6.3} ({:3.0} GB/s)", t[0], t[1], *bytes as f64 / t[1] / 1e6);
        }
        heute(ws[0].0, x, a, 8);
        neu(ws[0].1, x, b, 8);
        let (want, got) = (get(a, 8 * n as usize), get(b, 8 * n as usize));
        let mut same = true;
        for r in 0..8 {
            neu(ws[0].1, x.wrapping_byte_add(r * k as usize * 4), b, 1);
            same &= get(b, n as usize).iter().zip(&got[r * n as usize..]).all(|(p, q)| p.to_bits() == q.to_bits());
        }
        let size = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let off = want.iter().zip(&got).fold(0f32, |m, (p, q)| m.max(if q.is_finite() { (p - q).abs() } else { f32::INFINITY }));
        println!("  Abweichung {:.1e} {}", off / size, if same { "Zeilen bitgleich" } else { "ZEILEN UNGLEICH" });
        assert!(same && off / size < 1e-5, "Zeilenkernel rechnet falsch");
        unsafe { d.free(a).unwrap(); d.free(b).unwrap() };
    }
    for (i, r) in [1, 4, 5, 8].iter().enumerate() { println!("{r} Zeilen zusammen: {:.3} -> {:.3} ms", sum[i][0], sum[i][1]); }
}
