//! Q8_0 im Decode von Qwen4 (HC up, Shared Expert): heute (decode_ops.cl) gegen die Zeilenkernel, alle echten Matrizen.
//! Aufruf: qwen4_q8_bench <erster-shard.gguf>. Unter einer Minute, die Karte muss frei sein. Prüft jede Zeile gegen den Einzellauf.
use ikarus_engine::Proj;
use ikarus_l0::Device;
use ikarus_loader::Dataset;
use ikarus_prefill::row_q8::RowQ8;
use std::{ffi::c_void, fs::File, os::unix::fs::FileExt, time::Instant};
type P = *const c_void;

fn main() {
    let ds = Dataset::open(std::path::Path::new(&std::env::args().nth(1).unwrap())).unwrap();
    let files: Vec<File> = ds.shards.iter().map(|s| File::open(&s.path).unwrap()).collect();
    let d = Device::open(ikarus_loader::model::B70).unwrap();
    let l = d.compute_list(true).unwrap();
    let (new, old) = (RowQ8::load(&d).unwrap(), Proj::load_for(&d, false).unwrap());
    let dev = |n: usize| d.alloc_device(n, 64).unwrap().ptr as P;
    let put = |to: P, b: &[u8]| {
        let mut h = d.alloc_host(b.len(), 64).unwrap();
        h.as_mut_slice().copy_from_slice(b);
        unsafe { l.copy(to as *mut c_void, h.ptr as P, b.len(), None).unwrap() };
        l.sync().unwrap();
        unsafe { d.free(h.ptr as *mut c_void).unwrap() };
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
    let mut noise = |n: usize| { let p = dev(n * 4); put(p, &(0..n).flat_map(|_| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (((seed >> 33) % 20001) as f32 / 10000.0 - 1.0).to_le_bytes() }).collect::<Vec<u8>>()); p };
    let (x, xn) = (noise(8 * 8192), noise(8 * 8192));
    let load = |form: usize, names: &[&str]| -> Vec<[P; 2]> { (0..40).flat_map(|i| {
        let w: Vec<P> = names.iter().map(|n| {
            let t = ds.tensor(&format!("blk.{i}.{n}.weight")).unwrap();
            assert_eq!(t.info.ty, ikarus_loader::GgmlType::Q8_0);
            let mut b = vec![0u8; t.info.bytes as usize];
            files[t.shard].read_exact_at(&mut b, t.file_offset).unwrap();
            let w = dev(b.len());
            put(w, &b);
            w
        }).collect();
        if form == 1 { vec![[w[0], w[1]]] } else { w.into_iter().map(|p| [p, p]).collect() }
    }).collect() };
    let ws = [load(0, &["hc_attn_up", "hc_ffn_up"]), load(1, &["ffn_gate_shexp", "ffn_up_shexp"]), load(2, &["ffn_down_shexp"])];
    let (a, b) = (dev(8 * 2048 * 4), dev(8 * 2048 * 4));
    println!("ms für alle Matrizen einer Form: heute | neu, Mittel aus 9 Läufen (Median)");
    let mut sum = [[0f64; 2]; 6];
    // Eingaben je Zeile, Ausgaben je Zeile
    for (f, (name, k, n)) in [("HC up", 256usize, 2048usize), ("Shared g/u", 2048, 512), ("Shared down", 512, 2048)].into_iter().enumerate() {
        let heute = |w: &[P; 2], x: P, xn: P, o: P, r: u32| match f {
            0 => old.q8_0_hc_up_mix(&l, w[0], x, xn, o, r, 2048).unwrap(),
            1 => old.q8_0_gu_swiglu_ks(&l, w[0], w[1], x, o, r, 512, 2048, 4).unwrap(),
            _ => old.mm_split_p2(&l, ikarus_loader::GgmlType::Q8_0, w[0], x, o, r, 2048, 512, 1, true, true, true).unwrap(),
        };
        let neu = |w: &[P; 2], x: P, xn: P, o: P, r: u32| unsafe { match f {
            0 => new.hc_up(&l, w[0], x, xn, o, r),
            1 => new.gate_up(&l, w[0], w[1], x, o, r),
            _ => new.down(&l, w[0], x, o, r),
        }.unwrap() };
        let time = |g: &dyn Fn(&[P; 2])| { let mut v: Vec<f64> = (0..9).map(|_| { let s = Instant::now(); for _ in 0..4 { ws[f].iter().for_each(g); } l.sync().unwrap(); s.elapsed().as_secs_f64() * 250.0 }).collect(); v.sort_by(f64::total_cmp); v[4] };
        print!("{name:>12} x{:<3}", ws[f].len());
        for (i, r) in [1u32, 2, 3, 4, 5, 8].into_iter().enumerate() {
            let t = [time(&|w| heute(w, x, xn, a, r)), time(&|w| neu(w, x, xn, b, r))];
            for j in 0..2 { sum[i][j] += t[j]; }
            print!("  {r} Z. {:.3} | {:.3}", t[0], t[1]);
        }
        heute(&ws[f][0], x, xn, a, 8);
        let want = get(a, 8 * n);
        let single: Vec<f32> = (0..8).flat_map(|r| { neu(&ws[f][0], x.wrapping_byte_add(r * k * 4), xn.wrapping_byte_add(r * 8192 * 4), b, 1); get(b, n) }).collect();
        let (mut same, mut off) = (true, 0f32);
        let size = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        for t in 2..=8usize {
            neu(&ws[f][0], x, xn, b, t as u32);
            let got = get(b, t * n);
            same &= got.iter().zip(&single).all(|(p, q)| p.to_bits() == q.to_bits());
            if t == 8 { off = want.iter().zip(&got).fold(0f32, |m, (p, q)| m.max(if q.is_finite() { (p - q).abs() } else { f32::INFINITY })); }
        }
        print!("  Abweichung {:.1e} {}", off / size, if same { "bitgleich" } else { "ZEILEN UNGLEICH" });
        assert!(same && off / size < 1e-5, "Zeilenkernel rechnet falsch");
        println!("  ({:.0} MB)", bytes_of(&ws, f));
    }
    for (i, r) in [1, 2, 3, 4, 5, 8].iter().enumerate() { println!("{r} Zeilen zusammen: {:.3} | {:.3} ms", sum[i][0], sum[i][1]); }
}

fn bytes_of(ws: &[Vec<[P; 2]>; 3], f: usize) -> f64 { ws[f].len() as f64 * [2.228, 2.228, 1.114][f] }
