//! Dichte Zeilenkernel von Flash-Next: `RowDense` (ESIMD) gegen `Proj::mm`, ein echter Tensor je Typ und Form.
//! Aufruf: flash_dense_bench <erster-shard.gguf>. Prüft auch, dass eine Zeile allein bitgleich rechnet wie im Block
//! aus 2 bis 8 Zeilen, und vergleicht acht Zeilen in einem Start mit zwei Starts zu vier Zeilen.
use ikarus_engine::Proj;
use ikarus_l0::Device;
use ikarus_loader::{Dataset, GgmlType};
use ikarus_prefill::row_dense::{OVERREAD, RowDense};
use std::{ffi::c_void, fs::File, os::unix::fs::FileExt, time::Instant};

/// Starts je Messung: Das Warten am Ende hat ein Raster von mehreren Mikrosekunden.
const REP: usize = 8;

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let ds = Dataset::open(std::path::Path::new(&path)).unwrap();
    let files: Vec<File> = ds.shards.iter().map(|s| File::open(&s.path).unwrap()).collect();
    let d = Device::open(ikarus_loader::model::B70).unwrap();
    let l = d.compute_list(true).unwrap();
    let (mut new, mut old) = (RowDense::load(&d).unwrap(), Proj::load_for(&d, true).unwrap());
    const T: usize = 8;
    let dev = |n: usize| d.alloc_device(n, 64).unwrap().ptr;
    let mut stage = d.alloc_host(8 << 20, 64).unwrap();
    let mut put = |to: *mut c_void, b: &[u8]| for (i, c) in b.chunks(8 << 20).enumerate() {
        stage.as_mut_slice()[..c.len()].copy_from_slice(c);
        unsafe { l.copy(to.wrapping_byte_add(i * (8 << 20)), stage.ptr as *const c_void, c.len(), None).unwrap() };
        l.sync().unwrap();
    };
    let get = |p: *const c_void, n: usize| -> Vec<f32> {
        let h = d.alloc_host(n * 4, 64).unwrap();
        unsafe { l.copy(h.ptr as *mut c_void, p, n * 4, None).unwrap() };
        l.sync().unwrap();
        let v = h.as_slice().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        unsafe { d.free(h.ptr as *mut c_void).unwrap() };
        v
    };
    let tables = ikarus_decode::pack_iq_tables_le();
    let lut = dev(tables.len());
    put(lut, &tables);
    old.lut = lut;
    let x = dev(T * 10240 * 4);
    let mut seed = 7u64;
    put(x, &(0..T * 10240).flat_map(|_| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (((seed >> 33) % 20001) as f32 / 10000.0 - 1.0).to_le_bytes() }).collect::<Vec<u8>>());
    // Router gegen den OpenCL-Kernel, mit Gleichständen in den Logits.
    let glue = ikarus_engine::glue::Glue::load_for(&d, true).unwrap();
    let logits = dev(T * 512 * 4);
    put(logits, &(0..T * 512).flat_map(|i| (((i * 7919 + i / 512 * 31) % 97) as f32 / 8.0).to_le_bytes()).collect::<Vec<u8>>());
    let (ra, rb) = (dev(T * 21 * 4), dev(T * 21 * 4));
    for r in [1u32, 3, 4, 8] {
        let p = |b: *mut c_void, i: usize| b.wrapping_byte_add(i * T * 4) as *const c_void;
        let time = |f: &dyn Fn()| { let mut v: Vec<f64> = (0..24).map(|_| { let s = Instant::now(); for _ in 0..REP { f(); } l.sync().unwrap(); s.elapsed().as_secs_f64() * 1e6 / REP as f64 }).collect(); v.sort_by(f64::total_cmp); v[12] };
        let t = [
            time(&|| glue.router_top8(&l, logits, x, x, p(ra, 0), p(ra, 10), p(ra, 20), r, 2560).unwrap()),
            time(&|| unsafe { new.route(&l, logits, x, x, p(rb, 0), p(rb, 10), p(rb, 20), r).unwrap() })];
        let (n, off) = (r as usize, |v: Vec<f32>, w: Vec<f32>| v.iter().zip(&w).map(|(a, b)| if b.is_finite() { (a - b).abs() / a.abs().max(1e-3) } else { f32::INFINITY }).fold(0f32, f32::max));
        let bits = |b| get(b, n * 10).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(p(ra, 0)), bits(p(rb, 0)), "Router-IDs");
        println!("{r} Zeilen: Router {:.1} -> {:.1} us, IDs gleich, Gewichte {:.1e}, Shared {:.1e}", t[0], t[1],
            off(get(p(ra, 10), n * 10), get(p(rb, 10), n * 10)), off(get(p(ra, 20), n), get(p(rb, 20), n)));
    }
    let mut names = Vec::new();
    for i in 0..48 { for n in ["attn_qkv", "attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ssm_out", "ffn_gate_inp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "hc_attn_down", "hc_attn_up"] { names.push(format!("blk.{i}.{n}.weight")); } }
    names.push("output.weight".into());
    let mut seen: Vec<(GgmlType, u32, u32)> = Vec::new();
    for name in names {
        let Some(t) = ds.tensor(&name) else { continue };
        let key = (t.info.ty, t.info.dims[1] as u32, t.info.dims[0] as u32);
        let (ty, n, k) = key;
        if seen.contains(&key) || !RowDense::supports(ty, n, k) { continue; }
        seen.push(key);
        let bytes = t.info.bytes as usize;
        // Mehrere Kopien, damit nichts im Cache liegt.
        let copies = (512usize << 20).div_ceil(bytes).clamp(1, 64);
        let stride = (bytes + OVERREAD).next_multiple_of(64);
        let mut b = vec![0u8; bytes];
        files[t.shard].read_exact_at(&mut b, t.file_offset).unwrap();
        let w = dev(stride * copies);
        for c in 0..copies { put(w.wrapping_byte_add(c * stride), &b); }
        let (o, p) = (dev(T * n as usize * 4), dev(T * n as usize * 4));
        let at = |c: usize| w.wrapping_byte_add(c % copies * stride) as *const c_void;
        let run = |f: &dyn Fn(usize)| { let mut v: Vec<f64> = (0..24).map(|c| { let s = Instant::now(); for i in 0..REP { f(c * REP + i); } l.sync().unwrap(); s.elapsed().as_secs_f64() * 1e6 / REP as f64 }).collect(); v.sort_by(f64::total_cmp); v[12] };
        let a = |r: u32| run(&|c| old.mm(&l, ty, at(c), x, o, r, n, k).unwrap());
        let z = |r: u32| run(&|c| unsafe { new.mm(&l, ty, at(c), x, p, lut, r, n, k).map(|_| ()).unwrap() });
        let (a1, a3, z1, z3, z8) = (a(1), a(3), z(1), z(3), z(8));
        // Dieselben acht Zeilen in zwei Starts zu vier.
        new.limit(4);
        let z44 = run(&|c| unsafe { new.mm(&l, ty, at(c), x, p, lut, 8, n, k).map(|_| ()).unwrap() });
        new.limit(8);
        old.mm(&l, ty, at(0), x, o, T as u32, n, k).unwrap();
        unsafe { new.mm(&l, ty, at(0), x, p, lut, T as u32, n, k).unwrap() };
        let (want, got) = (get(o, T * n as usize), get(p, T * n as usize));
        let mut equal = true;
        for r in 0..T {
            unsafe { new.mm(&l, ty, at(0), x.wrapping_byte_add(r * k as usize * 4), p, lut, 1, n, k).unwrap() };
            equal &= get(p, n as usize).iter().zip(&got[r * n as usize..]).all(|(a, b)| a.to_bits() == b.to_bits());
        }
        // Jede Blockgröße, denn 2 bis 8 Zeilen sind eigene Kernel.
        for r in 2..T {
            unsafe { new.mm(&l, ty, at(0), x, p, lut, r as u32, n, k).unwrap() };
            equal &= get(p, r * n as usize).iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits());
        }
        let size = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let worst = want.iter().zip(&got).fold(0f32, |m, (a, b)| m.max(if b.is_finite() { (a - b).abs() } else { f32::INFINITY }));
        println!("{ty:>7} {k:>5} -> {n:<6} 1 Zeile {a1:6.1} -> {z1:6.1} us, 3 Zeilen {a3:6.1} -> {z3:6.1} us ({:3.0} GB/s), 8 Zeilen 2x4 {z44:6.1} -> {z8:6.1} us, Abweichung {:.1e}, {}", bytes as f64 / z3 / 1e3, worst / size, if equal { "bitgleich" } else { "NICHT BITGLEICH" });
        for q in [w, o, p] { unsafe { d.free(q).unwrap() }; }
    }
}
