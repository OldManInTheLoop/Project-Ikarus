//! Expertenkernel von Flash-Next für wenige Zeilen: `RowExperts` (ESIMD) gegen `Proj::experts`, echte Experten.
//! Aufruf: flash_gemv_bench <erster-shard.gguf> [Zeilen,...]. Je Zeile und Start andere Experten, damit nichts im Cache liegt.
use ikarus_engine::Proj;
use ikarus_engine::glue::Glue;
use ikarus_l0::Device;
use ikarus_loader::{Dataset, GgmlType};
use ikarus_prefill::row_experts::{OVERREAD, RowExperts};
use std::{ffi::c_void, fs::File, os::unix::fs::FileExt, time::Instant};

const N: usize = 512;
/// Starts je Messung, jeder mit anderen Experten: Das Warten am Ende hat ein Raster von mehreren Mikrosekunden.
const REP: usize = 8;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let rows: Vec<usize> = a.get(2).map_or("1,2,4", |s| s).split(',').map(|v| v.parse().unwrap()).collect();
    let ds = Dataset::open(std::path::Path::new(&a[1])).unwrap();
    let files: Vec<File> = ds.shards.iter().map(|s| File::open(&s.path).unwrap()).collect();
    let d = Device::open(ikarus_loader::model::B70).unwrap();
    let l = d.compute_list(true).unwrap();
    let (new, old, glue) = (RowExperts::load(&d, &ikarus_decode::pack_iq_tables_le()).unwrap(), Proj::load_for(&d, true).unwrap(), Glue::load_for(&d, true).unwrap());
    let t = |i: usize, p: &str| ds.tensor(&format!("blk.{i}.ffn_{p}_exps.weight")).unwrap();
    let r_max = *rows.iter().max().unwrap();
    let dev = |n: usize| d.alloc_device(n, 64).unwrap().ptr;
    let (x, route, mid, up, o1, o2, mid2) = (dev(r_max * 2560 * 4), dev(REP * r_max * 40), dev(r_max * 25600), dev(r_max * 25600), dev(r_max * 102400), dev(r_max * 102400), dev(r_max * 25600));
    let tables = ikarus_decode::pack_iq_tables_le();
    let lut = dev(tables.len());
    let mut stage = d.alloc_host(8 << 20, 64).unwrap();
    let mut put = |to: *mut c_void, b: &[u8]| for (i, c) in b.chunks(8 << 20).enumerate() {
        stage.as_mut_slice()[..c.len()].copy_from_slice(c);
        unsafe { l.copy(to.wrapping_byte_add(i * (8 << 20)), stage.ptr as *const c_void, c.len(), None).unwrap() };
        l.sync().unwrap();
    };
    put(lut, &tables);
    let mut seed = 7u64;
    let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 33) as usize };
    put(x, &(0..r_max * 2560).flat_map(|_| ((rnd() % 20001) as f32 / 10000.0 - 1.0).to_le_bytes()).collect::<Vec<u8>>());
    let mut seen = Vec::new();
    for i in 0..48 {
        let key: (GgmlType, GgmlType) = (t(i, "gate").info.ty, t(i, "down").info.ty);
        if seen.iter().any(|s: &(GgmlType, GgmlType)| s.0 == key.0) && seen.iter().any(|s| s.1 == key.1) { continue; }
        seen.push(key);
        let ts = ["gate", "up", "down"].map(|p| t(i, p));
        let len = ts.each_ref().map(|t| t.info.bytes as usize / N);
        let at = [0, len[0].next_multiple_of(64), len[0].next_multiple_of(64) + len[1].next_multiple_of(64)];
        let stride = at[2] + len[2].next_multiple_of(64);
        let mut host = vec![0u8; stride * N + OVERREAD];
        for (t, (at, len)) in ts.iter().zip(at.iter().zip(len)) {
            for e in 0..N { files[t.shard].read_exact_at(&mut host[e * stride + at..][..len], t.file_offset + (e * len) as u64).unwrap(); }
        }
        let pool = dev(host.len());
        put(pool, &host);
        for &r in &rows {
            let mut time = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            let (mut worst, mut size, mut bits) = (0f32, 0f32, 0xcbf29ce484222325u64);
            for step in 0..30 {
                // Startplätze gleichmäßig über den Pool, jede Zeile zehn verschiedene.
                let ids: Vec<u8> = (0..REP * r * 10).flat_map(|k| (((step * 97 + k * 51 + rnd() % 13) % N * stride / 64) as u32).to_le_bytes()).collect();
                put(route, &ids);
                let (p, n) = (pool as *const c_void, r as u32);
                let mut lap = |i: usize, f: &dyn Fn(*const c_void)| { let s = Instant::now(); for k in (0..REP).rev() { f(route.wrapping_byte_add(k * r * 40)); } l.sync().unwrap(); time[i].push(s.elapsed().as_secs_f64() * 1e6 / REP as f64); };
                let new_gu = |route| unsafe { new.gate_up(&l, key.0, p, [0, at[1] as u32], x, route, mid2, n).unwrap() };
                let new_dn = |route| unsafe { new.down(&l, key.1, p, at[2] as u32, mid2, route, o2, n).unwrap() };
                let old_gu = |route| {
                    old.experts(&l, key.0, p, 64, x, route, lut, mid, n, 640, 2560, false).unwrap();
                    old.experts(&l, key.0, p.wrapping_byte_add(at[1]), 64, x, route, lut, up, n, 640, 2560, false).unwrap();
                    glue.swiglu(&l, mid, up, mid, n * 10, 640).unwrap();
                };
                let old_dn = |route| old.experts(&l, key.1, p.wrapping_byte_add(at[2]), 64, mid, route, lut, o1, n, 2560, 640, true).unwrap();
                // Reihenfolge wechseln, damit keiner vom Cache des anderen lebt.
                if step % 2 == 0 { lap(0, &old_gu); lap(1, &old_dn); lap(2, &new_gu); lap(3, &new_dn); } else { lap(2, &new_gu); lap(3, &new_dn); lap(0, &old_gu); lap(1, &old_dn); }
                if step < 4 {
                    let h = d.alloc_host(r * 230400, 64).unwrap();
                    unsafe { l.copy(h.ptr as *mut c_void, o1, r * 102400, None).unwrap(); l.copy(h.ptr.wrapping_add(r * 102400) as *mut c_void, o2, r * 102400, None).unwrap();
                        l.copy(h.ptr.wrapping_add(r * 204800) as *mut c_void, mid2, r * 25600, None).unwrap() };
                    l.sync().unwrap();
                    let v: Vec<f32> = h.as_slice().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
                    let (v, m) = v.split_at(r * 51200);
                    for x in v[r * 25600..].iter().chain(m) { bits = (bits ^ x.to_bits() as u64).wrapping_mul(0x100000001b3); }
                    let (a, b) = v.split_at(r * 25600);
                    for (a, b) in a.iter().zip(b) { worst = worst.max(if b.is_finite() { (a - b).abs() } else { f32::INFINITY }); size = size.max(a.abs()); }
                    unsafe { d.free(h.ptr as *mut c_void).unwrap() };
                }
            }
            let m = time.map(|mut v| { v.sort_by(f64::total_cmp); v[v.len() / 2] });
            let gbs = |us: f64, b: usize| (r * 10 * b) as f64 / us / 1e3;
            println!("{:>8} {:>7} R={r}: gate+up {:6.1} -> {:6.1} us ({:3.0} -> {:3.0} GB/s), down {:6.1} -> {:6.1} us ({:3.0} -> {:3.0} GB/s), Abweichung {:.1e}, Bits {bits:016x}", format!("{}", key.0), format!("{}", key.1),
                m[0], m[2], gbs(m[0], len[0] + len[1]), gbs(m[2], len[0] + len[1]), m[1], m[3], gbs(m[1], len[2]), gbs(m[3], len[2]), worst / size);
        }
        unsafe { d.free(pool).unwrap() };
    }
}
