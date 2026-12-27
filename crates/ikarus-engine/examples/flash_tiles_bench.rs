//! Expertenkacheln des Flash-Next-Prefills: `esimd_tiles.cpp` gegen `flash_experts.cl`, 64 echte Experten je
//! Formatpaar. Aufruf: flash_tiles_bench <erster-shard.gguf> [Zeilen je Experte...]
use ikarus_l0::Device;
use ikarus_loader::Dataset;
use ikarus_prefill::{row_experts::{OVERREAD, RowExperts}, xmx::Xmx};
use std::{ffi::c_void, fs::File, os::unix::fs::FileExt, time::Instant};

type P = *const c_void;
const N: usize = 64;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let ds = Dataset::open(std::path::Path::new(&args[0])).unwrap();
    let files: Vec<File> = ds.shards.iter().map(|s| File::open(&s.path).unwrap()).collect();
    let mut sizes: Vec<usize> = args[1..].iter().map(|v| v.parse().unwrap()).collect();
    if sizes.is_empty() { sizes = vec![3, 20, 64, 100, 128, 200, 256]; }
    let d = Device::open(ikarus_loader::model::B70).unwrap();
    let l = d.compute_list(true).unwrap();
    let mut xmx = Xmx::load_for(&d, true).unwrap();
    let dev = |n: usize| d.alloc_device(n, 64).unwrap().ptr as P;
    let mut stage = d.alloc_host(512 << 20, 64).unwrap();
    let mut put = |to: P, b: &[u8]| {
        stage.as_mut_slice()[..b.len()].copy_from_slice(b);
        unsafe { l.copy(to as *mut c_void, stage.ptr as P, b.len(), None).unwrap() };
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
    let time = |f: &mut dyn FnMut()| { let mut v: Vec<f64> = (0..7).map(|_| { let s = Instant::now(); for _ in 0..3 { f(); } l.sync().unwrap(); s.elapsed().as_secs_f64() * 1e3 / 3.0 }).collect(); v.sort_by(f64::total_cmp); v[3] };
    let tables = ikarus_decode::pack_iq_tables_le();
    let lut = dev(tables.len());
    put(lut, &tables);
    xmx.lut = lut;
    let rows = RowExperts::load(&d, &tables).unwrap();
    xmx.flash.as_mut().unwrap().table = rows.table();
    let most = sizes.iter().max().unwrap() * N;
    let (x, b) = (dev(most * 2560 * 4), dev(most * 2560 * 4));
    let mut seed = 7u64;
    put(x, &(0..most * 2560).flat_map(|_| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (((seed >> 33) % 20001) as f32 / 10000.0 - 1.0).to_le_bytes() }).collect::<Vec<u8>>());
    let xh = dev(most * 2560 * 2);
    ikarus_engine::glue::Glue::load_for(&d, true).unwrap().f32_to_f16(&l, x, xh, (most * 2560) as u32).unwrap();
    let mut seen = Vec::new();
    for i in 0..48 {
        let t: Vec<_> = ["gate", "up", "down"].iter().map(|p| ds.tensor(&format!("blk.{i}.ffn_{p}_exps.weight")).unwrap()).collect();
        let ty = (t[0].info.ty, t[2].info.ty);
        if seen.contains(&ty) { continue; }
        seen.push(ty);
        let e: Vec<usize> = t.iter().map(|t| t.info.bytes as usize / 512).collect();
        let at = [0, e[0].next_multiple_of(64), (e[0].next_multiple_of(64) + e[1]).next_multiple_of(64)];
        let bytes = (at[2] + e[2]).next_multiple_of(64);
        let mut raw = vec![0u8; bytes * N + OVERREAD];
        for k in 0..N { for p in 0..3 { files[t[p].shard].read_exact_at(&mut raw[k * bytes + at[p]..][..e[p]], t[p].file_offset + (k * 7 * e[p]) as u64).unwrap(); } }
        let mem = dev(raw.len());
        put(mem, &raw);
        for &r in &sizes {
            // Kacheln zu höchstens `most` Zeilen; Rang 0 jeder zehnten Ausgabe: Zeile = Eintrag / 10.
            let lists = |most: usize| {
                let (mut tiles, mut slot) = (Vec::<u32>::new(), Vec::<u32>::new());
                for k in 0..N { for from in (0..r).step_by(most) {
                    let c = most.min(r - from);
                    tiles.extend([(k * bytes / 64) as u32, (slot.len() / 8) as u32, c as u32, 0]);
                    slot.extend((k * r + from..k * r + from + c).map(|v| v as u32));
                    slot.resize(slot.len().next_multiple_of(8), u32::MAX);
                } }
                let le = |v: &[u32]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
                ((dev(tiles.len() * 4), le(&tiles), tiles.len() as u32 / 4), (dev(slot.len() * 4), le(&slot), slot.len() as u32 / 8))
            };
            let w = at.map(|p| mem.wrapping_byte_add(p));
            let c = N * r * 2560;
            let mut line = format!("{:?}/{:?} {r:3} Zeilen, ns je Zeile:", ty.0, ty.1);
            let mut base: Vec<f32> = Vec::new();
            for neu in [false, true] {
                let (t, s) = lists(if neu { 128 } else { 256 });
                put(t.0, &t.1);
                put(s.0, &s.1);
                let ms = time(&mut || unsafe {
                    if neu { xmx.flash_tiles(&l, ty, w, xh, b, (t.0, t.2), (s.0, s.2), (2560, 640), false) } else { xmx.moe_tiles(&l, ty, w, x, b, (t.0, t.2), (s.0, s.2), (2560, 640)) }.unwrap()
                });
                let v = get(b, c);
                if !neu { base = v; line += &format!(" OpenCL {:.1}", ms * 1e6 / (N * r) as f64); }
                else {
                    let e = base.iter().zip(&v).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() / base.iter().map(|a| (*a as f64).powi(2)).sum::<f64>();
                    line += &format!(" | ESIMD {:.1}, rel. Abweichung {:.1e}", ms * 1e6 / (N * r) as f64, e.sqrt()); }
                unsafe { d.free(t.0 as *mut c_void).unwrap(); d.free(s.0 as *mut c_void).unwrap(); }
            }
            println!("{line}");
        }
        unsafe { d.free(mem as *mut c_void).unwrap() };
    }
}
