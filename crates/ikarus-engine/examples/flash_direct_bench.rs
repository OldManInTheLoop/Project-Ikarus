//! Dichte Produkte kurzer Prompts bei Flash-Next: `FlashGemm::direct` gegen den Weg mit entpackten Gewichten (`Xmx::product`), ein echter
//! Tensor je Form. Prüft Bitgleichheit und misst beide verschränkt. Summe unten: mal Anzahl der Tensoren gleicher Form im Modell.
//! Aufruf: flash_direct_bench <erster-shard.gguf> [Zeilen...]; WAHL=4x0,8x2 vergleicht Threads je Gruppe x 8er-Kacheln je Thread (je 0: Vorgabe).
use ikarus_l0::Device;
use ikarus_loader::Dataset;
use ikarus_prefill::{row_experts::RowExperts, xmx::{Input, Product, Xmx}};
use std::{collections::BTreeMap, ffi::c_void, fs::File, os::unix::fs::FileExt, time::Instant};
type P = *const c_void;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let ds = Dataset::open(std::path::Path::new(&args[0])).unwrap();
    let files: Vec<File> = ds.shards.iter().map(|s| File::open(&s.path).unwrap()).collect();
    let mut rows: Vec<u32> = args[1..].iter().map(|v| v.parse().unwrap()).collect();
    if rows.is_empty() { rows = vec![1, 16, 23, 32, 64, 128, 256]; }
    let groups: Vec<(u32, u32)> = std::env::var("WAHL").map_or(vec![(0, 0)], |v| v.split(',').map(|v| { let (g, t) = v.split_once('x').unwrap(); (g.parse().unwrap(), t.parse().unwrap()) }).collect());
    let most = *rows.iter().max().unwrap() as usize;
    let d = Device::open(ikarus_loader::model::B70).unwrap();
    let l = d.compute_list(true).unwrap();
    let mut xmx = Xmx::load_for(&d, true).unwrap();
    let dev = |n: usize| d.alloc_device(n, 64).unwrap().ptr as P;
    let mut stage = d.alloc_host(64 << 20, 64).unwrap();
    let mut put = |to: P, b: &[u8]| for (i, c) in b.chunks(64 << 20).enumerate() {
        stage.as_mut_slice()[..c.len()].copy_from_slice(c);
        unsafe { l.copy((to as *mut c_void).wrapping_byte_add(i * (64 << 20)), stage.ptr as P, c.len(), None).unwrap() };
        l.sync().unwrap();
    };
    let back = d.alloc_host(most * 12288 * 4, 64).unwrap();
    let get = |p: P, n: usize| -> Vec<u32> {
        unsafe { l.copy(back.ptr as *mut c_void, p, n * 4, None).unwrap() };
        l.sync().unwrap();
        back.as_slice()[..n * 4].as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
    };
    let iq = ikarus_decode::pack_iq_tables_le();
    let lut = dev(iq.len());
    put(lut, &iq);
    xmx.lut = lut;
    let re = RowExperts::load(&d, &iq).unwrap();
    xmx.flash.as_mut().unwrap().table = re.table();
    let (x, a, b) = (dev(most * 10240 * 4), dev(most * 12288 * 4), dev(most * 12288 * 4));
    // Vier Kopien der Gewichte im Wechsel: Im Modell liegen sie nie schon im L2.
    let w: Vec<P> = (0..4).map(|_| dev(48 << 20)).collect();
    let mut seed = 7u64;
    put(x, &(0..most * 10240).flat_map(|_| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (((seed >> 33) % 20001) as f32 / 10000.0 - 1.0).to_le_bytes() }).collect::<Vec<u8>>());
    // Formen der 48 Schichten außer Experten, Embedding und Kopf.
    let mut forms = BTreeMap::new();
    for t in ds.tensors().map(|t| t.info).filter(|t| t.name.starts_with("blk.") && t.name.ends_with("weight") && t.dims.len() == 2 && t.dims[0] >= 64 && t.dims[1] >= 16 && !t.name.contains("exps") && !t.name.contains("ple") && t.bytes <= 48 << 20) {
        forms.entry((format!("{:?}", t.ty), t.dims[0] as u32, t.dims[1] as u32)).or_insert((t.name.clone(), 0)).1 += 1;
    }
    let mut sum = vec![(0.0, vec![0.0; groups.len()]); rows.len()];
    let mut bad = 0;
    for ((ty, k, n), (name, count)) in forms {
        let t = ds.tensor(&name).unwrap();
        let (shard, offset, t) = (t.shard, t.file_offset, t.info);
        if !xmx.flash.as_ref().unwrap().has_direct(t.ty, 1, k, n) { println!("{ty} {k}->{n} ({count}x {name}): kein direkter Weg"); continue; }
        let mut raw = vec![0u8; t.bytes as usize];
        files[shard].read_exact_at(&mut raw, offset).unwrap();
        for &w in &w { put(w, &raw); }
        let mut line = String::new();
        for (ri, &r) in rows.iter().enumerate() {
            let mut run = |on: u32, (group, tiles): (u32, u32), out: P| {
                let f = xmx.flash.as_mut().unwrap();
                (f.direct_rows, f.direct_group, f.direct_tiles) = (on, group, tiles);
                let s = Instant::now();
                for i in 0..8 { unsafe { xmx.product(&l, r, Product { ty: t.ty, w: w[i % 4], x, out, n, k }, Input::Plain).unwrap() } }
                l.sync().unwrap();
                s.elapsed().as_secs_f64() * 1e6 / 8.0
            };
            let mut times = vec![Vec::new(); 1 + groups.len()];
            for _ in 0..7 {
                times[0].push(run(0, (4, 0), a));
                for (g, t) in groups.iter().zip(&mut times[1..]) { t.push(run(u32::MAX, *g, b)); }
            }
            let m: Vec<f64> = times.iter_mut().map(|t| { t.sort_by(f64::total_cmp); t[3] }).collect();
            let c = (r * n) as usize;
            let diff = get(a, c).iter().zip(get(b, c)).filter(|(a, b)| **a != *b).count();
            bad += diff;
            sum[ri].0 += m[0] * count as f64;
            for (s, m) in sum[ri].1.iter_mut().zip(&m[1..]) { *s += m * count as f64; }
            line += &format!(" | {r}: {:.0} -> {}{}", m[0], m[1..].iter().map(|m| format!("{m:.0}")).collect::<Vec<_>>().join("/"), if diff > 0 { format!(" UNGLEICH {diff}") } else { String::new() });
        }
        println!("{ty} {k}->{n} ({count}x){line}");
    }
    for (r, (a, b)) in rows.iter().zip(sum) { println!("{r} Zeilen, alle Schichten: {:.1} -> {} ms", a / 1e3, b.iter().map(|v| format!("{:.1}", v / 1e3)).collect::<Vec<_>>().join(" / ")); }
    println!("{}", if bad == 0 { "bitgleich" } else { "NICHT BITGLEICH" });
    std::process::exit(i32::from(bad != 0));
}
