//! Produkte des Flash-Next-Prefills: `Xmx::product` und `Xmx::hc_up_mix` (ESIMD) gegen `Xmx::mm` und getrennten Mix, ein echter
//! Tensor je Form. Prüft Bitgleichheit der Produkte und die Abweichung des Mix. Aufruf: flash_gemm_bench <erster-shard.gguf> [Zeilen...]
use ikarus_l0::Device;
use ikarus_loader::Dataset;
use ikarus_prefill::xmx::{Input, Path, Product, Xmx};
use std::{ffi::c_void, fs::File, os::unix::fs::FileExt, time::Instant};

type P = *const c_void;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let ds = Dataset::open(std::path::Path::new(&args[0])).unwrap();
    let files: Vec<File> = ds.shards.iter().map(|s| File::open(&s.path).unwrap()).collect();
    let mut rows: Vec<u32> = args[1..].iter().map(|v| v.parse().unwrap()).collect();
    if rows.is_empty() { rows = vec![100, 4096]; }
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
    let get = |p: P, n: usize| -> Vec<f32> {
        let h = d.alloc_host(n * 4, 64).unwrap();
        unsafe { l.copy(h.ptr as *mut c_void, p, n * 4, None).unwrap() };
        l.sync().unwrap();
        let v = h.as_slice().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        unsafe { d.free(h.ptr as *mut c_void).unwrap() };
        v
    };
    let time = |f: &mut dyn FnMut()| { let mut v: Vec<f64> = (0..9).map(|_| { let s = Instant::now(); for _ in 0..4 { f(); } l.sync().unwrap(); s.elapsed().as_secs_f64() * 250.0 }).collect(); v.sort_by(f64::total_cmp); v[4] };
    let tables = ikarus_decode::pack_iq_tables_le();
    let lut = dev(tables.len());
    put(lut, &tables);
    xmx.lut = lut;
    let (x, a, b, w) = (dev(most * 10240 * 4), dev(most * 12288 * 4), dev(most * 12288 * 4), dev(80 << 20));
    let mut seed = 7u64;
    put(x, &(0..most * 10240).flat_map(|_| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (((seed >> 33) % 20001) as f32 / 10000.0 - 1.0).to_le_bytes() }).collect::<Vec<u8>>());
    let groups = [(1, 1), (4, 1), (1, 4), (4, 4), (8, 1), (8, 2), (8, 4), (16, 2), (4, 8)];
    let mut seen = Vec::new();
    for name in ["hc_attn_down", "hc_attn_up", "ssm_out", "attn_qkv", "attn_gate", "ffn_gate_inp", "ffn_gate_shexp", "ffn_down_shexp", "ssm_alpha", "attn_output", "attn_k"].iter().flat_map(|n| (1..4).map(move |i| format!("blk.{i}.{n}.weight"))) {
        let Some(t) = ds.tensor(&name) else { continue };
        let (shard, offset, t) = (t.shard, t.file_offset, t.info);
        let (k, n) = (t.dims[0] as u32, t.dims[1] as u32);
        if seen.contains(&(t.ty, k, n)) || std::env::var("FORM").is_ok_and(|f| !f.split(',').any(|f| f == format!("{n}x{k}"))) { continue; }
        seen.push((t.ty, k, n));
        let mut raw = vec![0u8; t.bytes as usize];
        files[shard].read_exact_at(&mut raw, offset).unwrap();
        put(w, &raw);
        for &r in &rows {
            let p = |out: P| Product { ty: t.ty, w, x, out, n, k };
            // Der alte Weg rechnet höchstens 4096 Zeilen je Start.
            let old = time(&mut || for at in (0..r).step_by(4096) {
                let q = Product { x: x.wrapping_byte_add((at * k) as usize * 4), out: a.wrapping_byte_add(at as usize * n as usize * 4), ..p(a) };
                unsafe { xmx.mm(&l, Path::F16, (r - at).min(4096), q).unwrap() }
            });
            let mut line = String::new();
            for v in if std::env::var_os("GRUPPEN").is_some() { &groups[..] } else { &groups[3..4] } {
                xmx.flash.as_mut().unwrap().group = *v;
                line += &format!(" {}x{} {:.2}", v.0, v.1, time(&mut || unsafe { xmx.product(&l, r, p(b), Input::Plain).unwrap() }));
            }
            xmx.flash.as_mut().unwrap().group = (4, 4);
            xmx.flash.as_mut().unwrap().block = (usize::MAX, usize::MAX);
            if let Ok(v) = std::env::var("BLOCK") {
                // Blockgrößen in KB, drei Runden verschränkt.
                let v: Vec<usize> = v.split(',').map(|v| v.parse().unwrap()).collect();
                let mut t = vec![Vec::new(); v.len()];
                for _ in 0..3 { for (kb, t) in v.iter().zip(&mut t) {
                    xmx.flash.as_mut().unwrap().block = if *kb == 0 { (usize::MAX, usize::MAX) } else { (kb << 10, kb << 10) };
                    t.push(time(&mut || unsafe { xmx.product(&l, r, p(b), Input::Plain).unwrap() }));
                } }
                for (b, t) in v.iter().zip(t) { line += &format!("\n    {b:6} KB: {}", t.iter().map(|t| format!("{t:.2}")).collect::<Vec<_>>().join(" ")); }
            }
            let up = time(&mut || unsafe { xmx.unpack(&l, &p(b)).unwrap() });
            let pr = r.min((80 << 20) / (k * 2) & !127);
            let pk = time(&mut || unsafe { xmx.pack_rows(&l, x, pr, k).unwrap(); });
            line += &format!("; entpacken {up:.2}, packen {pk:.2};");
            let c = (r * n) as usize;
            let (va, vb) = (get(a, c), get(b, c));
            let bad = va.iter().zip(&vb).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            println!("{:?} {n}x{k} {r} Zeilen: alt {old:.2} ms, neu{line}, ungleich {bad}, Betrag {:.2}", t.ty, va.iter().map(|v| v.abs()).sum::<f32>() / c as f32);
        }
    }
}
