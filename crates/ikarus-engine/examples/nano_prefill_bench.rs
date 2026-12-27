//! Prefill-Kernel von Nano (`esimd_nano.cpp`) einzeln auf Zufallswerten: nano_prefill_bench MODUL
//! Je Zeile: Kernel, Zeilen je Experte, Zeit, Anteil am FP16-Durchsatz der XMX-Einheiten (92 TMAC/s) oder Zeit je Zeile.
use ikarus_engine::buf::Buf;
use std::ffi::c_void;
type R<T> = Result<T, Box<dyn std::error::Error>>;

fn main() -> R<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let d = ikarus_l0::Device::open(0xe223)?;
    let m = d.module_native(&std::fs::read(&a[0])?)?;
    let l = d.compute_list(true)?;
    const EXPERTS: usize = 512;
    const ONE: usize = 4096 * 408 + 768 * 2176;
    let part = 64 << 20;
    let mut h = d.alloc_host(part, 4096)?;
    let mut s = 1u64;
    for b in h.as_mut_slice() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; *b = (s >> 20) as u8 % 24 + 98; }
    let fill = |b: &Buf, n: usize| -> R<()> { for at in (0..n).step_by(part) { unsafe { l.copy((b.ptr() as *mut c_void).wrapping_byte_add(at), h.ptr as _, part.min(n - at), None)? }; } Ok(l.sync()?) };
    let pool = Buf::new(&d, EXPERTS * ONE);
    fill(&pool, EXPERTS * ONE)?;
    let kernel = |n: &str| m.kernel(&format!("_ZTS{}{n}", n.len()));
    let (up, down, dp) = (kernel("ik_nano_up")?, kernel("ik_nano_down")?, kernel("ik_nano_dp")?);
    // Reihenfolge der Zeiten: bester von fünf Läufen zu je vier Starts.
    let time = |f: &dyn Fn() -> R<()>| -> R<f64> {
        let mut best = f64::MAX;
        for _ in 0..5 { let t = std::time::Instant::now(); for _ in 0..4 { f()?; } l.sync()?; best = best.min(t.elapsed().as_secs_f64() * 250.0); }
        Ok(best)
    };
    for rows in [8usize, 24, 40, 64, 320] {
        let (x, mid, eo) = (Buf::new(&d, EXPERTS * rows * 1536), Buf::new(&d, EXPERTS * rows * 8192), Buf::new(&d, EXPERTS * rows * 3072));
        fill(&x, EXPERTS * rows * 1536)?;
        fill(&mid, EXPERTS * rows * 8192)?;
        let tiles: Vec<[u32; 4]> = (0..EXPERTS).flat_map(|e| (0..rows.div_ceil(64)).map(move |t| [(e * ONE / 64) as u32, (e * rows / 8 + t * 8) as u32, (rows - t * 64).min(64) as u32, 0])).collect();
        let slot: Vec<u32> = (0..(EXPERTS * rows) as u32).collect();
        let (t, sl) = (Buf::new(&d, tiles.len() * 16), Buf::new(&d, slot.len() * 4));
        t.put(&l, tiles.as_flattened());
        sl.put(&l, &slot);
        for (name, k, a, o, n) in [("up", &up, &x, &mid, 128u32), ("down", &down, &mid, &eo, 24)] {
            for (i, p) in [a, &pool, &t, &sl, o].iter().enumerate() { k.ptr(i as u32, p.ptr())?; }
            if name == "down" { k.arg(5, 4096u32 * 408)?; }
            let w = if n == 24 { 24 } else { 32 };
            k.group_size(w, 1, 1)?;
            let ms = time(&|| Ok(l.launch(k, [n / w, tiles.len() as u32, 1])?))?;
            println!("{name:>5} {rows:4} Zeilen: {ms:7.3} ms, {:4.1} % XMX, Gewichte {:4.0} GB/s", (EXPERTS * rows * 768 * 4096) as f64 / 92e12 / ms * 1e5, (EXPERTS * ONE / 2) as f64 / ms / 1e6);
        }
    }
    let rows = 2048usize;
    let (st, co, pr, out) = (Buf::new(&d, 24 * 64 * 128 * 4), Buf::new(&d, rows * 16896 * 4), Buf::new(&d, rows * 18528 * 4), Buf::new(&d, rows * 1536 * 4));
    co.put(&l, &vec![0.01f32; rows * 16896]);
    pr.put(&l, &vec![0.1f32; rows * 18528]);
    let c = Buf::new(&d, 4096);
    for (i, p) in [&st, &co, &pr, &c, &c, &out].iter().enumerate() { dp.ptr(i as u32, p.ptr())?; }
    dp.arg(6, rows as u32)?;
    dp.group_size(16, 1, 1)?;
    let ms = time(&|| Ok(l.launch(&dp, [24, 1, 1])?))?;
    println!("   dp {rows:4} Zeilen: {ms:7.3} ms, {:.0} ns je Zeile", ms * 1e6 / rows as f64);
    // Attention: 64 Zeilen ab `pos`, KV und Eingaben zufällig.
    const M: usize = 64;
    let mut z = 7u64;
    let mut rnd = || { z ^= z << 13; z ^= z >> 7; z ^= z << 17; z >> 11 };
    let span = 16384usize;
    let (ks, vs) = (Buf::new(&d, span * 1024), Buf::new(&d, span * 1024));
    let q: Vec<f32> = (0..M * 4752).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
    pr.put(&l, &q);
    let sel = Buf::new(&d, M * 2048 * 4);
    let new = Buf::new(&d, M * 8192);
    for (kind, name) in ["ik_nano_attn_i4", "ik_nano_attn_f32"].into_iter().enumerate() {
        for b in [&ks, &vs] {
            if kind == 0 {
                let v: Vec<u32> = (0..span / 16 * 528).map(|i| if i % 528 < 512 { rnd() as u32 } else { (0.01 + (rnd() % 100) as f32 / 1000.0).to_bits() }).collect();
                b.put(&l, &v);
            } else {
                let v: Vec<f32> = (0..span * 256).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
                b.put(&l, &v);
            }
        }
        for pos in [0usize, 5, 1000, 2000, 9000] {
            // Je Zeile 2048 aufsteigende Positionen, wo mehr da sind.
            let mut ids = Vec::with_capacity(M * 2048);
            for r in 0..M { let n = (pos + r + 1).max(2048); ids.extend((0..2048u64).map(|i| ((i * n as u64 + rnd() % (n as u64 / 2048).max(1)) / 2048) as u32)); }
            sel.put(&l, &ids);
            let k = kernel(name)?;
            for (i, p) in [&pr, &ks, &vs, &sel, &new].iter().enumerate() { k.ptr(i as u32, p.ptr())?; }
            k.arg(5, pos as u32)?;
            k.arg(6, 0u32)?;
            k.group_size(32, 1, 1)?;
            let fast = time(&|| Ok(l.launch(&k, [1, M as u32, 1])?))?;
            print!("{name:>16} ab {pos:4}: {:6.1} us je Zeile", fast * 1e3 / M as f64);
            println!();
        }
    }
    Ok(())
}
