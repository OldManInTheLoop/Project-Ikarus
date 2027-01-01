//! down der Nano-Experten auf der B70 mit echten Gewichten und Zwischenwerten: heutiger Kernel gegen die Fassungen, die Nullen überspringen.
//! Aufruf: nano_down_bench MODUL DATEI. MODUL: nano.cl mit -DNANO_BENCH, DATEI aus `ikarus-cpu/checks/nano_nullen.py`.
//! Je Zahl von Paaren (Token, Experte) die Zeit einer Welle, also aller Starts dafür hintereinander, und der größte Abstand zur CPU.
use ikarus_cpu::nano::{by_columns, down, scales, up, BYTES, K, N};
use ikarus_engine::buf::Buf;
use std::{ffi::c_void, time::Instant};
type R<T> = Result<T, Box<dyn std::error::Error>>;
/// Name, Zeilen je Gruppe / 128, Untergruppen je Gruppe.
const KINDS: [(&str, usize, usize); 7] = [("nano_down_columns", 1, 32), ("columns_1_32_0", 1, 32), ("columns_1_16_1", 1, 16), ("columns_2_32_1", 2, 32), ("columns_2_16_1", 2, 16), ("columns_2_16_0", 2, 16), ("columns_3_16_1", 3, 16)];

fn main() -> R<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if !ikarus_cpu::kernel::supported() { return Err("CPU ohne AVX2".into()); }
    let (file, sc) = (std::fs::read(&a[1])?, scales());
    // Gewichte beider Ablagen hintereinander, Zwischenwerte und Soll je Paar, dazu der Experte.
    let (mut rows, mut cols, mut mid, mut want, mut of) = (Vec::new(), Vec::new(), Vec::<f32>::new(), Vec::<f32>::new(), Vec::new());
    let mut at = 0;
    while at < file.len() {
        let n = u32::from_le_bytes(file[at..at + 4].try_into()?) as usize;
        let (u, d) = (&file[at + 4..][..BYTES], &file[at + 4 + BYTES..][..BYTES]);
        let x: Vec<f32> = file[at + 4 + 2 * BYTES..][..n * K * 4].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        at += 4 + 2 * BYTES + n * K * 4;
        let (mut m, mut o) = (vec![0f32; n * N], vec![0f32; n * K]);
        // SAFETY: `supported` geprüft.
        unsafe {
            up(u, &sc, &x.chunks_exact(K).collect::<Vec<_>>(), 0, &mut m.chunks_exact_mut(N).collect::<Vec<_>>());
            down(d, &sc, &m.chunks_exact(N).collect::<Vec<_>>(), 0, &mut o.chunks_exact_mut(K).collect::<Vec<_>>());
        }
        of.extend(std::iter::repeat_n(rows.len() / BYTES, n));
        rows.extend_from_slice(d);
        let start = cols.len();
        cols.resize(start + BYTES, 0);
        by_columns(d, &mut cols[start..]);
        mid.extend(m);
        want.extend(o);
    }
    let all = of.len();
    let d = ikarus_l0::Device::open(0xe223)?;
    let m = d.module_native(&std::fs::read(&a[0])?)?;
    let l = d.compute_list(true)?;
    let split = rows.len();
    let (pool, x, y) = (Buf::new(&d, 2 * split), Buf::new(&d, all * N * 4), Buf::new(&d, all * K * 4));
    let mut stage = d.alloc_host(16 << 20, 4096)?;
    for (data, base) in [(&rows, 0), (&cols, split)] {
        for (i, c) in data.chunks(16 << 20).enumerate() {
            stage.as_mut_slice()[..c.len()].copy_from_slice(c);
            // SAFETY: Ziel liegt im Puffer, der Zwischenspeicher bleibt bis `sync` unverändert.
            unsafe { l.copy((pool.ptr() as *mut c_void).wrapping_byte_add(base + i * (16 << 20)), stage.ptr as _, c.len(), None)? };
            l.sync()?;
        }
    }
    x.put(&l, &mid);
    println!("{} Experten, {all} Paare, belegt {:.1} %", split / BYTES, 100.0 * mid.iter().filter(|v| **v != 0.0).count() as f64 / mid.len() as f64);
    let old = [m.kernel("nano_gemv_mx")?, m.kernel("nano_gemv_mx_4")?];
    // Paare `from..from + n`, die Welle läuft im Kreis durch alle.
    let rows_wave = |from: usize, n: usize| -> R<()> {
        let mut table: Vec<(usize, [u32; 4])> = Vec::new();
        for i in (0..n).map(|i| (from + i) % all) {
            match table.iter_mut().find(|t| t.0 == of[i] && t.1[3] == !0) { Some(t) => *t.1.iter_mut().find(|w| **w == !0).unwrap() = i as u32, None => table.push((of[i], [i as u32, !0, !0, !0])) }
        }
        let k = &old[table.iter().any(|t| t.1[1] != !0) as usize];
        k.group_size(64, 1, 1)?;
        for t in table.chunks(8) {
            let who = |h: usize| std::array::from_fn::<u32, 16, _>(|i| t.get(h * 4 + i / 4).map_or(!0, |t| t.1[i % 4]));
            k.ptr(0, pool.ptr())?;
            k.arg(1, std::array::from_fn::<u64, 8, _>(|i| t.get(i).map_or(0, |t| (t.0 * BYTES) as u64)))?;
            k.arg(2, who(0))?;
            k.arg(3, who(1))?;
            k.ptr(4, x.ptr())?;
            k.ptr(5, y.ptr())?;
            for (i, v) in [K, N, t.len(), 10, 1].into_iter().enumerate() { k.arg(6 + i as u32, v as u32)?; }
            l.launch(k, [(t.len() * K / 16) as u32, 1, 1])?;
        }
        Ok(())
    };
    let kernels = KINDS.iter().map(|k| Ok(m.kernel(k.0)?)).collect::<R<Vec<_>>>()?;
    let cols_wave = |kind: usize, from: usize, n: usize| -> R<()> {
        let ((_, u, g), k) = (KINDS[kind], &kernels[kind]);
        k.group_size(g as u32 * 16, 1, 1)?;
        for t in (0..n).map(|i| (from + i) % all).collect::<Vec<_>>().chunks(16) {
            k.ptr(0, pool.ptr())?;
            k.arg(1, std::array::from_fn::<u64, 16, _>(|i| t.get(i).map_or(0, |&p| (split + of[p] * BYTES) as u64)))?;
            k.arg(2, std::array::from_fn::<u32, 16, _>(|i| t.get(i).map_or(!0, |&p| p as u32)))?;
            k.ptr(3, x.ptr())?;
            k.ptr(4, y.ptr())?;
            k.local(5, g * u * 128 * 4)?;
            l.launch(k, [(t.len() * 6 / u) as u32, 1, 1])?;
        }
        Ok(())
    };
    let wave = |kind: usize, from: usize, n: usize| if kind == 0 { rows_wave(from, n) } else { cols_wave(kind - 1, from, n) };
    let name = |kind: usize| if kind == 0 { "heute" } else { KINDS[kind - 1].0 };
    for kind in 0..=KINDS.len() {
        y.put(&l, &vec![f32::NAN; all * K]);
        wave(kind, 0, all)?;
        let got: Vec<f32> = y.get(&l, all * K);
        let off = got.chunks_exact(K).zip(want.chunks_exact(K)).map(|(g, w)| {
            let (d, n) = g.iter().zip(w).fold((0f64, 0f64), |(d, n), (g, w)| (d + (*g as f64 - *w as f64).powi(2), n + (*w as f64).powi(2)));
            (d / n.max(1e-300)).sqrt()
        }).fold(0f64, |a, b| if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) });
        println!("{:<20} größter Abstand zur CPU {off:.1e}{}", name(kind), if off < 2e-6 { "" } else { "  FEHLER" });
    }
    println!("\nµs je Welle, Median aus 9 Runden zu 40 Wellen");
    print!("{:<20}", "Paare");
    for n in [3, 10, 27, 80] { print!("{n:>9}"); }
    println!();
    let mut times = vec![vec![Vec::new(); 4]; KINDS.len() + 1];
    for round in 0..10 {
        for i in 0..times.len() {
            let kind = (i + round) % times.len();
            for (j, n) in [3usize, 10, 27, 80].into_iter().enumerate() {
                l.sync()?;
                let t = Instant::now();
                for w in 0..40 { wave(kind, w * 37 % all, n)?; }
                l.sync()?;
                if round > 0 { times[kind][j].push(t.elapsed().as_secs_f64() * 1e6 / 40.0); }
            }
        }
    }
    for (kind, t) in times.iter_mut().enumerate() {
        print!("{:<20}", name(kind));
        for t in t { t.sort_by(f64::total_cmp); print!("{:>9.1}", t[t.len() / 2]); }
        println!();
    }
    Ok(())
}
