//! Nullen in down überspringen: Genauigkeit und Tempo an echten Eingaben. Aufruf: nano_nullen DATEI [Threads [AUSGABE]]
//! AUSGABE: je Experte down spaltenweise, zum Abgleich mit den Prüfungen der Kartenkernel.
//! DATEI aus `checks/nano_nullen.py`.
use ikarus_cpu::nano::{by_columns, down, down_columns, scales, up, BYTES, K, N};
use std::{hint::black_box, time::Instant};

struct Expert { down: Vec<u8>, columns: Vec<u8>, mid: Vec<Vec<f32>> }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let threads: usize = a.get(2).map_or(1, |v| v.parse().unwrap());
    assert!(ikarus_cpu::kernel::supported());
    let (file, sc) = (std::fs::read(&a[1]).unwrap(), scales());
    let (mut at, mut all) = (0, Vec::new());
    while at < file.len() {
        let rows = u32::from_le_bytes(file[at..at + 4].try_into().unwrap()) as usize;
        at += 4;
        let (u, d) = (&file[at..at + BYTES], &file[at + BYTES..at + 2 * BYTES]);
        at += 2 * BYTES;
        let x: Vec<f32> = file[at..at + rows * K * 4].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        at += rows * K * 4;
        let mut mid = vec![vec![0f32; N]; rows];
        unsafe { up(u, &sc, &x.chunks_exact(K).collect::<Vec<_>>(), 0, &mut mid.iter_mut().map(|m| &mut m[..]).collect::<Vec<_>>()) };
        all.push(Expert { down: d.to_vec(), columns: { let mut c = vec![0; BYTES]; by_columns(d, &mut c); c }, mid });
    }
    if let Some(p) = a.get(3) { std::fs::write(p, all.iter().flat_map(|e| &e.columns).copied().collect::<Vec<u8>>()).unwrap(); }
    let used: usize = all.iter().flat_map(|e| &e.mid).flatten().filter(|v| **v != 0.0).count();
    let tokens: usize = all.iter().map(|e| e.mid.len()).sum();
    println!("{} Experten, {tokens} Paare aus Token und Experte, belegt {:.1} %", all.len(), 100.0 * used as f64 / (tokens * N) as f64);
    let calc = |e: &Expert, columns: bool| {
        let mid: Vec<&[f32]> = e.mid.iter().map(|m| &m[..]).collect();
        let mut out = vec![0f32; mid.len() * K];
        let mut o: Vec<&mut [f32]> = out.chunks_exact_mut(K).collect();
        unsafe { if columns { down_columns(&e.columns, &sc, &mid, 0, &mut o) } else { down(&e.down, &sc, &mid, 0, &mut o) } }
        out
    };
    let mut worst = 0f64;
    for e in &all {
        for (x, y) in calc(e, false).chunks_exact(K).zip(calc(e, true).chunks_exact(K)) {
            let (d, n) = x.iter().zip(y).fold((0f64, 0f64), |(d, n), (x, y)| (d + (*x as f64 - *y as f64).powi(2), n + (*x as f64).powi(2)));
            worst = worst.max((d / n.max(1e-300)).sqrt());
        }
    }
    println!("größter relativer Abstand je Paar: {worst:.1e}");
    let mut time = [Vec::new(), Vec::new()];
    for round in 0..14 {
        for columns in [round % 2 == 0, round % 2 != 0] {
            let t = Instant::now();
            std::thread::scope(|s| for i in 0..threads { let (all, calc) = (&all, &calc); s.spawn(move || for e in all.iter().skip(i).step_by(threads) { black_box(calc(e, columns)); }); });
            time[columns as usize].push(t.elapsed().as_secs_f64() * 1e6 / tokens as f64);
        }
    }
    let m = time.map(|mut t| { t.sort_by(f64::total_cmp); t[t.len() / 2] });
    println!("{threads} Threads, µs je Paar (Median aus 14): zeilenweise {:.1}, spaltenweise {:.1}, Faktor {:.2}", m[0], m[1], m[0] / m[1]);
}
