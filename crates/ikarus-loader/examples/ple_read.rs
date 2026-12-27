//! Kurztest PLE-Lesen von der SSD: gepuffert gegen O_DIRECT.
//! Aufruf: ple_read <erster-shard> <tokens> <fäden|tiefe> <direct 0|1> [uring]
use ikarus_loader::{Dataset, ple::{PleHash, PleTable, PleUring}};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let d = Dataset::open(&a[1]).unwrap();
    let (n, th, direct): (usize, usize, bool) = (a[2].parse().unwrap(), a[3].parse().unwrap(), a[4] == "1");
    let h = PleHash::from_dataset(&d).unwrap();
    let t = PleTable::open(&d, direct).unwrap();
    // zufällige, nicht wiederholte Token-Folge (xorshift), damit keine Zeile doppelt kommt
    let mut x = 0x9E3779B97F4A7C15u64 ^ std::process::id() as u64;
    let mut toks = Vec::with_capacity(n);
    for _ in 0..n { x ^= x << 13; x ^= x >> 7; x ^= x << 17; toks.push((x % 248_320) as u32); }
    let mut rows = vec![0u32; n * 16];
    for i in 0..n {
        let p = [i.checked_sub(2).map(|j| toks[j]), i.checked_sub(1).map(|j| toks[j])];
        let p: Vec<Option<u32>> = if i >= 2 { p.to_vec() } else { p[2 - i..].to_vec() };
        h.rows(toks[i], &p, &mut rows[i * 16..i * 16 + 16]);
    }
    let mut out = vec![0u8; rows.len() * t.row_bytes];
    let t0 = std::time::Instant::now();
    if a.get(5).map(|s| s == "uring").unwrap_or(false) {
        let mut u = PleUring::new(&t, th).unwrap();
        let t0 = std::time::Instant::now();
        u.read_rows(&rows, &mut out).unwrap();
        let s = t0.elapsed().as_secs_f64();
        println!("{} Tokens, {} Zeilen, io_uring Tiefe {}: {:.3} s, {:.0} Zeilen/s, {:.1} µs je Token", n, rows.len(), th, s, rows.len() as f64 / s, s * 1e6 / n as f64);
        return;
    }
    t.read_rows(&rows, &mut out, th).unwrap();
    let s = t0.elapsed().as_secs_f64();
    println!("{} Tokens, {} Zeilen, {} Fäden, {}: {:.3} s, {:.0} Zeilen/s, {:.1} µs je Token",
        n, rows.len(), th, if direct { "O_DIRECT" } else { "gepuffert" }, s, rows.len() as f64 / s, s * 1e6 / n as f64);
}
