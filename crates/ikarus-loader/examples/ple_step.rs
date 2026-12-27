//! Decode-Takt: wiederholt je Schritt `b` Tokens (16·b Zeilen) über einen wiederverwendeten Ring.
//! Aufruf: ple_step <erster-shard> <b> <schritte> [Pause je Schritt in µs, wie die Rechenzeit der GPU]
use ikarus_loader::{Dataset, ple::{PleHash, PleTable, PleUring}};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let d = Dataset::open(&a[1]).unwrap();
    let (b, steps): (usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    let pause = std::time::Duration::from_micros(a.get(4).map_or(0, |v| v.parse().unwrap()));
    let h = PleHash::from_dataset(&d).unwrap();
    let t = PleTable::open(&d, true).unwrap();
    let mut u = PleUring::new(&t, 16 * b).unwrap();
    let mut x = 0x2545F4914F6CDD1Du64 ^ std::process::id() as u64;
    let mut rows = vec![0u32; 16 * b];
    let mut out = vec![0u8; rows.len() * t.row_bytes];
    let mut times = Vec::with_capacity(steps);
    for _ in 0..steps {
        for i in 0..b {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            let tok = (x % 248_320) as u32;
            h.rows(tok, &[Some((x >> 20) as u32 % 248_320), Some((x >> 40) as u32 % 248_320)], &mut rows[i * 16..i * 16 + 16]);
        }
        if !pause.is_zero() { std::thread::sleep(pause); }
        let t0 = std::time::Instant::now();
        u.read_rows(&rows, &mut out).unwrap();
        times.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    times.sort_by(f64::total_cmp);
    let p = |q: f64| times[((times.len() - 1) as f64 * q) as usize];
    println!("B{b}: {} Zeilen je Schritt, {steps} Schritte: Median {:.0} µs, p90 {:.0} µs, p99 {:.0} µs, erster Schritt nicht ausgenommen",
        16 * b, p(0.5), p(0.9), p(0.99));
}
