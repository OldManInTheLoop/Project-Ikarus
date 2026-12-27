//! Prefill-Zeit des Gerätegraphen. Prompt wie Codex' checks/bench.rs (LCG, Seed 42, 1000 + s % 30000).
//! Aufruf: engine_bench <erster-shard.gguf> <exact|fast> <Tokens> <Abschnitt> [Wiederholungen]
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mode = if a[2] == "fast" { Mode::Fast } else { Mode::Exact };
    let (n, chunk): (usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap());
    let reps: usize = a.get(5).map(|s| s.parse().unwrap()).unwrap_or(3);
    let mut seed = 42u32;
    // IKARUS_BENCH_IDS=DATEI: echte Token-IDs (Komma oder Leerraum getrennt), höchstens <Tokens> davon. Zufallstokens wählen je
    // Zeile fast fremde KV-Gruppen und überzeichnen damit die Attention.
    let mut ids: Vec<u32> = (0..n).map(|_| { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); 1000 + seed % 30000 }).collect();
    if let Some(f) = std::env::var_os("IKARUS_BENCH_IDS") {
        let t = std::fs::read_to_string(&f).expect("IKARUS_BENCH_IDS");
        ids = t.split(|c: char| !c.is_ascii_digit()).filter(|s| !s.is_empty()).take(n).map(|s| s.parse().unwrap()).collect();
    }
    let n = ids.len();
    let mut o = LoadOptions::new(&a[1]);
    // Option B (#167): GGUF-Experten freigebbar, alle 40 Schichten W4.
    o.releasable_experts = std::env::var_os("IKARUS_OPTION_B").is_some();
    let m = Model::load(&o).expect("Modell");
    let mut e = Engine::new(&m, chunk, n.max(chunk), mode).expect("Engine");
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    if std::env::var_os("IKARUS_BENCH_MTP").is_some() { e.mtp_enable().expect("MTP"); }
    if std::env::var_os("IKARUS_PROFILE").is_some() { e.profile = Some(Default::default()); }
    let mut times = Vec::new();
    for rep in 0..reps {
        e.reset().unwrap();
        let t = std::time::Instant::now();
        let mut out = None;
        let mut launches = 0;
        // PLE des nächsten Abschnitts überlappt lesen; IKARUS_PLE_SERIAL=1 zum Vergleich wie bisher.
        let serial = std::env::var_os("IKARUS_PLE_SERIAL").is_some();
        let cs: Vec<&[u32]> = ids.chunks(chunk).collect();
        for (i, c) in cs.iter().enumerate() {
            let next = if serial { None } else { cs.get(i + 1).copied() };
            out = e.step_next(&mut ring, c, next, (i + 1) * chunk >= n).expect("Abschnitt");
            launches += e.launches;
        }
        let s = t.elapsed().as_secs_f64();
        let o = out.unwrap();
        let top = (0..o.logits.len()).max_by(|&a, &b| o.logits[a].total_cmp(&o.logits[b])).unwrap();
        // Fingerabdruck über alle Logits und den verborgenen Zustand, für Bitvergleiche zwischen Läufen.
        let bits = o.logits.iter().chain(&o.hidden).fold(0xcbf29ce484222325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100000001b3));
        println!("bits {bits:016x}");
        println!("Lauf {rep}: {n} Tokens, Abschnitt {chunk}, {mode:?}: {:.3} s = {:.1} tok/s, {launches} Starts, Top-1 {top} ({:.5})",
            s, n as f64 / s, o.logits[top]);
        times.push(s);
        if let Some(p) = e.profile.as_mut() {
            let tot: f64 = p.values().sum();
            let mut v: Vec<_> = p.iter().collect(); v.sort_by(|a, b| b.1.total_cmp(a.1));
            for (k, t) in v { println!("    {k:14} {:8.1} ms {:5.1} %", t * 1e3, t / tot * 100.); }
            p.clear();
        }
    }
    times.sort_by(f64::total_cmp);
    println!("Median {:.3} s = {:.1} tok/s", times[times.len() / 2], n as f64 / times[times.len() / 2]);
}
