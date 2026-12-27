//! Zeit eines Prüfschritts bei T Zeilen mit echtem Text, zum Zerlegen auch unter `unitrace -d`. Option B, Decode, MTP an.
//! T = 1 rechnet wie der Dienst ohne Entwurf (`step`), sonst `verify` und `accept` aller Zeilen.
//! Aufruf: verify_rows <gguf> <text.bin: u32 LE> <Kontext> <Läufe> <T,T,..>
use ikarus_engine::engine::{Engine, Mode, VERIFY_MAX};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};

const CHUNK: usize = 512;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let text: Vec<u32> = std::fs::read(&a[2]).expect("Text").as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    let (ctx, runs): (usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap());
    let ts: Vec<usize> = a[5].split(',').map(|s| s.parse().unwrap()).collect();
    // Zwei Läufe je T zum Warmwerden, sie zählen in der Zeit nicht, in den Kernelzeiten schon.
    let all = ctx + (runs + 2) * ts.iter().sum::<usize>();
    assert!(runs > 0 && ts.iter().all(|t| (1..=VERIFY_MAX).contains(t)) && all <= text.len(), "{all} Token gebraucht, {} da", text.len());
    println!("Schritte je T: {}, verschiedene Token im Text: {}", runs + 2, text[..all].iter().collect::<std::collections::HashSet<_>>().len());
    if a[1] == "-" { return; }
    let mut o = LoadOptions::new(&a[1]);
    o.releasable_experts = true;
    let m = Model::load(&o).expect("Modell");
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    let mut e = Engine::new(&m, CHUNK, all + 16, Mode::Fast).expect("Engine");
    e.mtp_enable().unwrap();
    for part in text[..ctx].chunks(CHUNK) { e.step(&mut ring, part, true).unwrap(); }
    e.mode = Mode::Decode;
    e.greedy = true;
    let mut at = ctx;
    for &t in &ts {
        let mut v = Vec::new();
        for i in 0..runs + 2 {
            let ids = &text[at..at + t];
            at += t;
            let t0 = std::time::Instant::now();
            if t == 1 { e.step(&mut ring, ids, true).unwrap(); } else { e.verify(&mut ring, ids).unwrap(); e.accept(t).unwrap(); }
            if i >= 2 { v.push(t0.elapsed().as_secs_f64() * 1e3); }
        }
        v.sort_unstable_by(f64::total_cmp);
        println!("T={t}: {:.3} ms (Median aus {runs}, {:.3} bis {:.3})", v[runs / 2], v[0], v[runs - 1]);
    }
}
