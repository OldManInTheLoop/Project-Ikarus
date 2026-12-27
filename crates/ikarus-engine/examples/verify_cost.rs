//! Kosten eines Prüfschritts mit T Zeilen derselben Sequenz (MTP-Verify ohne MTP): Prefill <Kontext> Token, dann
//! wiederholt step(T Zeilen) im Decode-Modus. Aufruf: verify_cost <gguf> <Kontext> <T,T,...> [Wiederholungen].
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ctx: usize = a[2].parse().unwrap();
    let ts: Vec<usize> = a[3].split(',').map(|s| s.parse().unwrap()).collect();
    let reps: usize = a.get(4).map_or(12, |s| s.parse().unwrap());
    let mut o = LoadOptions::new(&a[1]);
    o.releasable_experts = true;
    let m = Model::load(&o).expect("Modell");
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    let total = ctx + ts.iter().sum::<usize>() * reps + 64;
    let mut e = Engine::new(&m, 512, total, Mode::Fast).expect("Engine");
    let mut s = 0x2545_f491_4f6c_dd1du64;
    let mut id = move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; 1000 + (s % 120_000) as u32 };
    let ids: Vec<u32> = (0..ctx).map(|_| id()).collect();
    for c in ids.chunks(512) { e.step(&mut ring, c, false).unwrap(); }
    e.mode = Mode::Decode;
    for &t in &ts {
        let mut v = Vec::new();
        for _ in 0..reps {
            let rows: Vec<u32> = (0..t).map(|_| id()).collect();
            let t0 = std::time::Instant::now();
            e.step(&mut ring, &rows, true).unwrap();
            v.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let mut w = v[2..].to_vec();
        w.sort_by(f64::total_cmp);
        println!("T={t}: Median {:.3} ms (min {:.3} max {:.3}), {:.3} ms je Zeile", w[w.len() / 2], w[0], w[w.len() - 1], w[w.len() / 2] / t as f64);
    }
}
