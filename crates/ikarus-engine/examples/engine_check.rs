//! Ganzer Prefill-Graph auf der B70 gegen die CPU-Referenz von Codex (forward.rs).
//! Referenz: crates/ikarus-prefill/evidence/b70-paris.txt, ids [760, 6511, 314, 9338, 369],
//! raw top5 (11751, 17.203253) (3750, 15.937969) (1259, 15.821012) (31586, 15.687606) (264, 15.444391).
//! Aufruf: engine_check <erster-shard.gguf> [exact|fast] [Abschnittslänge]
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let gguf = a.get(1).expect("Aufruf: engine_check <gguf> [exact|fast] [Abschnitt]");
    let mode = if a.get(2).map(String::as_str) == Some("fast") { Mode::Fast } else { Mode::Exact };
    let ids: Vec<u32> = vec![760, 6511, 314, 9338, 369];
    let chunk: usize = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(ids.len());
    let reference = [(11751u32, 17.203253f32), (3750, 15.937969), (1259, 15.821012), (31586, 15.687606), (264, 15.444391)];

    let t = std::time::Instant::now();
    let mut o = LoadOptions::new(gguf);
    o.releasable_experts = std::env::var_os("IKARUS_OPTION_B").is_some();
    let m = Model::load(&o).expect("Modell laden");
    println!("Modell geladen in {:.2} s", t.elapsed().as_secs_f64());
    let mut e = Engine::new(&m, 512, 2048, mode).expect("Engine");
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    let mut out = None;
    let t = std::time::Instant::now();
    for (i, c) in ids.chunks(chunk).enumerate() {
        let last = (i + 1) * chunk >= ids.len();
        out = e.step(&mut ring, c, last).expect("Abschnitt");
        println!("Abschnitt {i}: {} Tokens, {} Starts", c.len(), e.launches);
    }
    println!("Prefill {:?}, Abschnitt {chunk}: {:.2} ms", mode, t.elapsed().as_secs_f64() * 1e3);
    let o = out.unwrap();
    assert!(ikarus_engine::buf::finite_row(&o.logits));
    let mut rank: Vec<usize> = (0..o.logits.len()).collect();
    rank.sort_unstable_by(|&a, &b| o.logits[b].partial_cmp(&o.logits[a]).unwrap().then(a.cmp(&b)));
    println!("top5 {:?}", rank[..5].iter().map(|&i| (i, o.logits[i])).collect::<Vec<_>>());
    let mut worst = 0f32;
    for (id, v) in reference { let d = (o.logits[id as usize] - v).abs(); worst = worst.max(d); println!("  {id:6} Ref {v:10.6} Gerät {:10.6} Δ {d:.2e}", o.logits[id as usize]); }
    let same = rank[0] == 11751;
    println!("Top-1 {} · max |Δ| über Referenz-Top5 {worst:.2e}", if same { "gleich (11751)" } else { "VERSCHIEDEN" });
    // The printed decimal reference is rounded. Check rank, not bit equality.
    let ranks = rank[..5].iter().zip(reference).all(|(&i, (id, _))| i == id as usize);
    println!("Top-5-Reihenfolge gleich: {ranks}, Werte nur Diagnose");
    if !ranks || !worst.is_finite() { std::process::exit(1) }
}
