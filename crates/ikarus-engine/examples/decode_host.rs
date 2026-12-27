//! Host-Anteil je Decode-Schritt (Option B, B1): PLE-Lesen, Aufzeichnen der Starts, Warten aufs Gerät, Rest (Logits
//! umwandeln, Status), dazu argmax außerhalb. Aufruf: decode_host <gguf> [Schritte].
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};

fn argmax(v: &[f32]) -> u32 { (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap() as u32 }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let steps: usize = a.get(2).map_or(64, |s| s.parse().unwrap());
    let mut o = LoadOptions::new(&a[1]);
    o.releasable_experts = true;
    let m = Model::load(&o).expect("Modell");
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    let mut e = Engine::new(&m, 512, 4096, Mode::Fast).expect("Engine");
    let mut out = e.step(&mut ring, &[760, 6511, 314, 9338, 369], true).unwrap().unwrap();
    e.mode = Mode::Decode;
    let mut rows: Vec<[f64; 6]> = Vec::new();
    for _ in 0..steps {
        let t0 = std::time::Instant::now();
        let t = argmax(&out.logits);
        let am = t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        out = e.step(&mut ring, &[t], true).unwrap().unwrap();
        let wall = t1.elapsed().as_secs_f64();
        let rest = e.total_s - e.host_s - e.wait_s;
        rows.push([wall, e.ple_s, e.host_s, e.wait_s, rest, am]);
    }
    let med = |i: usize| { let mut v: Vec<f64> = rows[2..].iter().map(|r| r[i]).collect(); v.sort_by(f64::total_cmp); v[v.len() / 2] * 1e3 };
    println!("Median je Schritt ({} Schritte, Option B, B1):", steps - 2);
    for (i, n) in ["Schritt gesamt (Wand)", "PLE lesen (seriell, vor Start)", "Starts aufzeichnen (Host)", "Warten aufs Gerät (finish)", "Rest: Logits umwandeln, Status", "argmax (außerhalb, 248k)"].iter().enumerate() {
        println!("  {n:32} {:7.3} ms", med(i));
    }
}
