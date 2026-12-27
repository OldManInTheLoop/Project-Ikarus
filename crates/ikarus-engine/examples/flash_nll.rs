//! Güte des Prefills von Flash-Next: Je Text wird der Vortext nach verschiedenen Varianten gerechnet, danach laufen dieselben
//! N Token einzeln. Verglichen wird jede Variante mit der ersten (NLL des nächsten Tokens, KL, Top-1).
//! Aufruf: flash_nll POOL_GIB N ABSCHNITT:FP32_SCHRITTE,... DATEI...   (IKARUS_GGUF; Dateien mit IDs, `Engine::fp32_steps`)
//! Ausgabe je Text und Variante: Datei, Variante, Sekunden Vortext, NLL erste, NLL diese, KL, Top-1 gleich, größtes |Δ|.
use ikarus_engine::engine::Engine;
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};
use std::time::Instant;

fn top(v: &[f32]) -> usize { (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b]).then(b.cmp(&a))).unwrap() }
fn logp(v: &[f32]) -> Vec<f64> {
    let m = v.iter().copied().fold(f32::MIN, f32::max) as f64;
    let z = m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
    v.iter().map(|&x| x as f64 - z).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (pool, n) = ((a[0].parse::<f64>().unwrap() * (1u64 << 30) as f64) as usize, a[1].parse::<usize>().unwrap());
    let vars: Vec<(usize, u32)> = a[2].split(',').map(|v| { let (c, s) = v.split_once(':').unwrap(); (c.parse().unwrap(), s.parse().unwrap()) }).collect();
    let m = Model::load(&LoadOptions::new(std::env::var("IKARUS_GGUF").unwrap())).expect("Modell");
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    let chunk = vars.iter().map(|v| v.0).max().unwrap();
    let texts: Vec<Vec<u32>> = a[3..].iter().map(|f| std::fs::read_to_string(f).unwrap().split_whitespace().map(|v| v.parse().unwrap()).collect()).collect();
    let ctx = texts.iter().map(Vec::len).max().unwrap().next_multiple_of(4096).max(8192);
    let mut e = Engine::new_offloaded(&m, chunk, ctx, || Ok(pool)).expect("Engine");
    for (file, ids) in a[3..].iter().zip(&texts) {
        let cut = ids.len() - n - 1;
        let mut first: Vec<Vec<f32>> = Vec::new();
        for (i, &(c, steps)) in vars.iter().enumerate() {
            e.reset().unwrap();
            e.fp32_steps = steps;
            let t = Instant::now();
            for part in ids[..cut].chunks(c) { e.step(&mut ring, part, true).unwrap(); }
            let s = t.elapsed().as_secs_f64();
            e.fp32_steps = 0;
            let rows: Vec<Vec<f32>> = ids[cut..cut + n].iter().map(|&id| e.step(&mut ring, &[id], true).unwrap().unwrap().logits).collect();
            if i == 0 { first = rows; continue; }
            let (mut na, mut nb, mut kl, mut same, mut worst) = (0.0, 0.0, 0.0, 0, 0f32);
            for (j, (x, y)) in first.iter().zip(&rows).enumerate() {
                let (p, q, k) = (logp(x), logp(y), ids[cut + j + 1] as usize);
                (na, nb) = (na - p[k], nb - q[k]);
                kl += p.iter().zip(&q).map(|(p, q)| p.exp() * (p - q)).sum::<f64>();
                same += usize::from(top(x) == top(y));
                worst = x.iter().zip(y).map(|(x, y)| (x - y).abs()).fold(worst, f32::max);
            }
            let d = n as f64;
            println!("{} {c}:{steps} {s:.1} {:.5} {:.5} {:.5} {same}/{n} {worst:.2e}", file.rsplit('/').next().unwrap(), na / d, nb / d, kl / d);
        }
    }
}
