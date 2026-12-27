//! Trifft ein Entwurf öfter, wenn er mit demselben Rauschen gezogen wird wie das Token? Schreibt die Daten dafür, ausgewertet wird
//! ohne Karte (`mtp_noise.py`). Je Text: n Token mit den Werten der Modellkarte ziehen, dann denselben Text noch einmal gehen und
//! den Entwurfskopf an jeder Stelle bis Tiefe K befragen.
//! Zeilen: `T <Text> <Stelle> <Token>`, `P <Id>:<Logit> ...` (64 beste des Modells), `Q <Tiefe> <Rest> <Id>:<Logit> ...` (64 beste
//! des Kopfs, Rest = Anteil der übrigen Zeilen). Die Q-Zeilen einer Stelle sagen das Token nach Tiefe weiteren voraus.
//! `C <Zeilen> <ms>`: Prüfschritt mit so vielen Zeilen, 0 = ein Entwurf.
//! Aufruf: mtp_noise <gguf> <ausgabe.txt> <n> <K> <ids,kommagetrennt>...
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};
use ikarus_sampler::SamplingParams;
use std::io::Write;

fn best(mut v: Vec<(u32, f32)>) -> (Vec<(u32, f32)>, f64) {
    v.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let w = |x: &[(u32, f32)]| x.iter().map(|e| ((e.1 - v[0].1) as f64).exp()).sum::<f64>();
    let rest = w(&v[64..]) / w(&v);
    v.truncate(64);
    (v, rest)
}
fn list(v: &[(u32, f32)]) -> String { v.iter().map(|e| format!("{}:{:.5}", e.0, e.1)).collect::<Vec<_>>().join(" ") }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (n, k): (usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap());
    let texts: Vec<Vec<u32>> = a[5..].iter().map(|s| s.split(',').map(|x| x.parse().unwrap()).collect()).collect();
    let mut o = LoadOptions::new(&a[1]);
    o.releasable_experts = true;
    let m = Model::load(&o).expect("Modell");
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    let longest = texts.iter().map(Vec::len).max().expect("Text");
    let mut e = Engine::new(&m, 512, longest + n + 16 + 8 * (k + 1), Mode::Fast).expect("Engine");
    e.mtp_enable().unwrap();
    let card = SamplingParams { temperature: 1.0, top_p: 0.95, top_k: 20, min_p: 0.0, shared_noise: true, ..Default::default() };
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a[2]).unwrap());
    for (at, prompt) in texts.iter().enumerate() {
        e.reset().unwrap();
        e.mode = Mode::Fast;
        let mut row = e.step(&mut ring, prompt, true).unwrap().unwrap().logits;
        e.mode = Mode::Decode;
        let (mut ids, mut p) = (prompt.clone(), Vec::new());
        for i in 0..n {
            let t = ikarus_sampler::sample(&row, &card, &[], 4711 + at as u64, i as u32, None).unwrap().token;
            p.push(best(row.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect()).0);
            ids.push(t);
            if i + 1 < n { row = e.step(&mut ring, &[t], true).unwrap().unwrap().logits; }
        }
        e.reset().unwrap();
        e.mode = Mode::Fast;
        e.step(&mut ring, prompt, true).unwrap();
        e.mode = Mode::Decode;
        for i in 0..n {
            let here = prompt.len() + i;
            writeln!(f, "T {at} {i} {}", ids[here]).unwrap();
            writeln!(f, "P {}", list(&p[i])).unwrap();
            // Tiefe d folgt auf die Token here..here+d und sagt here+d+1 voraus.
            for (d, q) in e.draft_along(&ids[here..ids.len().min(here + k)]).unwrap().into_iter().enumerate() {
                let (q, rest) = best(q);
                writeln!(f, "Q {} {rest:.6} {}", d + 1, list(&q)).unwrap();
            }
            e.step(&mut ring, &[ids[here]], true).unwrap();
        }
        // Kosten: Prüfschritt mit 1 bis K + 1 Zeilen und ein Entwurf, je acht Mal hinter dem Text, Median.
        if at + 1 == texts.len() {
            let tail = ids[ids.len() - k - 1..].to_vec();
            let mid = |mut v: Vec<f64>| { v.sort_unstable_by(f64::total_cmp); v[v.len() / 2] * 1e3 };
            let mut draft = Vec::new();
            for t in 1..=k + 1 {
                let mut v = Vec::new();
                for _ in 0..8 {
                    let s0 = std::time::Instant::now();
                    if t > 1 { e.draft(tail[0], 1).unwrap(); draft.push(s0.elapsed().as_secs_f64()); }
                    let s1 = std::time::Instant::now();
                    e.verify(&mut ring, &tail[..t]).unwrap();
                    e.accept(1).unwrap();
                    v.push(s1.elapsed().as_secs_f64());
                }
                writeln!(f, "C {t} {:.4}", mid(v)).unwrap();
            }
            writeln!(f, "C 0 {:.4}", mid(draft)).unwrap();
        }
        println!("Text {at}: {n} Token, {:?} ...", &ids[prompt.len()..][..n.min(12)]);
    }
    f.flush().unwrap();
}
