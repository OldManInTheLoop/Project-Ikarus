//! Decode nach langem Kontext (Gegenprobe Split-Attention und GPU-argmax).
//! Aufruf: decode_long <gguf> <Kontext> <Schritte> <Ausgabe.f32|-> [greedy]
//! Füllt <Kontext> feste Pseudo-Token per Prefill (Fast, 512er-Abschnitte), dann <Schritte> Decode-Schritte B1 greedy.
//! Ohne `greedy`: Logits aller Schritte nach <Ausgabe>, Top-1 auf dem Host (Tie-Break kleinere ID).
//! Mit `greedy`: GPU-argmax; schreibt je Schritt (ID, Logit) als f32-Paar. Druckt die Token-Folge und den Median je Schritt.
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};
use std::io::Write;

fn argmax(v: &[f32]) -> (u32, f32) {
    let mut b = 0usize;
    for i in 1..v.len() { if v[i] > v[b] { b = i; } }
    (b as u32, v[b])
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ctx: usize = a[2].parse().unwrap();
    let steps: usize = a[3].parse().unwrap();
    let greedy = a.get(5).is_some_and(|s| s == "greedy");
    let mut o = LoadOptions::new(&a[1]);
    o.releasable_experts = true;
    let m = Model::load(&o).expect("Modell");
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    let mut e = Engine::new(&m, 512, ctx + steps + 8, Mode::Fast).expect("Engine");
    let mut s = 0x2545_f491_4f6c_dd1du64;
    let ids: Vec<u32> = (0..ctx).map(|_| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; 1000 + (s % 120_000) as u32 }).collect();
    let mut last = None;
    for (n, c) in ids.chunks(512).enumerate() {
        last = e.step(&mut ring, c, (n + 1) * 512 >= ctx).unwrap();
    }
    let mut tok = argmax(&last.unwrap().logits).0;
    e.mode = Mode::Decode;
    e.greedy = greedy;
    let mut f = (a[4] != "-").then(|| std::io::BufWriter::new(std::fs::File::create(&a[4]).unwrap()));
    let (mut toks, mut ts) = (Vec::new(), Vec::new());
    for _ in 0..steps {
        let t0 = std::time::Instant::now();
        let out = e.step(&mut ring, &[tok], true).unwrap().unwrap();
        let (id, val) = if greedy { e.top1.unwrap() } else { argmax(&out.logits) };
        ts.push(t0.elapsed().as_secs_f64());
        if let Some(f) = &mut f {
            if greedy { f.write_all(&(id as f32).to_le_bytes()).unwrap(); f.write_all(&val.to_le_bytes()).unwrap(); }
            else { for x in &out.logits { f.write_all(&x.to_le_bytes()).unwrap(); } }
        }
        toks.push(id);
        tok = id;
    }
    let mut v = ts[2.min(ts.len() - 1)..].to_vec();
    v.sort_by(f64::total_cmp);
    println!("Kontext {ctx}, {steps} Schritte, greedy {greedy}: Median {:.3} ms", v[v.len() / 2] * 1e3);
    println!("Token {:?}", toks);
}
