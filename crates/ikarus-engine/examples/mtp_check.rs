//! MTP M3: Engine-Draft (Block 40) gegen die CPU-Referenz `tools/mtp/mtp_ref.py … trace`. Rechnet wie `mtp_dump` den
//! Prompt Token für Token (Exact) und dann n Greedy-Token, schreibt R_i (für die Referenz) und je Position i die Entwürfe
//! Tiefe 1 und 2 aus `Engine::draft(ids[i+1], 2)` als Zeilen „i id1 logit1 id2 logit2“.
//! Aufruf: mtp_check <gguf> <r.bin> <trace.txt> <n> [ids,kommagetrennt]
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a[4].parse().unwrap();
    let prompt: Vec<u32> = a.get(5).map_or(vec![760, 6511, 314, 9338, 369], |s| s.split(',').map(|x| x.parse().unwrap()).collect());
    let m = Model::load(&LoadOptions::new(&a[1])).expect("Modell");
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    let mut e = Engine::new(&m, 64, prompt.len() + n + 8, Mode::Exact).expect("Engine");
    e.mtp_enable().unwrap();
    e.mtp_draft_vocab(None).unwrap(); // Referenz rechnet über das ganze Vokabular
    let mut rf = std::io::BufWriter::new(std::fs::File::create(&a[2]).unwrap());
    let mut tf = std::io::BufWriter::new(std::fs::File::create(&a[3]).unwrap());
    let mut ids = prompt.clone();
    let mut i = 0;
    let (mut tdraft, mut cnt) = (0f64, 0usize);
    while i < ids.len() {
        let out = e.step(&mut ring, &ids[i..i + 1], true).unwrap().unwrap();
        let r = e.hc_last_row(1).unwrap();
        rf.write_all(&ids[i].to_le_bytes()).unwrap();
        for x in &r { rf.write_all(&x.to_le_bytes()).unwrap(); }
        if i + 1 == ids.len() && ids.len() < prompt.len() + n {
            let l = &out.logits;
            let mut b = 0;
            for j in 1..l.len() { if l[j] > l[b] { b = j; } }
            ids.push(b as u32);
        }
        if i + 1 < ids.len() {
            let t0 = std::time::Instant::now();
            let d = e.draft(ids[i + 1], 2).unwrap();
            tdraft += t0.elapsed().as_secs_f64(); cnt += 1;
            writeln!(tf, "{} {} {:.6} {} {:.6}", i, d[0].0, d[0].1, d[1].0, d[1].1).unwrap();
        }
        i += 1;
    }
    println!("{} Positionen, draft(2) Mittel {:.2} ms (Exact-Hauptmodell, Draft mit Decode-Pfaden)", ids.len(), tdraft / cnt as f64 * 1e3);
}
