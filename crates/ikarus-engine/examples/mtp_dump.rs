//! MTP M0b: Eingaben für die CPU-Gegenprobe von Block 40. Rechnet einen Prompt Token für Token (Exact) und dann
//! <n> Greedy-Token; schreibt je Position i: Token-ID (u32) und HC-Zustand R_i nach Schicht 39 (8192 × f32).
//! Aufruf: mtp_dump <gguf> <ausgabe.bin> <n> [ids,kommagetrennt]
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a[3].parse().unwrap();
    let mut ids: Vec<u32> = a.get(4).map_or(vec![760, 6511, 314, 9338, 369], |s| s.split(',').map(|x| x.parse().unwrap()).collect());
    let m = Model::load(&LoadOptions::new(&a[1])).expect("Modell");
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    let mut e = Engine::new(&m, 64, ids.len() + n + 8, Mode::Exact).expect("Engine");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a[2]).unwrap());
    let mut i = 0;
    while i < ids.len() {
        let out = e.step(&mut ring, &ids[i..i + 1], true).unwrap().unwrap();
        let r = e.hc_last_row(1).unwrap();
        f.write_all(&ids[i].to_le_bytes()).unwrap();
        for x in &r { f.write_all(&x.to_le_bytes()).unwrap(); }
        if i + 1 == ids.len() && ids.len() < a.get(4).map_or(5, |s| s.split(',').count()) + n {
            let l = &out.logits;
            let mut b = 0;
            for j in 1..l.len() { if l[j] > l[b] { b = j; } }
            ids.push(b as u32);
        }
        i += 1;
    }
    println!("{} Positionen, Token {:?}", ids.len(), ids);
}
