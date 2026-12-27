//! Gleiche Tokenfolge (Paris + feste 32 Tokens, erzwungen), Logits je Decode-Schritt in eine Datei.
//! Aufruf: decode_cmp <gguf> <exact|b|a> <ausgabe.f32>. exact: GGUF-Experten FP32; b: Option B (W4-GEMV);
//! a: Fast-Engine Option A, Decode über GGUF-Experten.
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};
use std::io::Write;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let prompt: Vec<u32> = vec![760, 6511, 314, 9338, 369];
    let seq: Vec<u32> = [11751u32, 13, 561, 6511, 314, 9338, 369].iter().cycle().take(32).copied().collect();
    let mut o = LoadOptions::new(&a[1]);
    o.releasable_experts = a[2] == "b";
    let m = Model::load(&o).expect("Modell");
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    let mut f = std::fs::File::create(&a[3]).unwrap();
    {
        let mode = if a[2] == "exact" { Mode::Exact } else { Mode::Fast };
        let mut e = Engine::new(&m, 512, 4096, mode).expect("Engine");
        let out = e.step(&mut ring, &prompt, true).unwrap().unwrap();
        let w = |f: &mut std::fs::File, v: &[f32]| f.write_all(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        w(&mut f, &out.logits);
        e.mode = Mode::Decode;
        for &t in &seq[..31] {
            let out = e.step(&mut ring, &[t], true).unwrap().unwrap();
            w(&mut f, &out.logits);
        }
    }
}
