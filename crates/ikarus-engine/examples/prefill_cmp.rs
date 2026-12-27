//! Logits der letzten Position nach einem LCG-Prompt (wie engine_bench, Seed 42) in eine Datei.
//! Aufruf: prefill_cmp <gguf> <exact|fast> <Tokens> <ausgabe.f32>. Option B/W8 über die Umgebungsschalter.
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};
use std::io::Write;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a[3].parse().unwrap();
    let mut seed = 42u32;
    let ids: Vec<u32> = (0..n).map(|_| { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); 1000 + seed % 30000 }).collect();
    let mut o = LoadOptions::new(&a[1]);
    o.releasable_experts = std::env::var_os("IKARUS_OPTION_B").is_some();
    let m = Model::load(&o).expect("Modell");
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    {
        let mode = if a[2] == "exact" { Mode::Exact } else { Mode::Fast };
        let chunk: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(2048).min(n);
        let mut e = Engine::new(&m, chunk, n, mode).expect("Engine");
        let mut out = None;
        let serial = std::env::var_os("IKARUS_PLE_SERIAL").is_some();
        let cs: Vec<&[u32]> = ids.chunks(chunk).collect();
        for (i, c) in cs.iter().enumerate() {
            let next = if serial { None } else { cs.get(i + 1).copied() };
            out = e.step_next(&mut ring, c, next, (i + 1) * chunk >= n).unwrap();
        }
        let lg = out.unwrap().logits;
        std::fs::File::create(&a[4]).unwrap().write_all(&lg.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    }
}
