//! DSH Echttext-Screen: prefill a fixed real-token prompt and feed a fixed
//! continuation token by token, dumping full logits per position.
//! Aufruf: quality_screen <gguf> <ids.bin> <prompt_len> <steps> <out.f32>
//! `ids.bin` enthält little-endian u32 Token-IDs; benötigt prompt_len+steps IDs.
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 6 {
        eprintln!("Aufruf: quality_screen <gguf> <ids.bin> <prompt_len> <steps> <out.f32>");
        std::process::exit(2);
    }
    let prompt_len: usize = a[3].parse().expect("prompt_len");
    let steps: usize = a[4].parse().expect("steps");
    let raw = std::fs::read(&a[2]).expect("ids.bin");
    assert!(raw.len() % 4 == 0);
    let ids: Vec<u32> = raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert!(prompt_len > 0 && steps > 0 && prompt_len + steps <= ids.len());
    let mut o = LoadOptions::new(&a[1]);
    o.releasable_experts = true;
    let m = Model::load(&o).expect("Modell");
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    let mut e = Engine::new(&m, 512, prompt_len + steps + 8, Mode::Fast).expect("Engine");
    let mut logits = Vec::new();
    let mut last = None;
    for (n, c) in ids[..prompt_len].chunks(512).enumerate() {
        last = e
            .step(&mut ring, c, (n + 1) * 512 >= prompt_len)
            .expect("Prefill");
    }
    logits.push(last.expect("Prefill-Logits").logits);
    e.mode = Mode::Decode;
    for i in 0..steps {
        let tok = ids[prompt_len + i];
        let out = e
            .step(&mut ring, &[tok], true)
            .expect("Decode")
            .expect("Logits");
        logits.push(out.logits);
    }
    let vocab = logits[0].len();
    assert!(logits.iter().all(|r| r.len() == vocab));
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a[5]).expect("Ausgabe"));
    for row in &logits {
        for x in row {
            f.write_all(&x.to_le_bytes()).unwrap();
        }
    }
    f.flush().unwrap();
    println!(
        "quality_screen: prompt={prompt_len} steps={steps} rows={} vocab={vocab}",
        logits.len()
    );
}
