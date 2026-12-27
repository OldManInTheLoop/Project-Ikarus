//! Isolated B70 comparison. Build inside a clean export with build.sh.
use ikarus_engine::engine::{Engine, Mode, Output, resident::Resident};
use ikarus_loader::model::{LoadOptions, Model};
use std::{io::Write, time::Instant};
fn dump(out: Output) -> Vec<u32> {
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("outputs.bin")
        .unwrap();
    let words: Vec<_> = out
        .logits
        .into_iter()
        .chain(out.hidden)
        .map(|x| {
            assert!(x.is_finite());
            x.to_bits()
        })
        .collect();
    let data: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    f.write_all(&data).unwrap();
    words
}
fn main() {
    let mut opts = LoadOptions::new(std::env::args().nth(1).expect("first GGUF"));
    opts.releasable_experts = true;
    let model = Model::load(&opts).unwrap();
    let graph = Engine::new(&model, 512, 32768, Mode::Fast).unwrap();
    let mut dev = Resident::new(graph, 8).unwrap().with_decode_gemv(true);
    let lengths = [8195, 2051, 2052, 2111, 2112, 2113, 2560, 2563];
    for (slot, &n) in lengths.iter().enumerate() {
        let ids: Vec<_> = (0..n)
            .map(|j| 1000 + ((j * 7 + slot * 131) % 50000) as u32)
            .collect();
        for (k, c) in ids.chunks(512).enumerate() {
            if let Some(out) = dev
                .run(slot, k * 512, c, k * 512 + c.len() == n, None)
                .unwrap()
            {
                dump(out);
            }
        }
        println!("prefill slot={slot} n={n}");
    }
    let image = dev.save(0, lengths[0], 256 << 20).unwrap();
    let single =
        |dev: &mut Resident<'_>| dump(dev.decode_jobs(&[(0, lengths[0], 777)]).unwrap().remove(0));
    let before = single(&mut dev);
    dev.run(0, 0, &[9, 10, 11], true, None).unwrap();
    dev.load(0, &image).unwrap();
    assert!(single(&mut dev) == before, "restore failed");
    println!("restore=ok bytes={}", image.bytes());
    dev.load(0, &image).unwrap();
    for i in 0..4 {
        let jobs: Vec<_> = (0..8)
            .map(|s| (s, lengths[s] + i, 777 + (s + i) as u32))
            .collect();
        let out = dev.decode_jobs(&jobs).unwrap();
        assert_eq!(out.len(), 8);
        for row in out {
            dump(row);
        }
    }
    // No trace readbacks or output serialization within the timed section.
    TRACE_OFF.store(true, std::sync::atomic::Ordering::Relaxed);
    let mut times = Vec::new();
    for i in 4..23 {
        let jobs: Vec<_> = (0..8)
            .map(|s| (s, lengths[s] + i, 777 + (s + i) as u32))
            .collect();
        let start = Instant::now();
        let out = dev.decode_jobs(&jobs).unwrap();
        let us = start.elapsed().as_micros();
        if i >= 6 {
            times.push(us);
        }
        for row in out {
            dump(row);
        }
    }
    println!("B8_us={times:?}");
    times.sort();
    println!(
        "median_us={} B8_tok_s={:.2}",
        times[8],
        8e6 / times[8] as f64
    );
}
use ikarus_engine::engine::TRACE_OFF;
