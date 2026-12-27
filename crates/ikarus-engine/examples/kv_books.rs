//! Full-context B70 comparison. Arguments: first GGUF shard, books.ids, new output file.
//! Inputs are teacher-forced. The dump contains all logits then hidden values per row.
use ikarus_engine::engine::{Engine, Mode, Output, resident::Resident};
use ikarus_loader::model::{LoadOptions, Model};
use std::{
    fs::File,
    io::{BufWriter, Write},
    time::Instant,
};
const N: usize = 262144;
const STEPS: usize = 240;
const PREFIX: usize = N - STEPS;
const B: usize = 8;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let raw = std::fs::read(&args[2])?;
    assert_eq!(raw.len(), B * N * 4);
    let ids: Vec<_> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    let mut file = BufWriter::with_capacity(8 << 20, File::create_new(&args[3])?);
    let mut o = LoadOptions::new(&args[1]);
    o.releasable_experts = true;
    let model = Model::load(&o)?;
    let chunk = 2048;
    let engine = Engine::new(&model, chunk, N, Mode::Fast)?;
    let mut dev = Resident::new(engine, B)?.with_decode_gemv(true);
    println!("B={B} ctx={N} chunk={chunk} prefix={PREFIX} steps={STEPS}");
    let t = Instant::now();
    for row in 0..B {
        let now = Instant::now();
        for (j, c) in ids[row * N..row * N + PREFIX].chunks(chunk).enumerate() {
            dev.run(row, j * chunk, c, false, None)?;
            if (j + 1) % 32 == 0 {
                println!(
                    "prefix slot={row} chunks={} elapsed_ms={}",
                    j + 1,
                    now.elapsed().as_millis()
                );
            }
        }
    }
    println!("prefill_ms={}", t.elapsed().as_millis());
    let image = dev.save(0, PREFIX, 2 << 30)?;
    let jobs = |i: usize| {
        (0..B)
            .map(|s| (s, PREFIX + i, ids[s * N + PREFIX + i]))
            .collect::<Vec<_>>()
    };
    let before = dev.decode_jobs(&jobs(0)[..1])?.remove(0);
    dev.run(0, 0, &[9, 10, 11], true, None)?;
    dev.load(0, &image)?;
    let after = dev.decode_jobs(&jobs(0)[..1])?.remove(0);
    let bits = |o: Output| o.logits.into_iter().chain(o.hidden).map(f32::to_bits);
    assert!(bits(before).eq(bits(after)));
    dev.load(0, &image)?;
    println!("restore=ok bytes={}", image.bytes());
    drop(image);
    let mut us = Vec::new();
    let mut outputs = Vec::with_capacity(B * STEPS);
    for i in 0..STEPS {
        let batch = jobs(i);
        let start = Instant::now();
        let rows = dev.decode_jobs(&batch)?;
        us.push(start.elapsed().as_micros());
        assert_eq!(rows.len(), B);
        outputs.extend(rows);
    }
    println!("decode_us={us:?}");
    let total = us.iter().sum::<u128>();
    us.sort();
    println!(
        "decode_total_us={total} tok_s={:.3} p50_us={} p95_us={}",
        (STEPS * B) as f64 * 1e6 / total as f64,
        us[119],
        us[227]
    );
    for output in outputs {
        assert_eq!((output.logits.len(), output.hidden.len()), (248320, 2048));
        for word in bits(output) {
            assert!(f32::from_bits(word).is_finite());
            file.write_all(&word.to_le_bytes())?;
        }
    }
    file.flush()?;
    println!("complete rows={} final_position={N}", STEPS * B);
    Ok(())
}
