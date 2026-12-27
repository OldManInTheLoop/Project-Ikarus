//! Manual B70 probe. Run only with the coordinated device window.
use ikarus_engine::engine::{Engine, Mode, Output, resident::Resident};
use ikarus_loader::model::{LoadOptions, Model};
use std::time::Instant;

const C: usize = 512;
fn finish(dev: &mut Resident<'_>, ids: &[u32], start: usize) -> Output {
    for i in (start..ids.len()).step_by(C) {
        let end = (i + C).min(ids.len());
        if let Some(out) = dev.run(0, i, &ids[i..end], end == ids.len(), None).unwrap() {
            assert_eq!(end, ids.len());
            return out;
        }
    }
    panic!("missing logits")
}
fn bits(out: Output) -> Vec<u32> {
    out.logits
        .into_iter()
        .chain(out.hidden)
        .map(|x| {
            assert!(x.is_finite());
            x.to_bits()
        })
        .collect()
}
fn main() {
    let mut opts = LoadOptions::new(std::env::args().nth(1).expect("GGUF shard"));
    opts.releasable_experts = true;
    let model = Model::load(&opts).unwrap();
    let mut dev = Resident::new(Engine::new(&model, C, 4096, Mode::Fast).unwrap(), 1).unwrap();
    let original: Vec<u32> = (1000..3561).collect();
    let cut = (original.len() - 1) / C * C;
    for i in (0..cut).step_by(C) {
        dev.run(0, i, &original[i..i + C], false, None).unwrap();
    }
    let t = Instant::now();
    let frame = dev.save(0, cut, 128 << 20).unwrap();
    println!(
        "checkpoint={} bytes={} save_us={}",
        cut,
        frame.bytes(),
        t.elapsed().as_micros()
    );
    finish(&mut dev, &original, cut);
    for suffix in [1, 17, 513] {
        let mut ids = original[..cut].to_vec();
        ids.extend(5000..5000 + suffix);
        let t = Instant::now();
        let cold = finish(&mut dev, &ids, 0);
        let cold_us = t.elapsed().as_micros();
        let cold_next = dev.decode_jobs(&[(0, ids.len(), 1234)]).unwrap().remove(0);
        dev.run(0, 0, &[7, 8, 9], true, None).unwrap();
        let t = Instant::now();
        dev.load(0, &frame).unwrap();
        let restore_us = t.elapsed().as_micros();
        let warm = finish(&mut dev, &ids, cut);
        let warm_us = t.elapsed().as_micros();
        let warm_next = dev.decode_jobs(&[(0, ids.len(), 1234)]).unwrap().remove(0);
        assert!(bits(cold) == bits(warm) && bits(cold_next) == bits(warm_next));
        println!(
            "suffix={suffix} cold_us={cold_us} restore_us={restore_us} warm_incl_restore_us={warm_us} bits=ok"
        );
    }
}
