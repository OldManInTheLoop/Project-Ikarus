use std::time::Instant;

use ikarus_sampler::{SamplingParams, sample};

fn logits() -> Vec<f32> {
    // 248_320 logits, deterministic spread similar to a raw LM-head row.
    let mut state = 0x9e3779b97f4a7c15u64;
    let mut values = Vec::with_capacity(248_320);
    for index in 0..248_320u32 {
        state ^= state << 7;
        state ^= state >> 9;
        state ^= state << 8;
        let unit = (state >> 11) as f32 / (1u64 << 53) as f32;
        let centered = unit * 2.0 - 1.0;
        values.push(centered * 12.0 - index as f32 * 0.000001);
    }
    values
}

fn run(name: &str, params: SamplingParams, logits: &[f32], history: &[u32]) {
    let iterations = 200;
    let start = Instant::now();
    let mut last = 0u32;
    for index in 0..iterations {
        last = sample(logits, &params, history, 0x1234, index, None)
            .expect("sampling")
            .token;
    }
    let elapsed = start.elapsed();
    println!(
        "{name}: {:.3} ms/token (last {last})",
        elapsed.as_secs_f64() * 1000.0 / iterations as f64
    );
}

fn main() {
    let logits = logits();
    let history: Vec<u32> = (0..128).collect();
    run(
        "greedy",
        SamplingParams {
            temperature: 0.0,
            ..Default::default()
        },
        &logits,
        &history,
    );
    run(
        "top_p=0.95 T=0.7",
        SamplingParams {
            temperature: 0.7,
            top_p: 0.95,
            ..Default::default()
        },
        &logits,
        &history,
    );
    run(
        "top_k=40 T=0.7",
        SamplingParams {
            temperature: 0.7,
            top_k: 40,
            ..Default::default()
        },
        &logits,
        &history,
    );
    run(
        "top_p=0.95 min_p=0.05 penalties T=0.7",
        SamplingParams {
            temperature: 0.7,
            top_p: 0.95,
            min_p: 0.05,
            presence_penalty: 0.3,
            frequency_penalty: 0.2,
            repetition_penalty: 1.05,
            penalty_last_n: 64,
            ..Default::default()
        },
        &logits,
        &history,
    );
}
