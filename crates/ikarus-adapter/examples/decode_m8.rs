//! Fixed inputs. Compare every GPU winner to the same mode's full output.
use ikarus_adapter::{Graph, Row, device::Resident};
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::model::{LoadOptions, Model};
use std::time::Instant;

fn top(r: &Row) -> (u32, u32) {
    assert!(r.logits.iter().chain(&r.hidden).all(|x| x.is_finite()));
    let i = (1..r.logits.len()).fold(0, |i, j| if r.logits[j] > r.logits[i] { j } else { i });
    (i as u32, r.logits[i].to_bits())
}

fn compare(a: &[Row], b: &[Row]) {
    assert_eq!(a.len(), b.len());
    let mut changed = 0;
    let mut max = 0f32;
    let mut kl = 0f64;
    for (r, s) in a.iter().zip(b) {
        let (i, u) = top(r);
        let (j, v) = top(s);
        changed += usize::from(i != j);
        let (mut x, mut y, mut diff) = (0., 0., 0.);
        for (&l, &m) in r.logits.iter().zip(&s.logits) {
            max = max.max((l - m).abs());
            let p = (l - f32::from_bits(u)) as f64;
            let q = (m - f32::from_bits(v)) as f64;
            x += p.exp();
            y += q.exp();
            diff += p.exp() * (p - q);
        }
        kl = kl.max(diff / x + (y / x).ln());
    }
    println!(
        "rows={} top_changed={changed} max_delta={max} kl_max={kl}",
        a.len()
    );
}

use ikarus_adapter::Adapter;
use ikarus_engine::engine::DecodeM8::*;
use ikarus_scheduler::{NewRequest, RequestEvent, VirtualClock};

// Include scheduling, sampling, commit and event delivery. Check generated IDs.
fn scheduled(mut d: Resident<'_>, policy: ikarus_engine::engine::DecodeM8) {
    d.set_decode_m8(policy);
    for w in [1, 4, 8] {
        let mut expected = vec![];
        for gpu in [false, true] {
            let mut a = Adapter::new(d)
                .unwrap()
                .with_batching(true)
                .with_gpu_greedy(gpu);
            let mut s = a.scheduler().unwrap();
            let owners: Vec<_> = (0..w)
                .map(|i| {
                    s.submit(NewRequest::new(i as u64, vec![3100 + i as u32; 64], 12), 0)
                        .unwrap()
                })
                .collect();
            let mut out = vec![vec![]; w];
            let mut times = vec![];
            for k in 1..=24 {
                let t = Instant::now();
                let done = a.tick(&mut s, &VirtualClock::new(k)).unwrap().is_none();
                for event in s.drain_events() {
                    match event {
                        RequestEvent::Token {
                            request_id, token, ..
                        } => {
                            out[owners.iter().position(|&id| id == request_id).unwrap()].push(token)
                        }
                        RequestEvent::Failed { error, .. } => panic!("{error:?}"),
                        _ => {}
                    }
                }
                if done {
                    break;
                }
                if k > 3 {
                    times.push(t.elapsed().as_micros());
                }
            }
            assert!(out.iter().all(|r| r.len() == 12));
            assert_eq!(times.len(), 9);
            if gpu {
                assert_eq!(out, expected)
            } else {
                expected = out
            }
            let mut sorted = times.clone();
            sorted.sort();
            println!(
                "scheduler B{w} gpu={gpu} us={times:?} median={} tok_s={:.2}",
                sorted[4],
                1e6 * w as f64 / sorted[4] as f64
            );
            d = a.into_graph();
        }
    }
}
fn main() {
    let mut args = std::env::args().skip(1);
    let mut opt = LoadOptions::new(args.next().expect("first shard"));
    opt.releasable_experts = true;
    let ctx: usize = args.next().unwrap_or("9".into()).parse().unwrap();
    let model = Model::load(&opt).unwrap();
    let mut e = Engine::new(&model, 512, 9216, Mode::Fast).unwrap();
    if ctx < 64 {
        e.mode = Mode::Decode;
    }
    let mut d = Resident::new(e, 8).unwrap().with_decode_gemv(true);
    let variant = args.next().unwrap_or_default();
    if variant.starts_with("scheduler") {
        scheduled(
            d,
            match variant.as_str() {
                "scheduler-all" => All,
                "scheduler-qkv" => Qkv,
                "scheduler" => Off,
                _ => panic!("unknown scheduler variant"),
            },
        );
        return;
    }
    println!(
        "context={ctx} split={:?}",
        std::env::var("IKARUS_ATT_SPLIT")
    );
    for w in [4usize, 8] {
        let mut base = vec![];
        let modes: &[_] = if variant == "select" {
            &[Off, Qkv, HcDown, Large]
        } else {
            &[Off, All]
        };
        for &m8 in modes {
            d.set_decode_m8(m8);
            let mut full = vec![];
            for greedy in [false, true] {
                for i in 0..w {
                    let ids = vec![3100 + i as u32; ctx + i];
                    for (k, chunk) in ids.chunks(512).enumerate() {
                        d.step(i, k * 512, chunk, k * 512 + chunk.len() == ids.len())
                            .unwrap();
                    }
                }
                let before = d.m8_calls();
                let mut times = vec![];
                let mut picks = vec![];
                for k in 0..9 {
                    let jobs: Vec<_> = (0..w)
                        .rev()
                        .map(|i| (i, ctx + i + k, 9000 + (i * 21 + k) as u32))
                        .collect();
                    let t = Instant::now();
                    let us = if greedy {
                        let got = d.decode_top1(&jobs).unwrap();
                        let us = t.elapsed().as_micros();
                        picks.extend(got.into_iter().map(|(id, v)| (id, v.to_bits())));
                        us
                    } else {
                        let rows = d.decode(&jobs).unwrap();
                        let us = t.elapsed().as_micros();
                        full.extend(rows);
                        us
                    };
                    if k >= 2 {
                        times.push(us)
                    }
                }
                let calls = d.m8_calls() - before;
                assert_eq!(calls > 0, m8 != Off);
                if greedy {
                    assert_eq!(picks.len(), w * 9);
                    for (r, p) in full.iter().zip(picks) {
                        assert_eq!(top(r), p)
                    }
                }
                let mut sorted = times.clone();
                sorted.sort();
                println!(
                    "B{w} m8={m8:?} greedy={greedy} calls={calls} us={times:?} median={} tok_s={:.2}",
                    sorted[3],
                    w as f64 * 1e6 / sorted[3] as f64
                );
            }
            if m8 != Off {
                compare(&base, &full)
            } else {
                base = full
            }
        }
    }
}
