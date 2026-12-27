//! Tempo des CPU-Kerns: Worker, Experten je Schicht und Token durchprobieren. Dauert rund 40 Sekunden und lastet CPU und RAM
//! aus, bremst also alles, was nebenher läuft. Ohne `messen` nur eine Funktionsprobe ohne Zeiten.
//! Aufruf: experts_bench MODELL.gguf [messen] [Schicht]
use ikarus_cpu::{kernel::{Fmt, K}, nano, pool::{Job, Model, Pool, physical_cores}};
use ikarus_loader::{Dataset, ggml::GgmlType as Ty};
use std::{fs::File, os::unix::fs::FileExt, time::{Duration, Instant}};

/// So viele Experten liegen im RAM, zusammen weit mehr als die 33 MB L3.
const POOL: usize = 256;

/// MXFP4 aus der Datei (je 32 Werte ein Exponent und 16 Bytes) in die Ablage der Engine: alle Halbbytes, dahinter die Exponenten.
fn split(e: &mut [u8]) {
    let raw = e.to_vec();
    let (w, ex) = e.split_at_mut(raw.len() / 17 * 16);
    for (i, b) in raw.chunks_exact(17).enumerate() {
        ex[i] = b[0];
        for j in 0..8 {
            w[i * 16 + j] = b[1 + 2 * j] & 15 | (b[2 + 2 * j] & 15) << 4;
            w[i * 16 + 8 + j] = b[1 + 2 * j] >> 4 | b[2 + 2 * j] & 0xF0;
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let real = a.get(2).is_some_and(|v| v == "messen");
    let layer: usize = a.get(3).map_or(20, |v| v.parse().unwrap());
    let ds = Dataset::open(&a[1]).unwrap();
    let tensor = |p: &str| ds.tensor(&format!("blk.{layer}.ffn_{p}_exps.weight"));
    let fmt = |t: Ty| match t { Ty::IQ2XXS => Fmt::Iq2Xxs, Ty::IQ2XS => Fmt::Iq2Xs, Ty::IQ2S => Fmt::Iq2S, Ty::IQ3XXS => Fmt::Iq3Xxs, Ty::IQ3S => Fmt::Iq3S,
        Ty::Q2_0 => Fmt::Q2, Ty::IQ4NL => Fmt::Iq4Nl, t => panic!("{t:?}") };
    let (up, down) = (tensor("up").unwrap(), tensor("down").unwrap());
    let model = if up.info.ty == Ty::MXFP4 { Model::Nano } else { Model::Flash(fmt(up.info.ty), fmt(down.info.ty)) };
    let size = model.bytes();
    let n = if real { POOL } else { 16 };
    let w: Vec<Vec<u8>> = [tensor("gate"), Some(up), Some(down)].into_iter().zip(size).map(|(t, s)| {
        let Some(t) = t else { return Vec::new() };
        let mut b = vec![0u8; n * s];
        File::open(&ds.shards[t.shard].path).unwrap().read_exact_at(&mut b, t.file_offset).unwrap();
        if model == Model::Nano { for e in b.chunks_exact_mut(s) { split(e); } }
        b
    }).collect();
    let bytes: usize = size.iter().sum();
    let k = if model == Model::Nano { nano::K } else { K };
    let x: Vec<Vec<f32>> = (0..4).map(|t| (0..k).map(|i| ((i * 7919 + t * 104729) % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
    let xs: Vec<&[f32]> = x.iter().map(|x| &x[..]).collect();
    let iq = ikarus_decode::pack_iq_tables_le();
    let cores = physical_cores();
    println!("Schicht {layer}: {model:?}, {:.2} MB je Experte, Kopie über PCIe gerechnet {:.0} µs (28 GB/s)", bytes as f64 / 1e6, bytes as f64 / 28e3);
    println!("Kerne: {cores:?}, der erste rechnet als Aufrufer mit");
    let quick = a.iter().any(|a| a == "kurz");
    let counts: Vec<usize> = if quick { vec![1, 8] } else if real { [1, 4, 6, 8, 12, 16, 20].into_iter().filter(|c| *c <= cores.len()).collect() } else { vec![2] };
    let mut out = vec![0f32; 16 * 4 * k];
    let mut at = 0;
    for threads in counts {
        let mut pool = Pool::new(&cores[1..threads], &iq, Duration::from_millis(2)).unwrap();
        for experts in if quick { vec![16usize] } else { vec![1, 4, 16] } {
            for tokens in [1usize, 4] {
                let mut times = Vec::new();
                let t0 = Instant::now();
                loop {
                    // Schrittweite teilerfremd zum Vorrat: Kein Experte kommt zurück, solange er noch im L3 liegen könnte.
                    let mut jobs: Vec<Job> = out.chunks_exact_mut(tokens * k).take(experts).map(|out| {
                        at = (at + 37) % n;
                        let p = |i: usize| &w[i][at * size[i]..][..size[i]];
                        Job { gate: p(0), up: p(1), down: p(2), x: &xs[..tokens], out }
                    }).collect();
                    let t1 = Instant::now();
                    pool.run(model, &mut jobs);
                    times.push(t1.elapsed().as_secs_f64() * 1e6 / experts as f64);
                    if !real || t0.elapsed() > Duration::from_millis(if quick { 400 } else { 900 }) { break; }
                }
                assert!(out[..experts * tokens * k].iter().all(|v| v.is_finite()));
                times.sort_by(f64::total_cmp);
                let us = times[times.len() / 2];
                if real { println!("{threads:>2} Threads, {experts:>2} Experten, {tokens} Token: {us:>7.1} µs je Experte, {:>5.1} GB/s", bytes as f64 / us / 1e3); }
            }
        }
    }
    println!("{}", if real { "fertig" } else { "Funktionsprobe bestanden, nichts gemessen" });
}
