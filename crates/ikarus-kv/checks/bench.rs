//! Single-core replay of deterministic QSA requests. Reads touch all transferred bytes.
use ikarus_kv::*;
use std::{hint::black_box, time::Instant};
fn rss() -> usize {
    let s = std::fs::read_to_string("/proc/self/status").unwrap();
    s.lines()
        .find(|s| s.starts_with("VmRSS:"))
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap()
}
fn main() {
    let bytes = Sequence::<()>::bytes_for(MAX_CONTEXT).unwrap();
    let before = rss();
    let mut s = Sequence::new(MAX_CONTEXT, bytes, ()).unwrap();
    let mut b = s.begin(s.generation(), 0, MAX_CONTEXT).unwrap();
    let palette: Vec<_> = (0..257)
        .map(|i| Token::encode(&[[i as f32; DIM]; 2], &[[-(i as f32); DIM]; 2]).unwrap())
        .collect();
    let start = Instant::now();
    for l in (3..40).step_by(4) {
        for p in 0..MAX_CONTEXT {
            b.append(l, p, &palette[(l + p) % 257]).unwrap();
        }
    }
    b.commit(MAX_CONTEXT, ()).unwrap();
    println!(
        "host_bytes={bytes} rss_delta_KiB={} append_ms={:.2}",
        rss() - before,
        start.elapsed().as_secs_f64() * 1000.
    );
    for mode in ["hot", "stream", "stride", "mixed"] {
        let mut pool = Pool::new(Mirror::new(1024 * GROUP_BYTES).unwrap()).unwrap();
        let trace: Vec<[u32; 512]> = (0..128)
            .map(|i| {
                std::array::from_fn(|j| {
                    let j = j as u32;
                    match mode {
                        "hot" => j,
                        "stride" => j * 128 + i,
                        "mixed" if j < 448 => j,
                        "mixed" => 512 + i * 64 + j - 448,
                        _ => i * 512 + j,
                    }
                })
            })
            .collect();
        let mut times = Vec::new();
        let mut checksum = 0u64;
        for _ in 0..5 {
            let t = Instant::now();
            for ids in &trace {
                let v = s.select(3, ids).unwrap();
                pool.visit(&v, |d, tile| {
                    for r in tile {
                        let data = black_box(d.get(r.slot).bytes());
                        checksum += data.iter().map(|&x| x as u64).sum::<u64>();
                    }
                    Ok(())
                })
                .unwrap();
            }
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(f64::total_cmp);
        let m = pool.stats();
        println!(
            "{mode} median_ms={:.3} min_ms={:.3} max_ms={:.3} effective_MiB_s={:.1} hits={} uploads={} checksum={checksum}",
            times[2],
            times[0],
            times[4],
            65536. * GROUP_BYTES as f64 / 1048576. * 1000. / times[2],
            m.hits,
            m.uploads
        );
    }
}
