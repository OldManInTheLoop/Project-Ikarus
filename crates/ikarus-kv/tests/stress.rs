//! Fixed independent per-client histories, shared hot tier and real concurrent workers.
use ikarus_kv::*;
use std::sync::{Arc, Barrier, Mutex};

fn worker(
    client: usize,
    steps: usize,
    barrier: &Barrier,
    pool: &Mutex<Pool<Mirror>>,
) -> [usize; 6] {
    let mut seed = 0xd3b58217u64 + client as u64;
    let mut rand = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as usize % n
    };
    // Position and layer are looked up separately. No packed group IDs in this oracle.
    let palette: Vec<_> = (0..2560)
        .map(|i| {
            let a = (1 + client * 2560 + i) as f32;
            Token::encode(&[[a; DIM], [-a; DIM]], &[[a * 2.; DIM], [a * 3.; DIM]]).unwrap()
        })
        .collect();
    let limit = 48;
    let fresh =
        || Sequence::new(limit, Sequence::<usize>::bytes_for(limit).unwrap(), 0usize).unwrap();
    let mut seq = fresh();
    let mut expected: Vec<usize> = Vec::new();
    let mut counts = [0; 6];
    barrier.wait();
    for step in 0..steps {
        let len = expected.len();
        let gen_id = seq.generation();
        if len == limit || rand(50) == 0 {
            seq = fresh();
            assert!(matches!(seq.begin(gen_id, 0, 1), Err(Error::Stale)));
            expected.clear();
            counts[0] += 1;
        } else if rand(3) == 0 {
            let layer = rand(10);
            let mut ids: Vec<_> = (0..(len / 4) as u32).collect();
            for i in 1..ids.len() {
                let j = rand(i + 1);
                ids.swap(i, j);
            }
            let view = seq.select(layer * 4 + 3, &ids).unwrap();
            let mut positions = ids
                .iter()
                .flat_map(|&g| 4 * g as usize..4 * g as usize + 4)
                .chain(len / 4 * 4..len);
            pool.lock()
                .unwrap()
                .visit_tokens(&view, |p, t| {
                    assert_eq!(Some(p), positions.next());
                    assert_eq!(
                        t.bytes(),
                        palette[expected[p] * 10 + layer].bytes(),
                        "client {client} step {step} pos {p}"
                    );
                    counts[5] += 1;
                })
                .unwrap();
            assert_eq!(positions.next(), None);
            counts[1] += 1;
        } else {
            let count = (1 + rand(7)).min(limit - len);
            let entries: [usize; 7] = std::array::from_fn(|_| rand(256));
            let mut batch = seq.begin(gen_id, len, count).unwrap();
            let layers = if rand(10) == 0 { rand(10) } else { 10 };
            for l in 0..layers {
                for (i, &id) in entries[..count].iter().enumerate() {
                    batch
                        .append(4 * l + 3, len + i, &palette[id * 10 + l])
                        .unwrap();
                }
            }
            if layers < 10 {
                assert_eq!(batch.commit(count, len + count), Err(Error::Incomplete));
                counts[2] += 1;
            } else if rand(4) == 0 {
                drop(batch);
                counts[3] += 1;
            } else {
                let keep = 1 + rand(count);
                batch.commit(keep, len + keep).unwrap();
                expected.extend_from_slice(&entries[..keep]);
                counts[4] += 1;
            }
        }
        assert_eq!(seq.visible(), expected.len());
        assert_eq!(*seq.state(), expected.len());
    }
    counts
}

fn concurrent(steps: usize) {
    let pool = Arc::new(Mutex::new(
        Pool::new(Mirror::new(13 * GROUP_BYTES).unwrap()).unwrap(),
    ));
    let barrier = Arc::new(Barrier::new(8));
    let joins: Vec<_> = (0..8)
        .map(|c| {
            let p = Arc::clone(&pool);
            let b = Arc::clone(&barrier);
            std::thread::spawn(move || worker(c, steps, &b, &p))
        })
        .collect();
    let mut sum = [0usize; 6];
    for j in joins {
        for (total, count) in sum.iter_mut().zip(j.join().unwrap()) {
            *total += count;
        }
    }
    assert_eq!(sum[..5].iter().sum::<usize>(), steps * 8);
    assert!(sum.iter().all(|&v| v > 0));
    println!(
        "clients=8 steps={} resets={} reads={} incomplete={} aborted={} commits={} tokens_checked={}",
        steps * 8,
        sum[0],
        sum[1],
        sum[2],
        sum[3],
        sum[4],
        sum[5]
    );
}

#[test]
fn concurrent_smoke() {
    concurrent(256);
}
#[test]
#[ignore = "two million operations, run in release mode"]
fn two_million() {
    concurrent(250000);
}
