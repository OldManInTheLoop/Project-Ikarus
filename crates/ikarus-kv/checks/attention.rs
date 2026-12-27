//! Compare the same compressed K/V with and without forced host reload.
use ikarus_kv::*;
use ikarus_prefill::{attention::attend, qsa::Selector};
fn main() {
    let n = 2055;
    let source: Vec<_> = (0..n)
        .map(|p| {
            let x: Heads = std::array::from_fn(|h| {
                std::array::from_fn(|d| ((p * 13 + h * 7 + d * 5) as f32).sin())
            });
            let y: Heads = std::array::from_fn(|h| {
                std::array::from_fn(|d| ((p * 3 + h * 11 + d) as f32).cos())
            });
            Token::encode(&x, &y).unwrap()
        })
        .collect();
    let mut seq = Sequence::new(n, usize::MAX, ()).unwrap();
    let mut b = seq.begin(seq.generation(), 0, n).unwrap();
    for (pos, t) in source.iter().enumerate() {
        b.append(3, pos, t).unwrap();
    }
    let mut pre = Selector::default();
    let mut cache = Pool::new(Mirror::new(7 * GROUP_BYTES).unwrap()).unwrap();
    let q = std::array::from_fn(|h| std::array::from_fn(|d| ((h * 17 + d) as f32).sin()));
    let gate = std::array::from_fn(|h| [h as f32 - 4.; DIM]);
    for p in [0, 3, 2050, 2051, 2054] {
        let ids = pre.select(p, |g| g as f32).unwrap();
        let view = b.select(3, p, ids).unwrap();
        let mut loaded = Vec::new();
        cache
            .visit_tokens(&view, |pos, t| {
                assert_eq!(source[pos], *t);
                loaded.push((pos, t.decode()));
            })
            .unwrap();
        let expected: Vec<_> = ids
            .iter()
            .flat_map(|&g| 4 * g as usize..4 * g as usize + 4)
            .chain((p + 1) / 4 * 4..p + 1)
            .collect();
        assert!(loaded.iter().map(|x| x.0).eq(expected.iter().copied()));
        let direct: Vec<_> = expected.iter().map(|&i| source[i].decode()).collect();
        for h in 0..HEADS {
            let a = attend(&q, &gate, direct.iter().map(|x| (&x[h], &x[h + 2]))).unwrap();
            let z = attend(&q, &gate, loaded.iter().map(|(_, x)| (&x[h], &x[h + 2]))).unwrap();
            assert!(
                a.iter()
                    .flatten()
                    .zip(z.iter().flatten())
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            );
        }
        println!(
            "pos={p} tokens={} heads=16 bitwise_equal=true",
            loaded.len()
        );
    }
    println!("{:?}", cache.stats());
}
