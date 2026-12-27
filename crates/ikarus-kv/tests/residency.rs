//! CPU backing store versus an independently allocated small hot tier.
use ikarus_kv::*;

fn pattern(i: usize) -> Token {
    Token::encode(&[[i as f32; DIM]; HEADS], &[[-(i as f32); DIM]; HEADS]).unwrap()
}

fn history(offset: usize, n: usize) -> Sequence {
    let mut s = Sequence::new(n, Sequence::<()>::bytes_for(n).unwrap(), ()).unwrap();
    let mut b = s.begin(s.generation(), 0, n).unwrap();
    for l in (3..40).step_by(4) {
        for p in 0..n {
            b.append(l, p, &pattern(offset + l + p)).unwrap();
        }
    }
    b.commit(n, ()).unwrap();
    s
}

#[test]
fn reload_exactly_in_order() {
    let a = history(0, 19);
    let b = history(100, 19);
    let mut pool = Pool::new(Mirror::new(GROUP_BYTES * 2).unwrap()).unwrap();
    for (seq, offset) in [(&a, 0), (&b, 100), (&a, 0)] {
        let sel = seq.select(7, &[3, 1, 0, 2]).unwrap();
        let mut seen = Vec::new();
        pool.visit(&sel, |store, tile| {
            assert_eq!(tile.len(), 2);
            for item in tile {
                for j in 0..4 {
                    assert_eq!(
                        store.get(item.slot).token(j),
                        Some(pattern(offset + 7 + item.group as usize * 4 + j))
                    );
                }
                seen.push(item.group);
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, [3, 1, 0, 2]);
        assert_eq!(sel.tail().len(), 3 * TOKEN_BYTES);
        assert_eq!(&sel.tail()[..TOKEN_BYTES], pattern(offset + 23).bytes());
    }
    assert_eq!(pool.stats().uploads, 12);
    assert_eq!(pool.stats().evictions, 10);
}

#[test]
fn resident_tile_protected() {
    let s = history(0, 12);
    let mut pool = Pool::new(Mirror::new(GROUP_BYTES * 2).unwrap()).unwrap();
    for ids in [[0, 1, 2], [0, 1, 2]] {
        pool.visit(&s.select(3, &ids).unwrap(), |store, tile| {
            for r in tile {
                assert_eq!(
                    store.get(r.slot).token(0),
                    Some(pattern(3 + 4 * r.group as usize))
                );
            }
            Ok(())
        })
        .unwrap();
    }
    // Group 1 survives the first miss of the second pass because the tile pins it.
    assert_eq!(pool.stats().hits, 1);
    assert_eq!(pool.stats().uploads, 5);
}

struct Faulty {
    data: Mirror,
    calls: usize,
}
impl Store for Faulty {
    fn capacity(&self) -> usize {
        1
    }
    fn upload(&mut self, slot: usize, group: &Group) -> Result<(), Error> {
        self.calls += 1;
        self.data.upload(slot, group)?;
        if self.calls == 2 {
            return Err(Error::Transfer);
        }
        Ok(())
    }
}

#[test]
fn failed_upload_invalidates_victim() {
    let s = history(0, 8);
    let view = s.select(3, &[0, 1]).unwrap();
    let mut p = Pool::new(Faulty {
        data: Mirror::new(GROUP_BYTES).unwrap(),
        calls: 0,
    })
    .unwrap();
    assert_eq!(p.visit(&view, |_, _| Ok(())), Err(Error::Transfer));
    p.visit(&view, |d, t| {
        assert_eq!(
            d.data.get(0).token(0),
            Some(pattern(3 + t[0].group as usize * 4))
        );
        Ok(())
    })
    .unwrap();
    assert_eq!(p.stats().failures, 1);
    assert_eq!(p.stats().hits, 0);
    assert_eq!(p.stats().uploads, 3);
}

#[test]
#[ignore = "explicit RAM stress run, about 10.36 GiB for eight full clients"]
fn eight_full_contexts() {
    // Compact deterministic oracle with unique amplitudes per client and layer.
    let n = MAX_CONTEXT;
    let bytes = Sequence::<()>::bytes_for(n).unwrap();
    let mut clients = Vec::new();
    for c in 0..8 {
        let mut s = Sequence::new(n, bytes, ()).unwrap();
        let mut b = s.begin(s.generation(), 0, n).unwrap();
        for layer in (3..40).step_by(4) {
            let tokens: Vec<_> = (0..257)
                .map(|i| pattern(1 + layer + 40 * c + 320 * i))
                .collect();
            for pos in 0..n {
                b.append(layer, pos, &tokens[pos % 257]).unwrap();
            }
        }
        b.commit(n, ()).unwrap();
        clients.push(s);
    }
    let mut pool = Pool::new(Mirror::new(GROUP_BYTES * 64).unwrap()).unwrap();
    let mut checked = 0;
    for (c, s) in clients.iter().enumerate() {
        for l in (3..40).step_by(4) {
            let expected: Vec<_> = (0..257)
                .map(|i| pattern(1 + l + 40 * c + 320 * i))
                .collect();
            // Sweep every stored group in 128 disjoint synthetic top-k lists.
            for shift in 0..128 {
                let ids: [u32; 512] = std::array::from_fn(|j| (j * 128 + shift) as u32);
                let v = s.select(l, &ids).unwrap();
                pool.visit(&v, |store, tile| {
                    for r in tile {
                        for (i, t) in store
                            .get(r.slot)
                            .bytes()
                            .as_chunks::<TOKEN_BYTES>()
                            .0
                            .iter()
                            .enumerate()
                        {
                            assert_eq!(t, expected[(r.group as usize * 4 + i) % 257].bytes());
                            checked += 1;
                        }
                    }
                    Ok(())
                })
                .unwrap();
            }
        }
    }
    assert_eq!(checked, 8 * 10 * n);
    assert_eq!(pool.stats().bytes(), (checked * TOKEN_BYTES) as u128);
    println!(
        "clients=8 visible={n} layers=10 host_bytes={} checked_tokens_by_layer={checked} refill_bytes={} stats={:?}",
        bytes * 8,
        pool.stats().bytes(),
        pool.stats()
    );
}

#[test]
fn failed_batch_never_publishes_partial_slots() {
    // The mock writes then fails on the second group. Both mappings must be absent.
    struct Two(Faulty);
    impl Store for Two {
        fn capacity(&self) -> usize {
            2
        }
        fn upload(&mut self, i: usize, g: &Group) -> Result<(), Error> {
            self.0.upload(i, g)
        }
    }
    let s = history(0, 8);
    let view = s.select(3, &[0, 1]).unwrap();
    let mut p = Pool::new(Two(Faulty {
        data: Mirror::new(2 * GROUP_BYTES).unwrap(),
        calls: 0,
    }))
    .unwrap();
    assert_eq!(
        p.visit(&view, |_, _| panic!("uncommitted tile")),
        Err(Error::Transfer)
    );
    p.visit(&view, |d, t| {
        for r in t {
            assert_eq!(
                d.0.data.get(r.slot).token(0),
                Some(pattern(3 + r.group as usize * 4))
            );
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(p.stats().hits, 0);
    assert_eq!(p.stats().uploads, 2);
    assert_eq!(p.stats().failures, 1);
}
