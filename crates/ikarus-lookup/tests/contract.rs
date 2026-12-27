use ikarus_lookup::{Error, Lookup, MAX_TOKENS};

// No hash table. Scan all previous positions backwards and consider only
// the newest four occurrences, even when some are too close.
fn scan(h: &[u32], cap: usize) -> Option<(usize, usize, &[u32])> {
    let n = h.len();
    if n < 8 || cap == 0 {
        return None;
    }
    let mut best = None;
    for end in (4..n).rev().filter(|&e| h[e - 4..e] == h[n - 4..]).take(4) {
        if n - end < 4 {
            continue;
        }
        let len = h[..end]
            .iter()
            .rev()
            .zip(h.iter().rev())
            .take(16)
            .take_while(|(a, b)| a == b)
            .count();
        if best.is_none_or(|(e, l, _)| len > l || (len == l && n - e < 8)) {
            best = Some((end, len, &h[end..n.min(end + cap.min(7))]));
        }
    }
    best
}

fn assert_same(l: &Lookup, h: &[u32], limit: usize) {
    assert_eq!(l.anchor(), h.last().copied());
    assert_eq!(l.confirmed_len(), h.len());
    for cap in [0, 1, 3, 7, usize::MAX] {
        let got = l.proposal(cap).map(|p| (p.source, p.matched, p.drafts));
        assert_eq!(got, scan(h, cap.min(limit - h.len())));
        assert_eq!(l.propose(cap), got.map_or(&[][..], |p| p.2));
    }
}

#[test]
fn all_binary_prefixes_and_append_boundaries() {
    for bits in 0u32..4096 {
        let ids: Vec<_> = (0..12).map(|i| (bits >> i) & 1).collect();
        let mut l = Lookup::new(20).unwrap();
        for (i, &id) in ids.iter().enumerate() {
            l.append(i, &[id]).unwrap();
            assert_same(&l, &ids[..=i], 20);
        }
        for split in 0..=ids.len() {
            let mut b = Lookup::new(20).unwrap();
            b.append(0, &ids[..split]).unwrap();
            b.append(split, &ids[split..]).unwrap();
            assert_eq!(l.proposal(7), b.proposal(7));
        }
    }
}

#[test]
fn long_repeat_uses_four_positions_and_sixteen_tokens() {
    let mut l = Lookup::new(MAX_TOKENS).unwrap();
    let history = vec![u32::MAX; MAX_TOKENS - 7];
    l.append(0, &history).unwrap();
    let p = l.proposal(7).unwrap();
    assert_eq!(
        (p.source, p.matched, p.drafts.len()),
        (history.len() - 4, 16, 4)
    );
    assert_same(&l, &history, MAX_TOKENS);
}

#[test]
fn failure_is_atomic_and_context_caps_drafts() {
    assert!(Lookup::new(0).is_err());
    assert!(Lookup::new(MAX_TOKENS + 1).is_err());
    let mut l = Lookup::new(10).unwrap();
    let mut h = vec![1, 2, 3, 4, 1, 2, 3, 4];
    l.append(0, &h).unwrap();
    assert_eq!(l.propose(7), [1, 2]);
    for bad in [0, 7, 9, usize::MAX] {
        assert_eq!(
            l.append(bad, &[9]),
            Err(Error::Position {
                expected: 8,
                actual: bad
            })
        );
    }
    assert_eq!(l.append(8, &[9, 9, 9]), Err(Error::ContextFull));
    assert_same(&l, &h, 10);
    l.append(8, &[1, 2]).unwrap();
    h.extend([1, 2]);
    assert_same(&l, &h, 10);
}

#[test]
fn b1_and_b8_confirm_only_target_prefix_including_new_anchor() {
    for width in [1, 8] {
        let mut streams: Vec<_> = (0..width)
            .map(|s| {
                let h = vec![
                    1,
                    2,
                    3,
                    4,
                    10 + s,
                    20 + s,
                    30 + s,
                    40 + s,
                    50 + s,
                    60 + s,
                    70 + s,
                    1,
                    2,
                    3,
                    4,
                ];
                let mut lookup = Lookup::new(128).unwrap();
                lookup.append(0, &h).unwrap();
                (lookup, h)
            })
            .collect();
        for epoch in 0..8 {
            for row in 0..width {
                let slot = (row + epoch) % width;
                let (lookup, h) = &mut streams[slot as usize];
                let pos = h.len() - 1;
                let offered = lookup.propose(7).to_vec();
                if epoch == 0 {
                    assert_eq!(offered[0], 10 + slot);
                }
                // An aborted attempt, then the identical request.
                assert_same(lookup, h, 128);
                assert_eq!(lookup.propose(7), offered);
                let accepted = if width == 1 {
                    2.min(offered.len())
                } else {
                    (slot as usize).min(offered.len())
                };
                let mut top = offered[..accepted].to_vec();
                top.push(1000 + epoch * 10 + slot);
                // Engine accept(n) consumed the previous anchor and n-1 drafts.
                let n = accepted + 1;
                lookup.append(pos + 1, &top[..n]).unwrap();
                h.extend(&top[..n]);
                assert_eq!(lookup.confirmed_len(), pos + n + 1);
                assert_same(lookup, h, 128);
            }
        }
        let next = Lookup::new(128).unwrap();
        assert_same(&next, &[], 128);
    }
}
