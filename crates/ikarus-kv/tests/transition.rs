//! Prefill, causal verify, rollback and stale scheduler jobs.
use ikarus_kv::*;

fn token(i: usize) -> Token {
    Token::encode(&[[i as f32; DIM]; 2], &[[-(i as f32); DIM]; 2]).unwrap()
}

#[test]
fn verify_is_causal_and_rejects_suffix() {
    let mut s = Sequence::new(16, usize::MAX, 0).unwrap();
    let gen_id = s.generation();
    let mut pre = s.begin(gen_id, 0, 7).unwrap();
    for l in (3..40).step_by(4) {
        for p in 0..7 {
            pre.append(l, p, &token(p + l)).unwrap();
        }
        // Future writes are present but invisible to this query.
        let first = pre.select(l, 0, &[]).unwrap();
        assert_eq!(first.tail(), token(l).bytes());
        assert!(matches!(
            pre.select(l, 2, &[0]),
            Err(Error::InvalidSelection)
        ));
    }
    pre.commit(7, 7).unwrap();
    let mut verify = s.begin(gen_id, 7, 5).unwrap();
    for p in 7..12 {
        for l in (3..40).step_by(4) {
            verify.append(l, p, &token(p + l)).unwrap();
        }
    }
    let q = verify.select(3, 8, &[1, 0]).unwrap();
    assert_eq!(q.groups().next().unwrap().2.token(3), Some(token(10)));
    assert_eq!(q.tail(), token(11).bytes());
    assert!(matches!(
        verify.select(3, 8, &[0, 0]),
        Err(Error::InvalidSelection)
    ));
    assert!(matches!(
        verify.select(3, 8, &[0, 2]),
        Err(Error::InvalidSelection)
    ));
    let retired = verify
        .select(3, 11, &[0, 1, 2])
        .unwrap()
        .groups()
        .last()
        .unwrap()
        .1;
    verify.commit(2, 9).unwrap();
    assert_eq!((s.visible(), *s.state()), (9, 9));
    let mut next = s.begin(gen_id, 9, 3).unwrap();
    for l in (3..40).step_by(4) {
        for p in 9..12 {
            next.append(l, p, &token(100)).unwrap();
        }
    }
    next.commit(3, 12).unwrap();
    let selection = s.select(3, &[0, 1, 2]).unwrap();
    let (_, new_id, group) = selection.groups().last().unwrap();
    assert_ne!(new_id, retired);
    assert_eq!(group.token(0), Some(token(11)));
    assert_eq!(group.token(1), Some(token(100)));
}

#[test]
fn abort_and_admission() {
    let budget = Sequence::<()>::bytes_for(4).unwrap();
    assert!(matches!(
        Sequence::new(4, budget - 1, ()),
        Err(Error::Budget)
    ));
    let mut s = Sequence::new(4, budget, ()).unwrap();
    let g = s.generation();
    assert!(matches!(s.begin(g, usize::MAX, 1), Err(Error::Position)));
    assert!(matches!(s.begin(g, 0, 5), Err(Error::Position)));
    assert!(matches!(s.begin(g + 1, 0, 4), Err(Error::Stale)));
    let mut b = s.begin(g, 0, 4).unwrap();
    assert_eq!(b.append(40, 0, &token(0)), Err(Error::InvalidLayer));
    assert_eq!(b.append(3, 1, &token(1)), Err(Error::Position));
    b.append(3, 0, &token(1)).unwrap();
    assert_eq!(b.commit(1, ()), Err(Error::Incomplete));
    assert_eq!(s.visible(), 0);
    {
        let mut b = s.begin(g, 0, 1).unwrap();
        b.append(3, 0, &token(2)).unwrap();
    }
    assert_eq!(s.select(3, &[]).unwrap().tail(), &[] as &[u8]);
    s.begin(g, 0, 1).unwrap().append(3, 0, &token(3)).unwrap();
}

#[test]
fn first_sparse_query() {
    let mut s = Sequence::new(2052, usize::MAX, ()).unwrap();
    let mut b = s.begin(s.generation(), 0, 2052).unwrap();
    let t = token(7);
    for pos in 0..2052 {
        b.append(39, pos, &t).unwrap();
    }
    let ids: Vec<_> = (1..513).rev().collect();
    assert!(matches!(
        b.select(39, 2050, &ids),
        Err(Error::InvalidSelection)
    ));
    let sel = b.select(39, 2051, &ids).unwrap();
    assert_eq!(sel.groups().len(), 512);
    assert_eq!(sel.groups().next().unwrap().0, 512);
    assert!(sel.tail().is_empty());
}

#[test]
fn packed_admission() {
    let t = token(3);
    assert_eq!(Token::from_packed(*t.bytes(), [0; 4]), Ok(t));
    assert_eq!(
        Token::from_packed(*t.bytes(), [0, 0, 1, 0]),
        Err(Error::InvalidNumber)
    );
    for pos in [0, 127, 256, 511] {
        let mut bad = *t.bytes();
        bad[pos] = 0x80;
        assert_eq!(Token::from_packed(bad, [0; 4]), Err(Error::InvalidNumber));
    }
    let mut bad = *t.bytes();
    bad[524..].fill(0);
    assert_eq!(Token::from_packed(bad, [0; 4]), Err(Error::InvalidNumber));
}

// A scheduler can leak a transaction without running its destructor. No stale suffix
// may satisfy a subsequent request for the same position and generation.
#[test]
fn forgotten_transaction_cannot_be_published() {
    let mut seq = Sequence::new(8, usize::MAX, ()).unwrap();
    let g = seq.generation();
    let mut b = seq.begin(g, 0, 4).unwrap();
    for l in (3..40).step_by(4) {
        for pos in 0..4 {
            b.append(l, pos, &token(42)).unwrap();
        }
    }
    std::mem::forget(b);
    let retry = seq.begin(g, 0, 4).unwrap();
    assert_eq!(retry.commit(4, ()), Err(Error::Incomplete));
    assert_eq!(seq.visible(), 0);
}

#[test]
fn impossible_budgets_return_errors() {
    assert!(matches!(Mirror::new(usize::MAX), Err(Error::Budget)));
    assert!(matches!(Mirror::new(GROUP_BYTES - 1), Err(Error::Budget)));
    assert!(matches!(
        Sequence::new(MAX_CONTEXT + 1, usize::MAX, ()),
        Err(Error::Budget)
    ));
    let need = Sequence::<()>::bytes_for(MAX_CONTEXT).unwrap();
    assert!(matches!(
        Sequence::new(MAX_CONTEXT, need - 1, ()),
        Err(Error::Budget)
    ));
}
