use ikarus_prefill::{Error, MAX_TOKENS, Prompt, VOCAB, qsa::*};

#[test]
fn full_context_no_truncation_or_padding_commit() {
    let ids = vec![7; 255_619];
    let prompt = Prompt::new(27, 0, &ids, 4096, MAX_TOKENS).unwrap();
    let mut cursor = 0;
    let mut finals = vec![];
    while let Some(b) = prompt.block(cursor, 4096).unwrap() {
        assert_eq!(b.start(), cursor);
        assert_eq!(b.generation(), 27);
        assert!(b.padded_rows().is_multiple_of(8));
        if let Some(row) = b.logits_row() {
            finals.push(b.start() + row);
        }
        cursor = b.end();
    }
    assert_eq!(cursor, ids.len());
    assert_eq!(finals, [255_618]);
    assert!(matches!(
        Prompt::new(27, 0, &ids, 6526, MAX_TOKENS),
        Err(Error::Context)
    ));
}

#[test]
fn invalid_inputs_and_replay() {
    assert!(matches!(
        Prompt::new(1, usize::MAX, &[1], 1, 8),
        Err(Error::Context)
    ));
    assert!(matches!(
        Prompt::new(1, 3, &[2, VOCAB], 1, 8),
        Err(Error::InvalidId(4))
    ));
    let p = Prompt::new(1, 3, &[0, 1, 2, 3, 4], 1, 9).unwrap();
    assert!(matches!(p.block(3, 0), Err(Error::NoBudget)));
    assert!(matches!(p.block(2, 1), Err(Error::BadPosition)));
    assert!(matches!(p.block(9, 1), Err(Error::BadPosition)));
    assert_eq!(p.block(3, 2).unwrap().unwrap().ids(), &[0, 1]);
    assert_eq!(p.block(3, 4).unwrap().unwrap().ids(), &[0, 1, 2, 3]);
    assert_eq!(p.block(7, 8).unwrap().unwrap().logits_row(), Some(0));
}

#[test]
fn selection_against_full_sort() {
    let mut selector = Selector::default();
    for visible in [
        1, 3, 4, 2047, 2048, 2051, 2052, 4095, 4096, 4097, 8196, 32758, 255619, MAX_TOKENS,
    ] {
        let rank = |id: u32| id.wrapping_mul(2654435761) % 709;
        let mut oracle: Vec<_> = (0..(visible / 4) as u32).collect();
        oracle.sort_by_key(|&i| (std::cmp::Reverse(rank(i)), i));
        oracle.truncate(512);
        oracle.sort_unstable();
        let mut calls = 0;
        let selected = selector
            .select(visible - 1, |i| {
                assert!(i < (visible / 4) as u32);
                calls += 1;
                rank(i) as f32
            })
            .unwrap();
        assert_eq!(selected, oracle);
        assert_eq!(calls, if visible <= 2051 { 0 } else { visible / 4 });
        assert_eq!(
            4 * selected.len() + visible % 4,
            visible.min(2048 + visible % 4)
        );
    }
}

#[test]
fn failed_selection_does_not_poison_next_query() {
    let mut s = Selector::default();
    assert_eq!(s.select(MAX_TOKENS, |_| 0.), Err(Error::BadPosition));
    assert_eq!(
        s.select(4099, |i| if i == 1024 { f32::NAN } else { 1. }),
        Err(Error::NonFinite)
    );
    let ids = s
        .select(2051, |i| if i % 2 == 0 { 0. } else { -0. })
        .unwrap();
    assert!(ids.iter().copied().eq(0..512));
}
