//! CPU reference for rejecting a suffix and replacing it at the same addresses.
use ikarus_kv::*;

#[test]
fn rejected_rows_never_become_visible_again() {
    let good = Token::encode(&[[1.; DIM]; 2], &[[2.; DIM]; 2]).unwrap();
    let poison = Token::encode(&[[-5.; DIM]; 2], &[[-7.; DIM]; 2]).unwrap();
    for first in [60, 2044, 2048, 2051, 2108] {
        let mut s = Sequence::new(first + 8, usize::MAX, 0).unwrap();
        let id = s.generation();
        let mut pre = s.begin(id, 0, first).unwrap();
        for l in (3..40).step_by(4) {
            for p in 0..first {
                pre.append(l, p, &good).unwrap();
            }
        }
        pre.commit(first, first).unwrap();
        for n in 1..=8 {
            let pos = first + n;
            let mut batch = s.begin(id, pos - 1, 9 - n).unwrap();
            for l in (3..40).step_by(4) {
                batch.append(l, pos - 1, &good).unwrap();
                for p in pos..first + 8 {
                    batch.append(l, p, &poison).unwrap();
                }
                let count = (pos / 4).min(TOP_K);
                let mut ids: Vec<_> = ((pos / 4 - count) as u32..(pos / 4) as u32).collect();
                assert!(batch.select(l, pos - 1, &ids).is_ok());
                ids[count - 1] = (pos / 4) as u32;
                assert!(matches!(
                    batch.select(l, pos - 1, &ids),
                    Err(Error::InvalidSelection)
                ));
            }
            batch.commit(1, pos).unwrap();
            let ids: Vec<_> = (0..pos / 4).rev().take(TOP_K).map(|i| i as u32).collect();
            for l in (3..40).step_by(4) {
                let view = s.select(l, &ids).unwrap();
                let newest = view.groups().next().unwrap().2;
                for t in 0..4 {
                    assert_eq!(newest.token(t).as_ref(), Some(&good));
                }
                assert_eq!(view.tail_tokens().len(), pos % 4);
                assert!(view.tail_tokens().all(|t| t == good));
            }
        }
    }
}
