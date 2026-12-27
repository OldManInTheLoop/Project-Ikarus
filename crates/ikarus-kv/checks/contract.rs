//! Cross-crate CPU audit. Run via checks/contract.sh, independent of product dependencies.
use ikarus_kv::{DIM, Sequence, TOKEN_BYTES, Token};
use ikarus_prefill::qsa::Selector;

fn main() {
    let mut cache = Sequence::new(32768, usize::MAX, ()).unwrap();
    let mut w = cache.begin(cache.generation(), 0, 32768).unwrap();
    let t = Token::encode(&[[1.; DIM]; 2], &[[0.; DIM]; 2]).unwrap();
    for i in 0..32768 {
        w.append(3, i, &t).unwrap();
    }
    let mut selector = Selector::default();
    let mut errors = 0;
    for p in [
        0usize, 2, 3, 4, 7, 2046, 2047, 2048, 2050, 2051, 2052, 32757, 32767,
    ] {
        let scores: Vec<_> = (0..=(p / 4)).map(|g| g as f32).collect();
        let ids = selector.select(p, |i| scores[i as usize]).unwrap();
        let v = w.select(3, p, ids).unwrap();
        let d = ikarus_decode::select_causal_groups(p as u32, &scores).unwrap();
        let tail = v.tail().len() / TOKEN_BYTES;
        let accepted = w.select(3, p, &d.selected_group_ids).is_ok();
        let ok = accepted && d.selected_group_ids == ids && d.tail_tokens as usize == tail;
        println!(
            "pos={p} prefill={}+{tail} decode={}+{} kv_accepts_decode_ids={accepted} agree={ok}",
            ids.len(),
            d.selected_group_ids.len(),
            d.tail_tokens
        );
        errors += usize::from(!ok);
    }
    // Same mathematical zero must not alter the top-512 tie break.
    let mut scores = [-0.0; 513];
    scores[512] = 0.0;
    let ids = selector.select(2052, |i| scores[i as usize]).unwrap();
    let d = ikarus_decode::select_causal_groups(2052, &scores).unwrap();
    let agree = d.selected_group_ids == ids;
    println!("signed_zero_agree={agree}");
    errors += usize::from(!agree);
    if errors > 0 {
        std::process::exit(1)
    }
}
