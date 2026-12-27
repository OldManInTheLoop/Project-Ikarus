//! Only look at committed tokens of this answer. A speculative draft, another
//! slot or a cached prompt must never contribute to a repetition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Observe,
    Abort,
}

impl Mode {
    pub(crate) fn configured() -> Self {
        match std::env::var("IKARUS_LOOP_GUARD").as_deref() {
            Ok("0" | "off") => Self::Off,
            Ok("observe") => Self::Observe,
            _ => Self::Abort,
        }
    }
}

/// Check every 16 tokens using the existing output buffer. Exact comparisons
/// avoid hash collisions. Require both a long span and many consecutive copies.
pub(crate) fn period(ids: &[u32]) -> Option<usize> {
    let n = ids.len();
    if n < 512 || n % 16 != 0 {
        return None;
    }
    (1..=128.min(n / 16)).find(|&p| {
        let span = 512.max(16 * p);
        ids[n - 1] == ids[n - 1 - p] && ids[n - span..n - p] == ids[n - span + p..]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calc_and_long_blocks() {
        for size in [1, 3, 8, 31, 64, 128] {
            let mut ids = vec![999; 13];
            ids.extend((0..size).cycle().take(4096));
            let hit = (1..=ids.len()).find_map(|i| period(&ids[..i]).map(|p| (i, p)));
            let span = 512.max(16 * size as usize);
            assert_eq!(hit, Some(((13 + span).next_multiple_of(16), size as usize)));
        }
    }

    #[test]
    fn short_repetitions_and_changing_rows_do_not_trigger() {
        let ids: Vec<u32> = (0..500).flat_map(|i| [0, 1, 2, 3, 4, 5, i]).collect();
        assert!((0..=ids.len()).all(|n| period(&ids[..n]).is_none()));
        assert_eq!(period(&[1; 511]), None);
        let mut almost = [1; 512];
        almost[250] = 2;
        assert_eq!(period(&almost), None);
        let plan: Vec<_> = (0..128).cycle().take(128 * 15).collect();
        assert_eq!(period(&plan), None);
    }
}
