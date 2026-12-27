//! CPU layout and storage experiment only. Input is already rounded to half bits.
#[cfg(test)]
use ikarus_kv::snapshot::IndexStamp;
use ikarus_kv::{
    MAX_CONTEXT, QSA_LAYERS,
    snapshot::{IndexLayout::*, LayerBytes},
};
const MIB: usize = 1 << 20;
const ROW: usize = 256;
const SLOTS: usize = 8;
const FILTER: usize = 128 + 4 + 4 + 4; // INT8, scale, norm, residual norm
const WORK: usize = 4 + 4 + 4 + 4 + 4; // lower/upper bounds, flag, scan, candidate ID
fn main() {
    let prefix = 8 * 83_069_952; // full F32 frame from prefix_trial
    let exact = 1280 * MIB;
    let staging = 128 * MIB + 2 * MIB; // one layer of keys and u32 IDs
    println!(
        "pinned B8 live + legacy prefix + staging bytes={}",
        pinned_total(exact, prefix, 0, staging, 0, usize::MAX).unwrap()
    );
    for pos in [32768, 65536, MAX_CONTEXT] {
        let n = pos / 4;
        let all = SLOTS * QSA_LAYERS * n;
        let size = |fmt| LayerBytes::with_index(pos, fmt).unwrap().index_keys * SLOTS * QSA_LAYERS;
        let exact = size(F16Rows);
        let filter = all * FILTER;
        // One active layer, one query per slot. Full fallback can stream rows in batches.
        let work = n * SLOTS * WORK;
        let staging = n * SLOTS * ROW;
        println!(
            "ctx={pos} B8 MiB f32={} f16={} filter={} work={} shadow={} host_fallback={} host_exact={}",
            size(F32Tiles) / MIB,
            exact / MIB,
            filter as f64 / MIB as f64,
            work as f64 / MIB as f64,
            (filter + work + exact) as f64 / MIB as f64,
            (filter + work + staging) as f64 / MIB as f64,
            exact / MIB
        );
        for m in [0, 512, n] {
            let ids = m * 4 * SLOTS * QSA_LAYERS;
            let keys = m * ROW * SLOTS * QSA_LAYERS;
            println!(
                "B8 step m={m} D2H_ids={ids} H2D_keys={keys} total_bytes={}",
                ids + keys
            );
        }
    }
}

// One aligned row per absolute group ID. Half pair 2p,2p+1 becomes DPAS word p.
#[cfg(test)]
#[repr(align(64))]
#[derive(Clone)]
struct Row([u32; 64]);

#[cfg(test)]
fn compact(tiles: &[u16], stamp: IndexStamp) -> Vec<Row> {
    assert_eq!(stamp.layout, F16Tiles);
    stamp.validate(stamp, std::mem::size_of_val(tiles)).unwrap();
    (0..stamp.position / 4)
        .map(|g| {
            let get = |d: usize| u32::from(tiles[(g / 16 * 128 + d) * 16 + g % 16]);
            Row(std::array::from_fn(|p| get(2 * p) | (get(2 * p + 1) << 16)))
        })
        .collect()
}

#[test]
fn compact_original_ids() {
    let bits =
        |g: usize, d: usize| ((g * 131 + d * 17) % 0x7c00) as u16 | ((((g + d) % 2) as u16) << 15);
    for n in [0usize, 1, 15, 16, 17, 512, 513, 527, 528, 529, 65535, 65536] {
        let stamp = IndexStamp {
            layout: F16Tiles,
            slot: 2,
            generation: 17,
            position: (n * 4 + 3).min(MAX_CONTEXT),
        };
        let mut tiles = vec![0x7e00; n.div_ceil(16) * 2048];
        for g in 0..n {
            for d in 0..128 {
                tiles[(g / 16 * 128 + d) * 16 + g % 16] = bits(g, d);
            }
        }
        let rows = compact(&tiles, stamp);
        let tag = IndexStamp {
            layout: F16Rows,
            ..stamp
        };
        let bytes = std::mem::size_of_val(rows.as_slice());
        tag.validate(tag, bytes).unwrap();
        assert_eq!(bytes, n * 256);
        for g in (0..n).rev() {
            let row = &rows[g];
            assert_eq!(std::ptr::from_ref(row).addr() % 64, 0);
            for (p, &word) in row.0.iter().enumerate() {
                assert_eq!(word as u16, bits(g, p * 2));
                assert_eq!((word >> 16) as u16, bits(g, p * 2 + 1));
            }
        }
        for other in [
            stamp,
            IndexStamp {
                layout: F32Tiles,
                ..tag
            },
            IndexStamp { slot: 1, ..tag },
            IndexStamp {
                generation: 18,
                ..tag
            },
            IndexStamp {
                position: tag.position - 1,
                ..tag
            },
        ] {
            assert!(tag.validate(other, bytes).is_err());
        }
        assert!(tag.validate(tag, bytes + 1).is_err());
    }
}

#[test]
fn allocation_bounds() {
    for pos in 1..=MAX_CONTEXT {
        let tile = LayerBytes::with_index(pos, F16Tiles).unwrap();
        let row = LayerBytes::with_index(pos, F16Rows).unwrap();
        let old = LayerBytes::new(pos).unwrap();
        assert_eq!(tile.index_keys * 2, old.index_keys);
        assert_eq!(row.index_keys, pos / 4 * ROW);
        assert_eq!(row.index_keys.next_multiple_of(4096), tile.index_keys);
        assert_eq!((row.tokens, row.status), (old.tokens, old.status));
    }
}

// Host experiment: never assume that a mutable live index can back an older
// checkpoint. Only deduct an explicitly shared immutable prefix from the charge.
fn pinned_total(
    live: usize,
    frame: usize,
    immutable_shared: usize,
    staging: usize,
    other: usize,
    limit: usize,
) -> Option<usize> {
    if immutable_shared > live.min(frame) {
        return None;
    }
    let total = live
        .checked_add(frame - immutable_shared)?
        .checked_add(staging)?
        .checked_add(other)?;
    (total <= limit).then_some(total)
}

#[cfg(test)]
#[derive(PartialEq, Eq, Clone, Copy)]
struct Request {
    stamp: IndexStamp,
    step: u64,
    layer: usize,
    window: u64,
}

#[cfg(test)]
impl Request {
    fn offset(self, current: Self, group: usize) -> Option<usize> {
        let s = self.stamp;
        if self != current
            || s.layout != F16Rows
            || s.slot >= SLOTS
            || self.layer >= QSA_LAYERS
            || s.position > MAX_CONTEXT
            || group >= s.position / 4
        {
            return None;
        }
        Some(((self.layer * SLOTS + s.slot) * (MAX_CONTEXT / 4) + group) * ROW)
    }
}

#[test]
fn stale_completions_and_budget() {
    let r = Request {
        stamp: IndexStamp {
            layout: F16Rows,
            position: MAX_CONTEXT,
            slot: 7,
            generation: 11,
        },
        layer: 9,
        step: 42,
        window: 6,
    };
    let last = MAX_CONTEXT / 4 - 1;
    assert_eq!(r.offset(r, last), Some(1280 * MIB - 256));
    assert_eq!(r.offset(r, last + 1), None);
    for changed in [
        Request { step: 43, ..r },
        Request { layer: 8, ..r },
        Request { window: 7, ..r },
        Request {
            stamp: IndexStamp {
                generation: 12,
                ..r.stamp
            },
            ..r
        },
        Request {
            stamp: IndexStamp {
                position: MAX_CONTEXT - 1,
                ..r.stamp
            },
            ..r
        },
    ] {
        assert_eq!(r.offset(changed, last), None);
        assert_eq!(r.offset(changed, 0), None);
    }
    assert_eq!(pinned_total(10, 8, 0, 4, 1, 22), None);
    assert_eq!(pinned_total(10, 8, 0, 4, 1, 23), Some(23));
    assert_eq!(pinned_total(10, 8, 4, 4, 1, 19), Some(19));
    assert_eq!(pinned_total(usize::MAX, 1, 0, 0, 0, usize::MAX), None);
}
