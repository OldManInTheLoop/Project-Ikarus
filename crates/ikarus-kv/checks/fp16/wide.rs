//! Eight distinct synthetic index layers. No model weights or attention.
use ikarus_engine::{Glue, buf::Buf, indexer::Indexer};
use ikarus_l0::Device;
use std::{io::Write, time::Instant};
const BYTES: usize = KEY_BYTES;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dev = Device::open(0xe223)?;
    let list = dev.compute_list(true)?;
    let glue = Glue::load(&dev)?;
    let index = Indexer::load(&dev)?;
    let buf = |n| Buf::new(&dev, n);
    let norm = buf(128 * 4);
    norm.put(&list, &[1f32; 128]);
    let raw = buf(4096 * 128 * 4);
    let tail = buf(3 * 128 * 4);
    let keys: Vec<_> = (0..8).map(|_| buf(65536 * 128 * BYTES)).collect();
    let mut seed = 123u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((seed >> 8) as f32 - 8388608.) / 8388608.
    };
    for (slot, k) in keys.iter().enumerate() {
        let x: Vec<_> = (0..4096 * 128).map(|_| random()).collect();
        raw.put(&list, &x);
        for first in (0..262144).step_by(4096) {
            glue.index_group(
                &list,
                raw.ptr(),
                tail.ptr(),
                norm.ptr(),
                k.ptr(),
                first,
                4096,
            )?;
        }
        list.sync()?;
        if slot == 0 {
            std::fs::write("key.bin", k.get_at::<u8>(&list, 0, k.p.size))?;
        }
    }
    let table = buf(8 * 8);
    table.put(
        &list,
        &keys.iter().map(|k| k.ptr() as u64).collect::<Vec<_>>(),
    );
    let q = buf(8 * 512 * 4);
    let first = buf(8 * 4);
    let scores = buf(8 * 65536 * 4);
    let ids = buf(8 * 512 * 4);
    let count = buf(8 * 4);
    let scratch = buf(32 * 2048);
    let mut out = std::fs::File::create("wide.bin")?;
    for stride in [8192u32, 16384, 65536] {
        first.put(&list, &[stride * 4 - 1; 8]);
        for tied in [false, true] {
            q.put(
                &list,
                &(0..8 * 512)
                    .map(|_| if tied { 0f32 } else { random() })
                    .collect::<Vec<_>>(),
            );
            let mut times = Vec::new();
            let mut bad = 0;
            let mut wrong = 0;
            for t in 0..if tied { 32 } else { 25 } {
                let start = Instant::now();
                index.scores_batch(
                    &list,
                    table.ptr(),
                    q.ptr(),
                    scores.ptr(),
                    first.ptr(),
                    8,
                    stride,
                )?;
                index.topk_batch(
                    &list,
                    scores.ptr(),
                    ids.ptr(),
                    count.ptr(),
                    first.ptr(),
                    stride,
                    8,
                    scratch.ptr(),
                )?;
                list.sync()?;
                if tied {
                    let c = count.get_at::<u32>(&list, 0, 8);
                    let a = ids.get_at::<u32>(&list, 0, 8 * 512);
                    for r in 0..8 {
                        if c[r] != 512 {
                            bad += 1;
                        }
                        if !a[r * 512..r * 512 + 512].iter().copied().eq(0..512) {
                            wrong += 1;
                        }
                    }
                }
                if t >= 4 {
                    times.push(start.elapsed().as_nanos());
                }
            }
            if tied {
                let data = scores.get_at::<f32>(&list, 0, 8 * stride as usize);
                let nonzero = data.iter().filter(|&&x| x != 0.).count();
                println!(
                    "tied groups={stride} invalid_counts={bad}/256 wrong_ids={wrong}/256 nonzero_scores={nonzero}"
                );
                assert_eq!(nonzero, 0);
                assert_eq!((bad, wrong), (0, 0));
            } else {
                assert_eq!(count.get_at::<u32>(&list, 0, 8), [512; 8]);
            }
            out.write_all(&scores.get_at::<u8>(&list, 0, 8 * stride as usize * 4))?;
            out.write_all(&ids.get_at::<u8>(&list, 0, 8 * 512 * 4))?;
            if !tied {
                times.sort();
                println!(
                    "groups={stride} B8 scores+topk_ns={times:?} median={}",
                    times[10]
                );
            }
        }
    }
    Ok(())
}
