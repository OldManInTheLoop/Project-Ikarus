//! Explicit opt-in only. With no arguments validate the fixture and dispatch sizes offline.
use ikarus_l0::{CmdList, Device, DevicePtr};
use ikarus_prefill::level_zero::{Index, Tile};
use std::ffi::c_void;
struct Allocation<'a>(&'a Device, DevicePtr);
impl Drop for Allocation<'_> {
    fn drop(&mut self) {
        unsafe { self.0.free(self.1.ptr) }.expect("device free");
    }
}
fn copy(list: &CmdList, dst: *mut c_void, src: *const c_void, n: usize) {
    // Both addresses refer to live buffers until synchronization.
    unsafe { list.copy(dst, src, n, None) }.unwrap();
    list.sync().unwrap();
}
fn main() {
    let live = match std::env::args().nth(1).as_deref() {
        None => false,
        Some("--device") => true,
        _ => panic!("unexpected switch"),
    };
    let runtime = live.then(|| {
        let device = Device::open(0xe223).unwrap();
        let group = *device.groups.iter().find(|g| g.compute && g.copy).unwrap();
        let list = device.immediate_list(group, 0).unwrap();
        let kernels = unsafe { Index::load(device.ctx, device.dev) }.unwrap();
        (kernels, list, device)
    });
    let mut runtime = runtime;
    for (first, rows, tie) in [
        (0usize, 7usize, false),
        (2044, 11, false),
        (32736, 32, true),
        (262143, 1, false),
    ] {
        let t = Tile::new(first as u32, rows as u32).unwrap();
        let size = t.bytes();
        let stride = ((first + rows) / 4).next_multiple_of(16);
        let total = size.iter().sum::<usize>();
        assert!(total < 64 << 20);
        let mut k = vec![0f32; size[0] / 4];
        let mut q = vec![0f32; size[1] / 4];
        if stride > 512 {
            for g in 0..stride {
                k[g / 16 * 2048 + g % 16] = if tie { 1. } else { (g + 1) as f32 };
            }
            for r in 0..rows {
                q[r * 512] = (r + 1) as f32;
                q[r * 512 + 128] = -100.;
                q[r * 512 + 256] = 2.;
                q[r * 512 + 384] = 3.;
            }
        }
        let mut counts = vec![u32::MAX; rows];
        let mut ids = vec![u32::MAX; rows * 512];
        let mut scores = vec![0f32; size[2] / 4];
        if let Some((kernels, list, device)) = &mut runtime {
            let buffers = size
                .map(|n| (n > 0).then(|| Allocation(device, device.alloc_device(n, 64).unwrap())));
            let args = std::array::from_fn(|i| {
                buffers[i]
                    .as_ref()
                    .map_or((std::ptr::null_mut(), 0), |buf| (buf.1.ptr, buf.1.size))
            });
            for (i, input) in [k.as_slice(), q.as_slice()].into_iter().enumerate() {
                if !input.is_empty() {
                    copy(list, args[i].0, input.as_ptr().cast(), size[i]);
                }
            }
            unsafe { kernels.run(list.h, t, args) }.unwrap();
            for (i, dst) in [
                scores.as_mut_ptr().cast::<c_void>(),
                ids.as_mut_ptr().cast(),
                counts.as_mut_ptr().cast(),
            ]
            .into_iter()
            .enumerate()
            {
                copy(list, dst, args[i + 2].0, size[i + 2]);
            }
        }
        for r in 0..rows {
            let n = (first + r + 1) / 4;
            let take = n.min(512);
            if live {
                assert_eq!(counts[r], take as u32);
                for j in 0..take {
                    assert_eq!(
                        ids[r * 512 + j],
                        (if tie { j } else { n - take + j }) as u32
                    );
                }
            }
            if stride > 512 {
                for g in 0..stride {
                    let expected = if g >= n {
                        f32::NEG_INFINITY
                    } else {
                        ((r + 6) * if tie { 1 } else { g + 1 }) as f32
                    };
                    if live {
                        assert_eq!(scores[r * stride + g], expected);
                    } else if g < n {
                        assert_eq!(expected, k[g / 16 * 2048 + g % 16] * (q[r * 512] + 5.));
                    }
                }
            }
        }
        println!("device={live} first={first} rows={rows} allocated_if_live={total}");
    }
}
