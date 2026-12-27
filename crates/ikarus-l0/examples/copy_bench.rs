//! Durchsatz Host → Karte: Blitter gegen Compute-Liste, je Stückgröße. Belegt 1 GiB RAM und 1 GiB VRAM.
use std::{ffi::c_void, time::Instant};
fn main() {
    let d = ikarus_l0::Device::open(0xe223).unwrap();
    for g in &d.groups { println!("{g:?}"); }
    let total = 1usize << 30;
    let mut h = d.alloc_host(total, 4096).unwrap();
    h.as_mut_slice().fill(7);
    let v = d.alloc_device(total, 65536).unwrap();
    let lists = [
        ("blitter", d.immediate_list(d.copy_group().unwrap(), 0).unwrap()),
        ("compute in-order", d.compute_list(true).unwrap()),
        ("compute frei", d.compute_list(false).unwrap()),
    ];
    for (name, l) in &lists {
        for size in [1_638_400usize, 16 << 20, 256 << 20] {
            let mut best = f64::MAX;
            for _ in 0..4 {
                let t = Instant::now();
                for i in 0..total / size {
                    unsafe { l.copy((v.ptr as *mut u8).wrapping_add(i * size) as *mut c_void, h.ptr.wrapping_add(i * size) as *const c_void, size, None).unwrap() };
                }
                l.sync().unwrap();
                best = best.min(t.elapsed().as_secs_f64());
            }
            println!("{name:18} {:7.1} MiB  {:6.2} GB/s", size as f64 / 1048576.0, (total / size * size) as f64 / best / 1e9);
        }
    }
    unsafe { d.free(v.ptr as *mut c_void).unwrap(); d.free(h.ptr as *mut c_void).unwrap(); }
}
