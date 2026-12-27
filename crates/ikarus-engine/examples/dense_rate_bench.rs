//! Tempo der dichten Zeilenkernel von Flash Next über laufend andere Gewichte (Zufallsbytes), wie im Decode.
use ikarus_l0::Device;
use ikarus_loader::GgmlType as T;
use ikarus_prefill::row_dense::RowDense;
use std::{ffi::c_void, time::Instant};

fn main() {
    let d = Device::open(ikarus_loader::model::B70).unwrap();
    let inl = d.compute_list(true).unwrap();
    let mut rd = RowDense::load(&d).unwrap();
    const ALL: usize = 3 << 30;
    let w = d.alloc_device(ALL + 4096, 4096).unwrap().ptr;
    let mut h = d.alloc_host(256 << 20, 64).unwrap();
    let mut s = 9u64;
    for c in h.as_mut_slice().as_chunks_mut::<8>().0 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; *c = s.to_le_bytes(); }
    for i in 0..ALL / h.size { unsafe { inl.copy(w.wrapping_byte_add(i * h.size), h.ptr as _, h.size, None).unwrap() }; }
    let dev = |n: usize| d.alloc_device(n, 64).unwrap().ptr as *const c_void;
    let (x, out, lut) = (dev(1 << 20), dev(1 << 20), dev(1 << 17));
    unsafe { inl.zero(x as _, 1 << 20).unwrap(); inl.zero(lut as _, 1 << 17).unwrap() };
    inl.sync().unwrap();
    let forms: [(&str, Vec<(T, u32, u32, usize)>); 7] = [
        ("HC ab/auf", vec![(T::BF16, 324, 10240, 324 * 10240 * 2), (T::BF16, 10240, 320, 10240 * 320 * 2)]),
        ("Q6_K 10240", vec![(T::Q6K, 10240, 2560, 10240 * 2100)]),
        ("IQ4_XS 10240", vec![(T::IQ4XS, 10240, 2560, 10240 * 1360)]),
        ("IQ3_S 6144", vec![(T::IQ3S, 6144, 2560, 6144 * 1100)]),
        ("Q6_K 6144-2560", vec![(T::Q6K, 2560, 6144, 2560 * 5040)]),
        ("XS4 6144-2560", vec![(T::IQ4XS, 2560, 6144, 2560 * 3264)]),
        ("gemischt", vec![(T::BF16, 324, 10240, 324 * 10240 * 2), (T::BF16, 10240, 320, 10240 * 320 * 2), (T::Q6K, 10240, 2560, 10240 * 2100), (T::IQ4XS, 2560, 2560, 2560 * 1360),
            (T::BF16, 324, 10240, 324 * 10240 * 2), (T::BF16, 10240, 320, 10240 * 320 * 2), (T::BF16, 512, 2560, 512 * 5120)]),
    ];
    for (name, f) in &forms {
        // (Zeilen, Zeilen je Start höchstens): acht Zeilen in zwei Starts und in einem.
        for (rows, limit) in [(1u32, 8u32), (4, 8), (8, 4), (8, 8)] {
            rd.limit(limit);
            // 200 Schritte über laufend neue Gewichte.
            let (mut at, mut steps) = (0, Vec::new());
            for i in 0..200 { let e = f[i % f.len()]; if at + e.3 > ALL { at = 0; } steps.push((w.wrapping_byte_add(at) as *const c_void, e)); at += e.3.next_multiple_of(4096); }
            let bytes: usize = steps.iter().map(|s| s.1.3).sum();
            let run = || {
                let mut best = f64::MAX;
                for _ in 0..5 {
                    let l = &inl;
                    let t = Instant::now();
                    for &(p, (ty, n, k, _)) in &steps {
                        unsafe {
                            rd.mm(l, ty, p, x, out, lut, rows, n, k).unwrap();
                        }
                    }
                    l.sync().unwrap();
                    best = best.min(t.elapsed().as_secs_f64());
                }
                format!("{:6.2} us {:3.0} GB/s", best * 1e6 / 200., bytes as f64 / best / 1e9)
            };
            println!("{name:15} {rows} Zeilen, {} je Start: {}", rows.min(limit), run());
        }
    }
}
