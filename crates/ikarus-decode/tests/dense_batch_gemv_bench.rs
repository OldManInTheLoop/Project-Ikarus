use ikarus_decode::aot::DECODE_OPS_ZEBIN;
use ikarus_l0::Device;
use std::ffi::c_void;
use std::time::Instant;

fn lcg(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    ((*seed >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
}

#[test]
#[ignore]
fn dense_batch_gemv_0ulp_b70_bench() {
    let dev = Device::open(0xe223).expect("B70 open");
    let list = dev.compute_list(true).expect("in-order list");
    let m = dev.module_native(DECODE_OPS_ZEBIN).expect("decode_ops zebin");

    let cases: &[(&str, u32, u32, usize, usize, usize)] = &[
        // (kernel, n_out, k, block_elems, block_bytes, scale_off)
        ("decode_q8_0_gemv",     2048, 8192,  32,  34,   0),
        ("decode_q5_k_gemv",    12288, 2048, 256, 176,   0),
        ("decode_q4_k_gemv",    12288, 2048, 256, 144,   0),
        ("decode_iq4_xs_gemv",  12288, 2048, 256, 136,   0),
        ("decode_q6_k_gemv",     2048, 4096, 256, 210, 208),
        ("decode_q6_k_gemv",   248320, 2048, 256, 210, 208),
    ];

    let max_rows = 16u32;
    let mut seed = 0x1357_2468u32;

    for &(kname, n, k, blk_elems, blk_bytes, sc_off) in cases {
        let kern = m.kernel(kname).unwrap();
        kern.group_size(16, 8, 1).unwrap();

        let w_bytes = (n as usize) * (k as usize / blk_elems) * blk_bytes;
        let mut w_host = vec![0u8; w_bytes];
        for blk in w_host.chunks_exact_mut(blk_bytes) {
            for (i, b) in blk.iter_mut().enumerate() {
                if i & 15 == 0 {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                }
                *b = ((seed >> (i & 15)) ^ (i as u32)) as u8;
            }
            // Valid finite fp16 scale d = 0.0625 (0x2c00) and dmin = 0.03125 (0x2800)
            blk[sc_off] = 0x00;
            blk[sc_off + 1] = 0x2c;
            if blk_bytes >= 144 && sc_off + 3 < blk_bytes {
                blk[sc_off + 2] = 0x00;
                blk[sc_off + 3] = 0x28;
            }
        }
        let act_host: Vec<f32> = (0..max_rows as usize * k as usize).map(|_| lcg(&mut seed)).collect();

        let d_w = dev.alloc_device(w_bytes, 64).unwrap();
        let d_act = dev.alloc_device(act_host.len() * 4, 64).unwrap();
        let d_ref = dev.alloc_device(max_rows as usize * n as usize * 4, 64).unwrap();
        let d_out = dev.alloc_device(max_rows as usize * n as usize * 4, 64).unwrap();
        unsafe {
            list.copy(d_w.ptr, w_host.as_ptr() as *const c_void, w_bytes, None).unwrap();
            list.copy(d_act.ptr, act_host.as_ptr() as *const c_void, act_host.len() * 4, None).unwrap();
        }
        list.sync().unwrap();

        // Single-row bit-exact reference for all 8 rows
        for r in 0..max_rows {
            unsafe {
                let xp = (d_act.ptr as *const u8).add(r as usize * k as usize * 4) as *const c_void;
                let op = (d_ref.ptr as *mut u8).add(r as usize * n as usize * 4) as *mut c_void;
                kern.ptr(0, d_w.ptr as _).unwrap();
                kern.ptr(1, xp).unwrap();
                kern.ptr(2, op as _).unwrap();
                kern.arg(3, n).unwrap();
                kern.arg(4, k).unwrap();
                kern.arg(5, 1u32).unwrap();
                kern.arg(6, 1u32).unwrap();
                list.launch(&kern, [n.div_ceil(8), 1, 1]).unwrap();
            }
        }
        list.sync().unwrap();
        let mut ref_out = vec![0f32; max_rows as usize * n as usize];
        unsafe { list.copy(ref_out.as_mut_ptr() as _, d_ref.ptr as _, ref_out.len() * 4, None).unwrap(); }
        list.sync().unwrap();

        for &rows in &[1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 16] {
            let grid = if rows == 1 { [n.div_ceil(8), 1, 1] } else { [rows.div_ceil(8), 1, n.div_ceil(8)] };
            let run = || {
                kern.ptr(0, d_w.ptr as _).unwrap();
                kern.ptr(1, d_act.ptr as _).unwrap();
                kern.ptr(2, d_out.ptr as _).unwrap();
                kern.arg(3, n).unwrap();
                kern.arg(4, k).unwrap();
                kern.arg(5, rows).unwrap();
                kern.arg(6, 1u32).unwrap();
                list.launch(&kern, grid).unwrap();
            };
            run();
            list.sync().unwrap();
            let mut got = vec![0f32; rows as usize * n as usize];
            unsafe { list.copy(got.as_mut_ptr() as _, d_out.ptr as _, got.len() * 4, None).unwrap(); }
            list.sync().unwrap();
            let max_ulp = got.iter().zip(&ref_out).map(|(a, b)| a.to_bits().abs_diff(b.to_bits())).max().unwrap_or(0);
            assert_eq!(max_ulp, 0, "{kname} rows={rows} NOT bit-exact (max_ulp={max_ulp})!");

            for _ in 0..3 { run(); }
            list.sync().unwrap();
            let iters = 30;
            let t = Instant::now();
            for _ in 0..iters { run(); }
            list.sync().unwrap();
            let ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let gbs = (w_bytes as f64 / 1e9) / (ms / 1e3);
            println!("{kname:<20} ({n}x{k}) rows={rows}: {ms:.3} ms ({gbs:.1} GB/s, 0 ULP)");
        }
    }
}
