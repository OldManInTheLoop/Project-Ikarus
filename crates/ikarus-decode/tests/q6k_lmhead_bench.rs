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
fn q6k_lmhead_batch_b70_bench() {
    let dev = Device::open(0xe223).expect("B70 open");
    let list = dev.compute_list(true).expect("in-order list");
    let m = dev.module_native(DECODE_OPS_ZEBIN).expect("decode_ops zebin");
    let k_q6 = m.kernel("decode_q6_k_gemv").expect("decode_q6_k_gemv");
    k_q6.group_size(16, 8, 1).unwrap();

    // Exact Qwen4 LM-Head shape: n = 248320, k = 2048, Q6_K = 248320 * 8 * 210 = 417,177,600 B (397.85 MiB)
    let n = 248_320u32;
    let k = 2048u32;
    let max_rows = 8u32;
    let w_bytes = (n as usize) * (k as usize / 256) * 210;

    let mut seed = 0x51a7_c0deu32;
    let mut w_host = vec![0u8; w_bytes];
    // Fill with valid Q6_K blocks (finite fp16 scale d = 0x2c00 = 0.0625)
    for blk in w_host.chunks_exact_mut(210) {
        for (i, b) in blk[..208].iter_mut().enumerate() {
            *b = ((seed >> (i & 15)) ^ (i as u32)) as u8;
            if i & 31 == 0 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            }
        }
        blk[208] = 0x00;
        blk[209] = 0x2c;
    }
    let act_host: Vec<f32> = (0..max_rows as usize * k as usize).map(|_| lcg(&mut seed)).collect();

    let d_w = dev.alloc_device(w_bytes, 64).unwrap();
    let d_act = dev.alloc_device(act_host.len() * 4, 64).unwrap();
    let d_out_ref = dev.alloc_device(max_rows as usize * n as usize * 4, 64).unwrap();
    let d_out = dev.alloc_device(max_rows as usize * n as usize * 4, 64).unwrap();

    unsafe {
        list.copy(d_w.ptr, w_host.as_ptr() as *const c_void, w_bytes, None).unwrap();
        list.copy(d_act.ptr, act_host.as_ptr() as *const c_void, act_host.len() * 4, None).unwrap();
    }
    list.sync().unwrap();

    // Compute bit-exact single-row reference for all 8 rows
    for r in 0..max_rows {
        unsafe {
            let x_ptr = (d_act.ptr as *const u8).add(r as usize * k as usize * 4) as *const c_void;
            let o_ptr = (d_out_ref.ptr as *mut u8).add(r as usize * n as usize * 4) as *mut c_void;
            k_q6.ptr(0, d_w.ptr as _).unwrap();
            k_q6.ptr(1, x_ptr).unwrap();
            k_q6.ptr(2, o_ptr as _).unwrap();
            k_q6.arg(3, n).unwrap();
            k_q6.arg(4, k).unwrap();
            k_q6.arg(5, 1u32).unwrap();
            k_q6.arg(6, 1u32).unwrap();
            list.launch(&k_q6, [n.div_ceil(8), 1, 1]).unwrap();
        }
    }
    list.sync().unwrap();
    let mut ref_out = vec![0f32; max_rows as usize * n as usize];
    unsafe {
        list.copy(ref_out.as_mut_ptr() as _, d_out_ref.ptr as _, ref_out.len() * 4, None).unwrap();
    }
    list.sync().unwrap();

    for &rows in &[1u32, 2, 3, 4, 5, 8] {
        for &(tag, grid) in &[
            ("X-grid [n/8,1,1]", [n.div_ceil(8), 1, 1]),
            ("Z-grid [1,1,n/8]", [rows.div_ceil(8), 1, n.div_ceil(8)]),
        ] {
            if rows == 1 && tag.starts_with('Z') {
                continue;
            }
            let run = || {
                k_q6.ptr(0, d_w.ptr as _).unwrap();
                k_q6.ptr(1, d_act.ptr as _).unwrap();
                k_q6.ptr(2, d_out.ptr as _).unwrap();
                k_q6.arg(3, n).unwrap();
                k_q6.arg(4, k).unwrap();
                k_q6.arg(5, rows).unwrap();
                k_q6.arg(6, 1u32).unwrap();
                list.launch(&k_q6, grid).unwrap();
            };
            // Verify bit-exactness against single-row reference
            run();
            list.sync().unwrap();
            let mut got = vec![0f32; rows as usize * n as usize];
            unsafe {
                list.copy(got.as_mut_ptr() as _, d_out.ptr as _, got.len() * 4, None).unwrap();
            }
            list.sync().unwrap();
            let mut max_ulp = 0u32;
            for i in 0..got.len() {
                assert!(got[i].is_finite() && ref_out[i].is_finite(), "nonfinite output {i}");
                let u = got[i].to_bits().abs_diff(ref_out[i].to_bits());
                if u > max_ulp {
                    max_ulp = u;
                }
            }
            assert_eq!(max_ulp, 0, "rows={rows} {tag} NOT bit-exact (max_ulp={max_ulp})!");

            // Benchmark (2 warmup + 10 timed)
            for _ in 0..2 { run(); }
            list.sync().unwrap();
            let iters = 10;
            let t = Instant::now();
            for _ in 0..iters { run(); }
            list.sync().unwrap();
            let ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let gbs = (w_bytes as f64 / 1e9) / (ms / 1e3);
            println!("LM-Head Q6_K rows={rows} {tag}: {ms:.3} ms ({gbs:.1} GB/s, bit-exact 0 ULP)");
        }
    }
}
