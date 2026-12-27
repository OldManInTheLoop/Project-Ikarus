#![cfg(feature = "level-zero")]

use ikarus_l0::Device;
use ikarus_prefill::xmx::{
    Pool, W4ExpertWeight, W8DenseWeight, Xmx, w4_expert_sizes, w8_dense_sc32_sizes, w8_dense_sizes,
};
use std::ffi::c_void;
use std::time::Instant;

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    if e == 0 {
        if m == 0 {
            f32::from_bits(s)
        } else {
            let mut m = m;
            let mut exp = 127 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                exp -= 1;
            }
            m &= 0x3ff;
            f32::from_bits(s | (exp << 23) | (m << 13))
        }
    } else if e == 31 {
        f32::from_bits(s | 0x7f80_0000 | (m << 13))
    } else {
        f32::from_bits(s | ((e + 112) << 23) | (m << 13))
    }
}

fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = (bits >> 13) & 0x3ff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | (mant as u16)
    }
}

fn lcg(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    ((*seed >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
#[ignore]
fn decode_fused_gdn_and_moe_b70_verify_and_bench() {
    let d = Device::open(0xe223).expect("B70 device");
    let mut xmx = Xmx::load(&d).expect("Xmx load");
    // Schritt 5 vergleicht den OpenCL-Kernel mit FP32. `ik_qsa_split16` rechnet in FP16, ihn prüft qsa_split16_bench.
    xmx.split16_on = false;
    let l = d.compute_list(true).expect("in-order cmdlist");

    // -------------------------------------------------------------------------
    // 1. GDN Decode Prep Fused (rows=1 & rows=4, f32 & bf16 conv_w) + gdn step1
    // -------------------------------------------------------------------------
    for &(rows, bf16) in &[(1u32, false), (1u32, true), (4u32, false), (4u32, true)] {
        let mut seed = 12345u32 + rows * 17 + u32::from(bf16) * 99;
        let qkvz: Vec<f32> = (0..rows as usize * 12288).map(|_| lcg(&mut seed) * 0.5).collect();
        let conv_state_init: Vec<f32> = (0..3 * 8192).map(|_| lcg(&mut seed) * 0.5).collect();
        let conv_w_f32: Vec<f32> = (0..8192 * 4).map(|_| lcg(&mut seed) * 0.25).collect();
        let conv_w_bf16: Vec<u16> = conv_w_f32.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        let conv_w_eff: Vec<f32> = if bf16 {
            conv_w_bf16.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect()
        } else {
            conv_w_f32.clone()
        };
        let ab: Vec<f32> = (0..rows as usize * 64).map(|_| lcg(&mut seed) * 0.5).collect();
        let a: Vec<f32> = (0..32).map(|_| -0.1 - 0.1 * lcg(&mut seed).abs()).collect();
        let dt_bias: Vec<f32> = (0..32).map(|_| lcg(&mut seed) * 0.5).collect();

        // CPU Reference (exact glue.cl semantics)
        let mut ref_state = conv_state_init.clone();
        let mut ref_packed = vec![0.0f32; rows as usize * 8256];
        for r in 0..rows as usize {
            for c in 0..8192 {
                let x = qkvz[r * 12288 + c];
                let h0 = ref_state[c];
                let h1 = ref_state[8192 + c];
                let h2 = ref_state[16384 + c];
                let w = &conv_w_eff[c * 4..c * 4 + 4];
                let mut v = w[3] * x;
                v = w[0].mul_add(h0, v);
                v = w[1].mul_add(h1, v);
                v = w[2].mul_add(h2, v);
                ref_packed[r * 8256 + c] = v * sigmoid(v);
                ref_state[c] = h1;
                ref_state[8192 + c] = h2;
                ref_state[16384 + c] = x;
            }
            for g in 0..32 {
                let hd = &mut ref_packed[r * 8256 + g * 128..r * 8256 + (g + 1) * 128];
                let s: f32 = hd.iter().map(|v| v * v).sum();
                let inv = 1.0 / (s + 1e-6f32).sqrt();
                for v in hd.iter_mut() {
                    *v *= inv;
                }
            }
            for h in 0..32 {
                ref_packed[r * 8256 + 8192 + h] = sigmoid(ab[r * 64 + h]);
                let u = ab[r * 64 + 32 + h] + dt_bias[h];
                let sp = u.max(0.0) + (-u.abs()).exp().ln_1p();
                ref_packed[r * 8256 + 8224 + h] = (a[h] * sp).exp();
            }
        }

        let b_qkvz = d.alloc_device(qkvz.len() * 4, 64).unwrap();
        let b_state = d.alloc_device(conv_state_init.len() * 4, 64).unwrap();
        let b_cw = d.alloc_device(if bf16 { conv_w_bf16.len() * 2 } else { conv_w_f32.len() * 4 }, 64).unwrap();
        let b_ab = d.alloc_device(ab.len() * 4, 64).unwrap();
        let b_a = d.alloc_device(a.len() * 4, 64).unwrap();
        let b_bias = d.alloc_device(dt_bias.len() * 4, 64).unwrap();
        let b_packed = d.alloc_device(ref_packed.len() * 4, 64).unwrap();
        unsafe {
            l.copy(b_qkvz.ptr, qkvz.as_ptr() as *const c_void, qkvz.len() * 4, None).unwrap();
            l.copy(b_state.ptr, conv_state_init.as_ptr() as *const c_void, conv_state_init.len() * 4, None).unwrap();
            if bf16 {
                l.copy(b_cw.ptr, conv_w_bf16.as_ptr() as *const c_void, conv_w_bf16.len() * 2, None).unwrap();
            } else {
                l.copy(b_cw.ptr, conv_w_f32.as_ptr() as *const c_void, conv_w_f32.len() * 4, None).unwrap();
            }
            l.copy(b_ab.ptr, ab.as_ptr() as *const c_void, ab.len() * 4, None).unwrap();
            l.copy(b_a.ptr, a.as_ptr() as *const c_void, a.len() * 4, None).unwrap();
            l.copy(b_bias.ptr, dt_bias.as_ptr() as *const c_void, dt_bias.len() * 4, None).unwrap();
            xmx.gdn_decode_prep(
                &l,
                b_qkvz.ptr as *const c_void,
                b_state.ptr as *const c_void,
                b_cw.ptr as *const c_void,
                bf16,
                b_ab.ptr as *const c_void,
                b_a.ptr as *const c_void,
                b_bias.ptr as *const c_void,
                b_packed.ptr as *const c_void,
                rows,
            )
            .unwrap();
        }
        l.sync().unwrap();

        let mut got_packed = vec![0.0f32; ref_packed.len()];
        let mut got_state = vec![0.0f32; ref_state.len()];
        unsafe {
            l.copy(got_packed.as_mut_ptr() as *mut c_void, b_packed.ptr as *const c_void, got_packed.len() * 4, None).unwrap();
            l.copy(got_state.as_mut_ptr() as *mut c_void, b_state.ptr as *const c_void, got_state.len() * 4, None).unwrap();
        }
        l.sync().unwrap();

        let max_p = got_packed.iter().zip(&ref_packed).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_s = got_state.iter().zip(&ref_state).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("gdn_decode_prep (rows={rows}, bf16={bf16}): max_packed={max_p:.2e}, max_state={max_s:.2e}");
        assert!(max_p < 1e-5, "packed mismatch {max_p}");
        assert!(max_s == 0.0, "conv_state mismatch {max_s}");

        // Bench 30 layers for rows=1, bf16=false
        if rows == 1 && !bf16 {
            let b_gdn_st = d.alloc_device(32 * 128 * 128 * 4, 64).unwrap();
            let b_gdn_out = d.alloc_device(4096 * 4, 64).unwrap();
            for _ in 0..5 {
                unsafe {
                    xmx.gdn_decode_prep(
                        &l, b_qkvz.ptr as _, b_state.ptr as _, b_cw.ptr as _, false,
                        b_ab.ptr as _, b_a.ptr as _, b_bias.ptr as _, b_packed.ptr as _, 1,
                    ).unwrap();
                    xmx.gdn(&l, false, 1, b_gdn_st.ptr as _, b_packed.ptr as _, b_gdn_out.ptr as _).unwrap();
                }
            }
            l.sync().unwrap();
            let iters = 20;
            let t0 = Instant::now();
            for _ in 0..iters {
                for _ in 0..30 {
                    unsafe {
                        xmx.gdn_decode_prep(
                            &l, b_qkvz.ptr as _, b_state.ptr as _, b_cw.ptr as _, false,
                            b_ab.ptr as _, b_a.ptr as _, b_bias.ptr as _, b_packed.ptr as _, 1,
                        ).unwrap();
                    }
                }
            }
            l.sync().unwrap();
            let prep_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

            let t1 = Instant::now();
            for _ in 0..iters {
                for _ in 0..30 {
                    unsafe {
                        xmx.gdn(&l, false, 1, b_gdn_st.ptr as _, b_packed.ptr as _, b_gdn_out.ptr as _).unwrap();
                    }
                }
            }
            l.sync().unwrap();
            let recur_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;
            println!("B70 30L B=1: gdn_decode_prep = {prep_ms:.3} ms, gdn_step1 = {recur_ms:.3} ms");

            // Verify gdn_io (state_in -> state_out) is 100% bit-identical to in-place gdn for rows=4
            let b_st_in = d.alloc_device(32 * 128 * 128 * 4, 64).unwrap();
            let b_st_out = d.alloc_device(32 * 128 * 128 * 4, 64).unwrap();
            let b_st_ref = d.alloc_device(32 * 128 * 128 * 4, 64).unwrap();
            let b_o_io = d.alloc_device(4096 * 4, 64).unwrap();
            let b_o_ref = d.alloc_device(4096 * 4, 64).unwrap();
            let init_st: Vec<f32> = (0..32 * 128 * 128).map(|i| ((i % 97) as f32 - 48.0) * 0.001).collect();
            unsafe {
                l.copy(b_st_in.ptr, init_st.as_ptr() as _, init_st.len() * 4, None).unwrap();
                l.copy(b_st_ref.ptr, init_st.as_ptr() as _, init_st.len() * 4, None).unwrap();
                xmx.gdn_io(&l, 1, b_st_in.ptr as _, b_st_out.ptr as _, b_packed.ptr as _, b_o_io.ptr as _).unwrap();
                xmx.gdn(&l, false, 1, b_st_ref.ptr as _, b_packed.ptr as _, b_o_ref.ptr as _).unwrap();
            }
            l.sync().unwrap();
            let mut got_o_io = vec![0.0f32; 4096];
            let mut got_o_ref = vec![0.0f32; 4096];
            let mut got_st_io = vec![0.0f32; 32 * 128 * 128];
            let mut got_st_ref = vec![0.0f32; 32 * 128 * 128];
            let mut got_st_in = vec![0.0f32; 32 * 128 * 128];
            unsafe {
                l.copy(got_o_io.as_mut_ptr() as _, b_o_io.ptr as _, got_o_io.len() * 4, None).unwrap();
                l.copy(got_o_ref.as_mut_ptr() as _, b_o_ref.ptr as _, got_o_ref.len() * 4, None).unwrap();
                l.copy(got_st_io.as_mut_ptr() as _, b_st_out.ptr as _, got_st_io.len() * 4, None).unwrap();
                l.copy(got_st_ref.as_mut_ptr() as _, b_st_ref.ptr as _, got_st_ref.len() * 4, None).unwrap();
                l.copy(got_st_in.as_mut_ptr() as _, b_st_in.ptr as _, got_st_in.len() * 4, None).unwrap();
            }
            l.sync().unwrap();
            assert_eq!(got_o_io, got_o_ref, "gdn_io output differs from gdn");
            assert_eq!(got_st_io, got_st_ref, "gdn_io state_out differs from gdn");
            assert_eq!(got_st_in, init_st, "gdn_io mutated state_in!");
            println!("B70 gdn_io (state_in -> state_out): 100% bit-identical, state_in untouched");
        }
    }

    // -------------------------------------------------------------------------
    // 2. MoE W4 Fused Gate+Up+SwiGLU and Down+Combine (odd4 & s4, rows=1 & 4)
    // -------------------------------------------------------------------------
    let e_cnt = 16u32;
    let (n_gu, k_gu) = (512u32, 2048u32);
    let (n_dn, k_dn) = (2048u32, 512u32);
    let (gu_w_bytes, gu_s_bytes) = w4_expert_sizes(e_cnt, n_gu, k_gu);
    let (dn_w_bytes, dn_s_bytes) = w4_expert_sizes(e_cnt, n_dn, k_dn);

    let mut seed = 7777u32;
    let fill_w4 = |bytes: usize, s: &mut u32| -> Vec<u32> {
        (0..bytes / 4).map(|_| { *s = s.wrapping_mul(1664525).wrapping_add(1013904223); *s }).collect()
    };
    let fill_sc = |bytes: usize, s: &mut u32| -> Vec<u16> {
        (0..bytes / 2).map(|_| f32_to_f16(lcg(s) * 0.05)).collect()
    };
    let gw = fill_w4(gu_w_bytes, &mut seed);
    let gs = fill_sc(gu_s_bytes, &mut seed);
    let uw = fill_w4(gu_w_bytes, &mut seed);
    let us = fill_sc(gu_s_bytes, &mut seed);
    let dw = fill_w4(dn_w_bytes, &mut seed);
    let ds = fill_sc(dn_s_bytes, &mut seed);

    let bgw = d.alloc_device(gu_w_bytes, 64).unwrap();
    let bgs = d.alloc_device(gu_s_bytes, 64).unwrap();
    let buw = d.alloc_device(gu_w_bytes, 64).unwrap();
    let bus = d.alloc_device(gu_s_bytes, 64).unwrap();
    let bdw = d.alloc_device(dn_w_bytes, 64).unwrap();
    let bds = d.alloc_device(dn_s_bytes, 64).unwrap();
    unsafe {
        l.copy(bgw.ptr, gw.as_ptr() as _, gu_w_bytes, None).unwrap();
        l.copy(bgs.ptr, gs.as_ptr() as _, gu_s_bytes, None).unwrap();
        l.copy(buw.ptr, uw.as_ptr() as _, gu_w_bytes, None).unwrap();
        l.copy(bus.ptr, us.as_ptr() as _, gu_s_bytes, None).unwrap();
        l.copy(bdw.ptr, dw.as_ptr() as _, dn_w_bytes, None).unwrap();
        l.copy(bds.ptr, ds.as_ptr() as _, dn_s_bytes, None).unwrap();
    }
    let _ = f16_to_f32(0);

    for &(rows, odd4) in &[(1u32, true), (1u32, false), (4u32, true)] {
        let w_gate = W4ExpertWeight { w4: bgw.ptr as _, sc: bgs.ptr as _, n: n_gu, k: k_gu, odd4 };
        let w_up = W4ExpertWeight { w4: buw.ptr as _, sc: bus.ptr as _, n: n_gu, k: k_gu, odd4 };
        let w_down = W4ExpertWeight { w4: bdw.ptr as _, sc: bds.ptr as _, n: n_dn, k: k_dn, odd4 };

        let x: Vec<f32> = (0..rows as usize * k_gu as usize).map(|_| lcg(&mut seed) * 0.25).collect();
        let top_ids: Vec<u32> = (0..rows as usize * 8).map(|i| ((i * 3 + 1) % e_cnt as usize) as u32).collect();
        let top_w: Vec<f32> = (0..rows as usize * 8).map(|i| 0.05 + 0.02 * (i % 8) as f32).collect();
        let so: Vec<f32> = (0..rows as usize * n_dn as usize).map(|_| lcg(&mut seed) * 0.25).collect();
        let sh_w: Vec<f32> = (0..rows as usize).map(|_| 0.35f32).collect();

        let bx = d.alloc_device(x.len() * 4, 64).unwrap();
        let bti = d.alloc_device(top_ids.len() * 4, 64).unwrap();
        let btw = d.alloc_device(top_w.len() * 4, 64).unwrap();
        let bso = d.alloc_device(so.len() * 4, 64).unwrap();
        let bsw = d.alloc_device(sh_w.len() * 4, 64).unwrap();
        let b_g_sep = d.alloc_device(rows as usize * 8 * n_gu as usize * 4, 64).unwrap();
        let b_u_sep = d.alloc_device(rows as usize * 8 * n_gu as usize * 4, 64).unwrap();
        let b_mid_fused = d.alloc_device(rows as usize * 8 * n_gu as usize * 4, 64).unwrap();
        let b_eo_sep = d.alloc_device(rows as usize * 8 * n_dn as usize * 4, 64).unwrap();
        let b_y_fused = d.alloc_device(rows as usize * n_dn as usize * 4, 64).unwrap();

        unsafe {
            l.copy(bx.ptr, x.as_ptr() as _, x.len() * 4, None).unwrap();
            l.copy(bti.ptr, top_ids.as_ptr() as _, top_ids.len() * 4, None).unwrap();
            l.copy(btw.ptr, top_w.as_ptr() as _, top_w.len() * 4, None).unwrap();
            l.copy(bso.ptr, so.as_ptr() as _, so.len() * 4, None).unwrap();
            l.copy(bsw.ptr, sh_w.as_ptr() as _, sh_w.len() * 4, None).unwrap();

            // Reference: separate moe_gemv_w4
            xmx.moe_gemv_w4(&l, w_gate, bx.ptr as _, bti.ptr as _, b_g_sep.ptr as _, rows, false).unwrap();
            xmx.moe_gemv_w4(&l, w_up, bx.ptr as _, bti.ptr as _, b_u_sep.ptr as _, rows, false).unwrap();
            // Fused gate+up+swiglu
            xmx.moe_gemv_w4_gu_swiglu(&l, w_gate, w_up, bx.ptr as _, bti.ptr as _, b_mid_fused.ptr as _, rows).unwrap();
            // Separate down from fused mid
            xmx.moe_gemv_w4(&l, w_down, b_mid_fused.ptr as _, bti.ptr as _, b_eo_sep.ptr as _, rows, true).unwrap();
            // Fused down+combine (mit Shared Expert)
            xmx.moe_gemv_w4_down_combine(
                &l, w_down, b_mid_fused.ptr as _, bti.ptr as _, btw.ptr as _,
                bso.ptr as _, bsw.ptr as _, b_y_fused.ptr as _, rows,
            ).unwrap();
        }
        l.sync().unwrap();

        let mut g_sep = vec![0.0f32; rows as usize * 8 * n_gu as usize];
        let mut u_sep = vec![0.0f32; rows as usize * 8 * n_gu as usize];
        let mut mid_fused = vec![0.0f32; rows as usize * 8 * n_gu as usize];
        let mut eo_sep = vec![0.0f32; rows as usize * 8 * n_dn as usize];
        let mut y_fused = vec![0.0f32; rows as usize * n_dn as usize];
        unsafe {
            l.copy(g_sep.as_mut_ptr() as _, b_g_sep.ptr as _, g_sep.len() * 4, None).unwrap();
            l.copy(u_sep.as_mut_ptr() as _, b_u_sep.ptr as _, u_sep.len() * 4, None).unwrap();
            l.copy(mid_fused.as_mut_ptr() as _, b_mid_fused.ptr as _, mid_fused.len() * 4, None).unwrap();
            l.copy(eo_sep.as_mut_ptr() as _, b_eo_sep.ptr as _, eo_sep.len() * 4, None).unwrap();
            l.copy(y_fused.as_mut_ptr() as _, b_y_fused.ptr as _, y_fused.len() * 4, None).unwrap();
        }
        l.sync().unwrap();

        let max_mid = mid_fused
            .iter()
            .zip(g_sep.iter().zip(&u_sep))
            .map(|(&m, (&g, &u))| (m - (g * sigmoid(g)) * u).abs())
            .fold(0.0f32, f32::max);
        let mut max_y = 0.0f32;
        for r in 0..rows as usize {
            for c in 0..n_dn as usize {
                let mut acc = sh_w[r] * so[r * n_dn as usize + c];
                for s in 0..8 {
                    acc = top_w[r * 8 + s].mul_add(eo_sep[(r * 8 + s) * n_dn as usize + c], acc);
                }
                max_y = max_y.max((y_fused[r * n_dn as usize + c] - acc).abs());
            }
        }
        // Fused down+combine ohne Shared Expert (so = null, shared_w = null)
        unsafe {
            xmx.moe_gemv_w4_down_combine(
                &l, w_down, b_mid_fused.ptr as _, bti.ptr as _, btw.ptr as _,
                std::ptr::null(), std::ptr::null(), b_y_fused.ptr as _, rows,
            ).unwrap();
            l.copy(y_fused.as_mut_ptr() as _, b_y_fused.ptr as _, y_fused.len() * 4, None).unwrap();
        }
        l.sync().unwrap();
        let mut max_y_nosh = 0.0f32;
        for r in 0..rows as usize {
            for c in 0..n_dn as usize {
                let mut acc = 0.0f32;
                for s in 0..8 {
                    acc = top_w[r * 8 + s].mul_add(eo_sep[(r * 8 + s) * n_dn as usize + c], acc);
                }
                max_y_nosh = max_y_nosh.max((y_fused[r * n_dn as usize + c] - acc).abs());
            }
        }
        println!("moe_w4_fused (rows={rows}, odd4={odd4}): max_mid={max_mid:.2e}, max_y={max_y:.2e}, max_y_nosh={max_y_nosh:.2e}");
        assert!(max_mid < 2e-5, "mid mismatch {max_mid}");
        assert!(max_y < 1e-5, "y mismatch {max_y}");
        assert!(max_y_nosh < 1e-5, "y_nosh mismatch {max_y_nosh}");

        // Bench 40 layers for rows=1, odd4=true
        if rows == 1 && odd4 {
            for _ in 0..5 {
                unsafe {
                    xmx.moe_gemv_w4_gu_swiglu(&l, w_gate, w_up, bx.ptr as _, bti.ptr as _, b_mid_fused.ptr as _, 1).unwrap();
                    xmx.moe_gemv_w4_down_combine(&l, w_down, b_mid_fused.ptr as _, bti.ptr as _, btw.ptr as _, bso.ptr as _, bsw.ptr as _, b_y_fused.ptr as _, 1).unwrap();
                }
            }
            l.sync().unwrap();
            let iters = 20;
            let t_old = Instant::now();
            for _ in 0..iters {
                for _ in 0..40 {
                    unsafe {
                        xmx.moe_gemv_w4(&l, w_gate, bx.ptr as _, bti.ptr as _, b_g_sep.ptr as _, 1, false).unwrap();
                        xmx.moe_gemv_w4(&l, w_up, bx.ptr as _, bti.ptr as _, b_u_sep.ptr as _, 1, false).unwrap();
                        xmx.moe_gemv_w4(&l, w_down, b_mid_fused.ptr as _, bti.ptr as _, b_eo_sep.ptr as _, 1, true).unwrap();
                    }
                }
            }
            l.sync().unwrap();
            let old_ms = t_old.elapsed().as_secs_f64() * 1e3 / iters as f64;

            let t_new = Instant::now();
            for _ in 0..iters {
                for _ in 0..40 {
                    unsafe {
                        xmx.moe_gemv_w4_gu_swiglu(&l, w_gate, w_up, bx.ptr as _, bti.ptr as _, b_mid_fused.ptr as _, 1).unwrap();
                        xmx.moe_gemv_w4_down_combine(&l, w_down, b_mid_fused.ptr as _, bti.ptr as _, btw.ptr as _, bso.ptr as _, bsw.ptr as _, b_y_fused.ptr as _, 1).unwrap();
                    }
                }
            }
            l.sync().unwrap();
            let new_ms = t_new.elapsed().as_secs_f64() * 1e3 / iters as f64;
            println!("B70 40L B=1 MoE W4: old (3 launches, w/o swiglu/combine) = {old_ms:.3} ms -> fused (2 launches, incl. swiglu+combine) = {new_ms:.3} ms");
        }
    }

    // -------------------------------------------------------------------------
    // 3. D1-v2: 64-B-koalesziertes W8-Dense-GEMV (sc32 hc_down, sc128 shexp & hc_up)
    // -------------------------------------------------------------------------
    for &(label, n, k, sc32, layers) in &[
        ("hc_down (80x 260x8192 sc32)", 260u32, 8192u32, true, 80usize),
        ("shexp_gu (80x 512x2048 sc128)", 512u32, 2048u32, false, 80usize),
        ("hc_up (80x 2048x256 sc128)", 2048u32, 256u32, false, 80usize),
    ] {
        let (wb, sb) = if sc32 { w8_dense_sc32_sizes(n, k) } else { w8_dense_sizes(n, k) };
        let w8: Vec<u32> = (0..wb / 4).map(|_| { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed }).collect();
        let sc: Vec<u16> = (0..sb / 2).map(|_| f32_to_f16(lcg(&mut seed) * 0.02)).collect();
        let bw8 = d.alloc_device(wb, 64).unwrap();
        let bsc = d.alloc_device(sb, 64).unwrap();
        unsafe {
            l.copy(bw8.ptr, w8.as_ptr() as _, wb, None).unwrap();
            l.copy(bsc.ptr, sc.as_ptr() as _, sb, None).unwrap();
        }
        let wd = W8DenseWeight { w8: bw8.ptr as _, sc: bsc.ptr as _, n, k };
        let x: Vec<f32> = (0..k as usize).map(|_| lcg(&mut seed) * 0.25).collect();
        let bx = d.alloc_device(x.len() * 4, 64).unwrap();
        let bout = d.alloc_device(n as usize * 4, 64).unwrap();
        unsafe {
            l.copy(bx.ptr, x.as_ptr() as _, x.len() * 4, None).unwrap();
            xmx.mm_decode_w8(&l, wd, sc32, bx.ptr as _, bout.ptr as _, 1).unwrap();
        }
        l.sync().unwrap();
        let mut got = vec![0.0f32; n as usize];
        unsafe { l.copy(got.as_mut_ptr() as _, bout.ptr as _, got.len() * 4, None).unwrap(); }
        l.sync().unwrap();

        // CPU reference
        let k_tiles = (k / 32) as usize;
        let sc_k = if sc32 { k_tiles } else { (k / 128) as usize };
        let mut max_err = 0.0f32;
        for (col, &got_v) in got.iter().enumerate() {
            let nt = col / 16;
            let c16 = col % 16;
            let mut acc = 0.0f32;
            for kt in 0..k_tiles {
                let s_idx = (nt * sc_k + if sc32 { kt } else { kt / 4 }) * 16 + c16;
                let s = f16_to_f32(sc[s_idx]);
                let tbase = (nt * k_tiles + kt) * 128;
                let mut dot = 0.0f32;
                for q in 0..8 {
                    let u = w8[tbase + q * 16 + c16];
                    let bs = u.to_le_bytes();
                    for j in 0..4 {
                        dot += (bs[j] as i8 as f32) * x[kt * 32 + q * 4 + j];
                    }
                }
                acc += dot * s;
            }
            max_err = max_err.max((got_v - acc).abs());
        }
        assert!(max_err < 2e-5, "{label} mismatch {max_err}");

        for _ in 0..5 {
            unsafe { xmx.mm_decode_w8(&l, wd, sc32, bx.ptr as _, bout.ptr as _, 1).unwrap(); }
        }
        l.sync().unwrap();
        let iters = 20;
        let t0 = Instant::now();
        for _ in 0..iters {
            for _ in 0..layers {
                unsafe { xmx.mm_decode_w8(&l, wd, sc32, bx.ptr as _, bout.ptr as _, 1).unwrap(); }
            }
        }
        l.sync().unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let gbs = ((wb + sb) as f64 * layers as f64) / (ms * 1e6);
        println!("B70 D1-v2 {label}: max_err={max_err:.2e}, {ms:.3} ms ({gbs:.1} GB/s)");

        // Verify rows=8 is 100% bit-identical to rows=1
        if sc32 {
            let x8: Vec<f32> = (0..8 * k as usize).map(|i| x[i % k as usize]).collect();
            let bx8 = d.alloc_device(x8.len() * 4, 64).unwrap();
            let bo8 = d.alloc_device(8 * n as usize * 4, 64).unwrap();
            unsafe {
                l.copy(bx8.ptr, x8.as_ptr() as _, x8.len() * 4, None).unwrap();
                xmx.mm_decode_w8(&l, wd, sc32, bx8.ptr as _, bo8.ptr as _, 8).unwrap();
            }
            l.sync().unwrap();
            let mut got8 = vec![0.0f32; 8 * n as usize];
            unsafe { l.copy(got8.as_mut_ptr() as _, bo8.ptr as _, got8.len() * 4, None).unwrap(); }
            l.sync().unwrap();
            for r in 0..8 {
                for (c, &v1) in got.iter().enumerate() {
                    assert_eq!(got8[r * n as usize + c].to_bits(), v1.to_bits(), "mm_decode_w8 B8 bit diff r={r} c={c}");
                }
            }
            println!("B70 D1-v2 {label} B8: 100% bit-identical to B1");
        }
    }

    // -------------------------------------------------------------------------
    // 4. GPU Argmax (vocab = 248_320, rows = 1 & 8, inkl. exaktem Tie-Break)
    // -------------------------------------------------------------------------
    let vocab = 248_320usize;
    let rows_am = 8usize;
    let mut logits: Vec<f32> = (0..rows_am * vocab).map(|_| lcg(&mut seed) * 10.0).collect();
    // Inject exact ties on row 0 and row 7 to verify smaller-ID tie-break
    logits[12345] = 42.5;
    logits[200000] = 42.5;
    logits[7 * vocab + 50] = 99.25;
    logits[7 * vocab + 248319] = 99.25;
    let b_lg = d.alloc_device(logits.len() * 4, 64).unwrap();
    let b_ids = d.alloc_device(rows_am * 4, 64).unwrap();
    let b_vals = d.alloc_device(rows_am * 4, 64).unwrap();
    unsafe {
        l.copy(b_lg.ptr, logits.as_ptr() as _, logits.len() * 4, None).unwrap();
        xmx.argmax_f32(&l, b_lg.ptr as _, b_ids.ptr as _, b_vals.ptr as _, rows_am as u32, vocab as u32).unwrap();
    }
    l.sync().unwrap();
    let mut got_ids = vec![0u32; rows_am];
    let mut got_vals = vec![0.0f32; rows_am];
    unsafe {
        l.copy(got_ids.as_mut_ptr() as _, b_ids.ptr as _, rows_am * 4, None).unwrap();
        l.copy(got_vals.as_mut_ptr() as _, b_vals.ptr as _, rows_am * 4, None).unwrap();
    }
    l.sync().unwrap();
    for r in 0..rows_am {
        let slice = &logits[r * vocab..(r + 1) * vocab];
        let mut bi = 0u32;
        let mut bv = f32::NEG_INFINITY;
        for (i, &v) in slice.iter().enumerate() {
            if v > bv { bv = v; bi = i as u32; }
        }
        assert_eq!(got_ids[r], bi, "argmax id mismatch row {r}");
        assert_eq!(got_vals[r].to_bits(), bv.to_bits(), "argmax val mismatch row {r}");
    }
    let iters = 50;
    let t_am = Instant::now();
    for _ in 0..iters {
        unsafe { xmx.argmax_f32(&l, b_lg.ptr as _, b_ids.ptr as _, b_vals.ptr as _, 1, vocab as u32).unwrap(); }
    }
    l.sync().unwrap();
    let am_us = t_am.elapsed().as_secs_f64() * 1e6 / iters as f64;
    println!("B70 GPU argmax_f32 (vocab=248320, B1..B8 exact tie-break): {am_us:.1} us");

    // -------------------------------------------------------------------------
    // 5. Langkontext-Decode Split-KV Attention (32K: 512 Gruppen = 2048 Tokens)
    // -------------------------------------------------------------------------
    let first = 32766u32; // full = 8191, selected = 512, tail_n = 3
    let total_toks = (first + 1) as usize;
    let qg: Vec<f32> = (0..16 * 512).map(|_| lcg(&mut seed) * 0.25).collect();
    let hist: Vec<u8> = (0..total_toks * 528).map(|i| {
        if i % 528 >= 512 {
            // float scale ~ 0.125 (0x3e000000)
            [0x00, 0x00, 0x00, 0x3e][(i % 528) % 4]
        } else {
            ((i * 37 + 13) & 0xff) as u8
        }
    }).collect();
    let groups: Vec<u32> = (0..512u32).map(|i| i * 15).collect();
    let counts = [512u32];
    let status = vec![0u8; total_toks * 4];
    let b_qg = d.alloc_device(qg.len() * 4, 64).unwrap();
    let b_hist = d.alloc_device(hist.len(), 64).unwrap();
    let b_grp = d.alloc_device(512 * 4, 64).unwrap();
    let b_cnt = d.alloc_device(4, 64).unwrap();
    let b_stat = d.alloc_device(status.len(), 64).unwrap();
    let b_o_ref = d.alloc_device(16 * 256 * 4, 64).unwrap();
    let b_o_sp = d.alloc_device(16 * 256 * 4, 64).unwrap();
    let mk_pool = || Pool {
        tokens: b_hist.ptr as _,
        status: b_stat.ptr as _,
        groups: b_grp.ptr as _,
        counts: b_cnt.ptr as _,
    };
    unsafe {
        l.copy(b_qg.ptr, qg.as_ptr() as _, qg.len() * 4, None).unwrap();
        l.copy(b_hist.ptr, hist.as_ptr() as _, hist.len(), None).unwrap();
        l.copy(b_grp.ptr, groups.as_ptr() as _, 512 * 4, None).unwrap();
        l.copy(b_cnt.ptr, counts.as_ptr() as _, 4, None).unwrap();
        l.copy(b_stat.ptr, status.as_ptr() as _, status.len(), None).unwrap();
        xmx.attention_f32(&l, first, 1, b_qg.ptr as _, b_o_ref.ptr as _, mk_pool()).unwrap();
        xmx.attention_decode_split(&l, first, 1, b_qg.ptr as _, b_o_sp.ptr as _, mk_pool()).unwrap();
    }
    l.sync().unwrap();
    let mut o_ref = vec![0.0f32; 16 * 256];
    let mut o_sp = vec![0.0f32; 16 * 256];
    unsafe {
        l.copy(o_ref.as_mut_ptr() as _, b_o_ref.ptr as _, o_ref.len() * 4, None).unwrap();
        l.copy(o_sp.as_mut_ptr() as _, b_o_sp.ptr as _, o_sp.len() * 4, None).unwrap();
    }
    l.sync().unwrap();
    let max_att = o_ref.iter().zip(&o_sp).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_att < 1e-5, "attention_decode_split mismatch {max_att}");

    let iters = 20;
    let t_ref = Instant::now();
    for _ in 0..iters {
        for _ in 0..10 {
            unsafe { xmx.attention_f32(&l, first, 1, b_qg.ptr as _, b_o_ref.ptr as _, mk_pool()).unwrap(); }
        }
    }
    l.sync().unwrap();
    let ref_ms = t_ref.elapsed().as_secs_f64() * 1e3 / iters as f64;

    let t_sp = Instant::now();
    for _ in 0..iters {
        for _ in 0..10 {
            unsafe { xmx.attention_decode_split(&l, first, 1, b_qg.ptr as _, b_o_sp.ptr as _, mk_pool()).unwrap(); }
        }
    }
    l.sync().unwrap();
    let sp_ms = t_sp.elapsed().as_secs_f64() * 1e3 / iters as f64;
    println!("B70 10L 32K Decode Attention: old 2-WG = {ref_ms:.3} ms -> split 32-WG = {sp_ms:.3} ms (max_err={max_att:.2e})");

    // -------------------------------------------------------------------------
    // 6. B8 (M=8) Dedicated ESIMD XMX-DPAS (367 TOPS) vs Scalar W8 GEMV
    // -------------------------------------------------------------------------
    for &(label, n, k, sc32, layers) in &[
        ("qkv_gate (30x 12288x2048 sc128)", 12288u32, 2048u32, false, 30usize),
        ("shexp_gu (80x 512x2048 sc128)", 512u32, 2048u32, false, 80usize),
        ("hc_down (80x 260x8192 sc32)", 260u32, 8192u32, true, 80usize),
    ] {
        let (wb, sb) = if sc32 { w8_dense_sc32_sizes(n, k) } else { w8_dense_sizes(n, k) };
        let w8: Vec<u32> = (0..wb / 4).map(|_| { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed }).collect();
        let sc: Vec<u16> = (0..sb / 2).map(|_| f32_to_f16(lcg(&mut seed) * 0.02)).collect();
        let bw8 = d.alloc_device(wb, 64).unwrap();
        let bsc = d.alloc_device(sb, 64).unwrap();
        let x8: Vec<f32> = (0..8 * k as usize).map(|_| lcg(&mut seed) * 0.25).collect();
        let bx8 = d.alloc_device(x8.len() * 4, 64).unwrap();
        let bo_simt = d.alloc_device(8 * n as usize * 4, 64).unwrap();
        let bo_dpas = d.alloc_device(8 * n as usize * 4, 64).unwrap();
        unsafe {
            l.copy(bw8.ptr, w8.as_ptr() as _, wb, None).unwrap();
            l.copy(bsc.ptr, sc.as_ptr() as _, sb, None).unwrap();
            l.copy(bx8.ptr, x8.as_ptr() as _, x8.len() * 4, None).unwrap();
        }
        let wd = W8DenseWeight { w8: bw8.ptr as _, sc: bsc.ptr as _, n, k };
        unsafe {
            xmx.mm_decode_w8(&l, wd, sc32, bx8.ptr as _, bo_simt.ptr as _, 8).unwrap();
            if sc32 {
                xmx.mm_w8a8_sc32(&l, 8, bx8.ptr as _, wd, bo_dpas.ptr as _, false).unwrap();
            } else {
                xmx.mm_w8a8(&l, 8, bx8.ptr as _, wd, bo_dpas.ptr as _, false).unwrap();
            }
        }
        l.sync().unwrap();
        let mut o_simt = vec![0.0f32; 8 * n as usize];
        let mut o_dpas = vec![0.0f32; 8 * n as usize];
        unsafe {
            l.copy(o_simt.as_mut_ptr() as _, bo_simt.ptr as _, o_simt.len() * 4, None).unwrap();
            l.copy(o_dpas.as_mut_ptr() as _, bo_dpas.ptr as _, o_dpas.len() * 4, None).unwrap();
        }
        l.sync().unwrap();
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&a, &b) in o_simt.iter().zip(&o_dpas) {
            let d = (a - b) as f64;
            num += d * d;
            den += (a as f64) * (a as f64);
        }
        let rel_l2 = (num / den.max(1e-12)).sqrt();
        assert!(rel_l2 < 0.015, "{label} B8 DPAS rel_l2 too high: {rel_l2}");

        let iters = 15;
        let t_simt = Instant::now();
        for _ in 0..iters {
            for _ in 0..layers {
                unsafe { xmx.mm_decode_w8(&l, wd, sc32, bx8.ptr as _, bo_simt.ptr as _, 8).unwrap(); }
            }
        }
        l.sync().unwrap();
        let simt_ms = t_simt.elapsed().as_secs_f64() * 1e3 / iters as f64;

        let t_dpas = Instant::now();
        for _ in 0..iters {
            for _ in 0..layers {
                unsafe {
                    if sc32 {
                        xmx.mm_w8a8_sc32(&l, 8, bx8.ptr as _, wd, bo_dpas.ptr as _, false).unwrap();
                    } else {
                        xmx.mm_w8a8(&l, 8, bx8.ptr as _, wd, bo_dpas.ptr as _, false).unwrap();
                    }
                }
            }
        }
        l.sync().unwrap();
        let dpas_ms = t_dpas.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let dpas_gbs = ((wb + sb) as f64 * layers as f64) / (dpas_ms * 1e6);
        println!("B70 B8 {label}: SIMT={simt_ms:.3} ms -> XMX-DPAS M=8={dpas_ms:.3} ms ({dpas_gbs:.1} GB/s, rel_l2={rel_l2:.4})");
    }
}
