use ikarus_decode::aot::DECODE_IQ_EXPERTS_ZEBIN;
use ikarus_l0::Device;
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

fn q4k_scale_min(sc: &[u8; 12], j: usize) -> (u8, u8) {
    if j < 4 {
        (sc[j] & 63, sc[j + 4] & 63)
    } else {
        (
            (sc[j + 4] & 0x0f) | ((sc[j - 4] >> 6) << 4),
            (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
        )
    }
}

fn ref_q4k_row(row: &[u8], act: &[f32]) -> f32 {
    let n_blk = act.len() / 256;
    let mut acc = 0.0f32;
    for b in 0..n_blk {
        let bp = &row[b * 144..(b + 1) * 144];
        let d = f16_to_f32(u16::from_le_bytes([bp[0], bp[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([bp[2], bp[3]]));
        let sc: [u8; 12] = bp[4..16].try_into().unwrap();
        let qs = &bp[16..144];
        for ig in 0..4 {
            let (s0, m0) = q4k_scale_min(&sc, ig * 2);
            let (s1, m1) = q4k_scale_min(&sc, ig * 2 + 1);
            let d0 = d * s0 as f32;
            let mn0 = dmin * m0 as f32;
            let d1 = d * s1 as f32;
            let mn1 = dmin * m1 as f32;
            for l in 0..32 {
                let q = qs[ig * 32 + l];
                let k0 = b * 256 + ig * 64 + l;
                acc += (d0 * (q & 0x0f) as f32 - mn0) * act[k0];
                acc += (d1 * (q >> 4) as f32 - mn1) * act[k0 + 32];
            }
        }
    }
    acc
}

fn ref_q8_row(row: &[u8], act: &[f32]) -> f32 {
    let n_blk = act.len() / 32;
    let mut acc = 0.0f32;
    for b in 0..n_blk {
        let bp = &row[b * 34..(b + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([bp[0], bp[1]]));
        let mut dot = 0.0f32;
        for i in 0..32 {
            dot += (bp[2 + i] as i8 as f32) * act[b * 32 + i];
        }
        acc += d * dot;
    }
    acc
}

#[test]
#[ignore]
fn mtp_block40_moe_q4k_and_q8_b70_verify_and_bench() {
    let d = Device::open(0xe223).expect("B70 open");
    let l = d.compute_list(true).expect("in-order list");
    let m = d.module_native(DECODE_IQ_EXPERTS_ZEBIN).expect("load iq module");
    let k_q4k = m.kernel("decode_moe_q4_k_gemv").expect("q4_k kernel");
    let k_q8 = m.kernel("decode_moe_q8_0_gemv").expect("q8_0 kernel");
    k_q4k.group_size(16, 8, 1).unwrap();
    k_q8.group_size(16, 8, 1).unwrap();

    let mut seed = 4242u32;
    let e_cnt = 16usize;

    for &(name, n, k, act_per_expert, rows) in &[
        ("gate/up B1", 512u32, 2048u32, false, 1u32),
        ("down B1", 2048u32, 512u32, true, 1u32),
        ("gate/up B4", 512u32, 2048u32, false, 4u32),
    ] {
        let top_ids: Vec<u32> = (0..rows as usize * 8)
            .map(|i| ((i * 5 + 3) % e_cnt) as u32)
            .collect();
        let a_rows = if act_per_expert { rows as usize * 8 } else { rows as usize };
        let act: Vec<f32> = (0..a_rows * k as usize).map(|_| lcg(&mut seed) * 0.25).collect();
        let b_act = d.alloc_device(act.len() * 4, 64).unwrap();
        let b_tid = d.alloc_device(top_ids.len() * 4, 64).unwrap();
        let b_out = d.alloc_device(rows as usize * 8 * n as usize * 4, 64).unwrap();
        unsafe {
            l.copy(b_act.ptr, act.as_ptr() as _, act.len() * 4, None).unwrap();
            l.copy(b_tid.ptr, top_ids.as_ptr() as _, top_ids.len() * 4, None).unwrap();
        }

        // Q4_K
        let q4_row_bytes = (k as usize / 256) * 144;
        let q4_exp_bytes = n as usize * q4_row_bytes;
        let mut q4_w = vec![0u8; e_cnt * q4_exp_bytes];
        for blk in q4_w.as_chunks_mut::<144>().0 {
            let d_h = f32_to_f16(lcg(&mut seed).abs() * 0.05).to_le_bytes();
            let dm_h = f32_to_f16(lcg(&mut seed).abs() * 0.02).to_le_bytes();
            blk[0..2].copy_from_slice(&d_h);
            blk[2..4].copy_from_slice(&dm_h);
            for b in &mut blk[4..] {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *b = (seed >> 24) as u8;
            }
        }
        let b_q4 = d.alloc_device(q4_w.len(), 64).unwrap();
        unsafe {
            l.copy(b_q4.ptr, q4_w.as_ptr() as _, q4_w.len(), None).unwrap();
            k_q4k.ptr(0, b_q4.ptr as *const c_void).unwrap();
            k_q4k.ptr(1, b_act.ptr as *const c_void).unwrap();
            k_q4k.ptr(2, b_tid.ptr as *const c_void).unwrap();
            k_q4k.ptr(3, std::ptr::null()).unwrap();
            k_q4k.ptr(4, b_out.ptr as *const c_void).unwrap();
            k_q4k.arg(5, q4_exp_bytes as u64).unwrap();
            k_q4k.arg(6, n).unwrap();
            k_q4k.arg(7, k).unwrap();
            k_q4k.arg(8, rows).unwrap();
            k_q4k.arg(9, 1u32).unwrap();
            k_q4k.arg(10, u32::from(act_per_expert)).unwrap();
            l.launch(&k_q4k, [n.div_ceil(8), 8, 1]).unwrap();
        }
        l.sync().unwrap();
        let mut got = vec![0.0f32; rows as usize * 8 * n as usize];
        unsafe { l.copy(got.as_mut_ptr() as _, b_out.ptr as _, got.len() * 4, None).unwrap(); }
        l.sync().unwrap();
        let mut max_q4 = 0.0f32;
        let mut max_q4_ref = 1.0f32;
        for r in 0..rows as usize {
            for slot in 0..8 {
                let e = top_ids[r * 8 + slot] as usize;
                let a_idx = if act_per_expert { r * 8 + slot } else { r };
                let ar = &act[a_idx * k as usize..(a_idx + 1) * k as usize];
                for col in 0..n as usize {
                    let wr = &q4_w[e * q4_exp_bytes + col * q4_row_bytes..e * q4_exp_bytes + (col + 1) * q4_row_bytes];
                    let want = ref_q4k_row(wr, ar);
                    max_q4_ref = max_q4_ref.max(want.abs());
                    max_q4 = max_q4.max((got[(r * 8 + slot) * n as usize + col] - want).abs());
                }
            }
        }
        assert!(max_q4 / max_q4_ref < 1e-5, "Q4_K {name} mismatch {max_q4} (ref {max_q4_ref})");

        // Q8_0
        let q8_row_bytes = (k as usize / 32) * 34;
        let q8_exp_bytes = n as usize * q8_row_bytes;
        let mut q8_w = vec![0u8; e_cnt * q8_exp_bytes];
        for blk in q8_w.as_chunks_mut::<34>().0 {
            let d_h = f32_to_f16(lcg(&mut seed).abs() * 0.02).to_le_bytes();
            blk[0..2].copy_from_slice(&d_h);
            for b in &mut blk[2..] {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *b = (seed >> 24) as u8;
            }
        }
        let b_q8 = d.alloc_device(q8_w.len(), 64).unwrap();
        unsafe {
            l.copy(b_q8.ptr, q8_w.as_ptr() as _, q8_w.len(), None).unwrap();
            k_q8.ptr(0, b_q8.ptr as *const c_void).unwrap();
            k_q8.ptr(1, b_act.ptr as *const c_void).unwrap();
            k_q8.ptr(2, b_tid.ptr as *const c_void).unwrap();
            k_q8.ptr(3, std::ptr::null()).unwrap();
            k_q8.ptr(4, b_out.ptr as *const c_void).unwrap();
            k_q8.arg(5, q8_exp_bytes as u64).unwrap();
            k_q8.arg(6, n).unwrap();
            k_q8.arg(7, k).unwrap();
            k_q8.arg(8, rows).unwrap();
            k_q8.arg(9, 1u32).unwrap();
            k_q8.arg(10, u32::from(act_per_expert)).unwrap();
            l.launch(&k_q8, [n.div_ceil(8), 8, 1]).unwrap();
        }
        l.sync().unwrap();
        unsafe { l.copy(got.as_mut_ptr() as _, b_out.ptr as _, got.len() * 4, None).unwrap(); }
        l.sync().unwrap();
        let mut max_q8 = 0.0f32;
        let mut max_q8_ref = 1.0f32;
        for r in 0..rows as usize {
            for slot in 0..8 {
                let e = top_ids[r * 8 + slot] as usize;
                let a_idx = if act_per_expert { r * 8 + slot } else { r };
                let ar = &act[a_idx * k as usize..(a_idx + 1) * k as usize];
                for col in 0..n as usize {
                    let wr = &q8_w[e * q8_exp_bytes + col * q8_row_bytes..e * q8_exp_bytes + (col + 1) * q8_row_bytes];
                    let want = ref_q8_row(wr, ar);
                    max_q8_ref = max_q8_ref.max(want.abs());
                    max_q8 = max_q8.max((got[(r * 8 + slot) * n as usize + col] - want).abs());
                }
            }
        }
        assert!(max_q8 / max_q8_ref < 1e-5, "Q8_0 {name} mismatch {max_q8} (ref {max_q8_ref})");

        // Quick 1-layer timing for B1
        if rows == 1 {
            let iters = 50;
            let t4 = Instant::now();
            for _ in 0..iters {
                l.launch(&k_q4k, [n.div_ceil(8), 8, 1]).unwrap();
            }
            l.sync().unwrap();
            let us4 = t4.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let t8 = Instant::now();
            for _ in 0..iters {
                l.launch(&k_q8, [n.div_ceil(8), 8, 1]).unwrap();
            }
            l.sync().unwrap();
            let us8 = t8.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!("B70 MTP Block 40 {name}: Q4_K max_err={max_q4:.2e} ({us4:.1} us) | Q8_0 max_err={max_q8:.2e} ({us8:.1} us)");
        } else {
            println!("B70 MTP Block 40 {name}: Q4_K max_err={max_q4:.2e} | Q8_0 max_err={max_q8:.2e}");
        }
    }
}
