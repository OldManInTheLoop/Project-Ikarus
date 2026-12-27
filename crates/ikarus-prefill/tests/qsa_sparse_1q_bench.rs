#![cfg(feature = "level-zero")]

use ikarus_l0::Device;
use ikarus_prefill::xmx::{ESIMD_QSA_ZEBIN, Pool, Xmx, ZEBIN};
use std::ffi::c_void;
use std::time::Instant;

fn lcg(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    ((*seed >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
}

#[test]
#[ignore]
fn qsa_sparse_1q_vs_mrq_32k_b70() {
    let dev = Device::open(0xe223).expect("B70 open");
    let list = dev.compute_list(true).expect("in-order list");
    let mut xmx = Xmx::load(&dev).expect("Xmx load");
    let cl_mod = dev.module_native(ZEBIN).expect("ZEBIN");
    let eq_mod = dev.module_native(ESIMD_QSA_ZEBIN).expect("ESIMD_QSA");

    let k_ref = cl_mod.kernel("prefill_pool").unwrap();
    k_ref.group_size(128, 1, 1).unwrap();
    let k_union = cl_mod.kernel("prefill_qsa_union_mrq").unwrap();
    k_union.group_size(16, 1, 1).unwrap();
    let k_mrq = eq_mod.kernel("_ZTS29ik_esimd_pool_dpas_sparse_mrq").unwrap();
    k_mrq.group_size(16, 1, 1).unwrap();

    // 32K context: first = 30720, rows = 2048 -> full in [7680..8192], 512 selected groups/row
    let first = 30_720u32;
    let rows = 2048u32;
    let total_toks = (first + rows) as usize;
    let mut seed = 0x7711_2233u32;

    // 1. Allocate & fill realistic IKV4 history (32K * 528 B = 17.3 MB)
    let mut history = vec![0u8; total_toks * 528];
    for t in 0..total_toks {
        let base = t * 528;
        for b in &mut history[base..base + 512] {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (seed >> 24) as u8;
        }
        // sk0, sk1, sv0, sv1
        let scales = [0.08f32, 0.08f32, 0.05f32, 0.05f32];
        for (i, s) in scales.iter().enumerate() {
            history[base + 512 + i * 4..base + 512 + (i + 1) * 4].copy_from_slice(&s.to_le_bytes());
        }
    }
    let status = vec![0u8; total_toks * 4];
    let qg: Vec<f32> = (0..rows as usize * 8192).map(|_| lcg(&mut seed) * 0.3).collect();

    // Realistic sparse Top-512 groups per row (~35% overlap between neighbors -> ~2800 union/16Q)
    let mut groups = vec![0u32; rows as usize * 512];
    let counts = vec![512u32; rows as usize];
    for r in 0..rows as usize {
        let full = ((first + r as u32 + 1) / 4) as usize;
        let row_g = &mut groups[r * 512..(r + 1) * 512];
        // Mix of shared recent/anchor groups (~180) + per-row sparse groups (~332) across 0..full
        let mut set = Vec::with_capacity(512);
        for g in 0..64 {
            set.push(g as u32);
        }
        for g in (full - 116)..full {
            set.push(g as u32);
        }
        let span = full - 180;
        let stride = (span / 332).max(1);
        let shift = (r * 17) % stride.max(1);
        for j in 0..332 {
            let g = 64 + ((j * stride + shift) % span);
            set.push(g as u32);
        }
        set.sort_unstable();
        set.dedup();
        let mut fill = 64u32;
        while set.len() < 512 {
            if !set.contains(&fill) {
                set.push(fill);
            }
            fill += 1;
        }
        set.sort_unstable();
        row_g.copy_from_slice(&set[..512]);
    }

    let d_qg = dev.alloc_device(qg.len() * 4, 64).unwrap();
    let d_hist = dev.alloc_device(history.len(), 64).unwrap();
    let d_status = dev.alloc_device(status.len(), 64).unwrap();
    let d_grp = dev.alloc_device(groups.len() * 4, 64).unwrap();
    let d_cnt = dev.alloc_device(counts.len() * 4, 64).unwrap();
    let d_out_ref = dev.alloc_device(rows as usize * 4096 * 4, 64).unwrap();
    let d_out_mrq = dev.alloc_device(rows as usize * 4096 * 4, 64).unwrap();
    let d_out_1q = dev.alloc_device(rows as usize * 4096 * 4, 64).unwrap();
    let d_u_ent = dev.alloc_device(rows.div_ceil(16) as usize * 8192 * 4, 64).unwrap();
    let d_u_len = dev.alloc_device(rows.div_ceil(16) as usize * 4, 64).unwrap();
    let d_r_val = dev.alloc_device(rows as usize * 4, 64).unwrap();

    unsafe {
        list.copy(d_qg.ptr, qg.as_ptr() as _, qg.len() * 4, None).unwrap();
        list.copy(d_hist.ptr, history.as_ptr() as _, history.len(), None).unwrap();
        list.copy(d_status.ptr, status.as_ptr() as _, status.len(), None).unwrap();
        list.copy(d_grp.ptr, groups.as_ptr() as _, groups.len() * 4, None).unwrap();
        list.copy(d_cnt.ptr, counts.as_ptr() as _, counts.len() * 4, None).unwrap();
    }
    list.sync().unwrap();

    // 1. Accuracy check on first 64 rows (covers tail_n = 0,1,2,3) vs exact FP32 prefill_pool & mrq
    let chk_rows = 64u32;
    k_ref.ptr(0, d_qg.ptr as _).unwrap();
    k_ref.ptr(1, d_hist.ptr as _).unwrap();
    k_ref.ptr(2, d_out_ref.ptr as _).unwrap();
    k_ref.arg(3, chk_rows).unwrap();
    k_ref.arg(4, first).unwrap();
    k_ref.ptr(5, d_grp.ptr as _).unwrap();
    k_ref.ptr(6, d_cnt.ptr as _).unwrap();
    k_ref.ptr(7, d_status.ptr as _).unwrap();
    list.launch(&k_ref, [2, chk_rows, 1]).unwrap();

    let run_mrq = |r_cnt: u32, out_p: *mut c_void| {
        k_union.ptr(0, d_grp.ptr as _).unwrap();
        k_union.ptr(1, d_cnt.ptr as _).unwrap();
        k_union.ptr(2, d_u_ent.ptr as _).unwrap();
        k_union.ptr(3, d_u_len.ptr as _).unwrap();
        k_union.ptr(4, d_r_val.ptr as _).unwrap();
        k_union.arg(5, r_cnt).unwrap();
        k_union.arg(6, first).unwrap();
        list.launch(&k_union, [r_cnt.div_ceil(16), 1, 1]).unwrap();

        k_mrq.ptr(0, d_qg.ptr as _).unwrap();
        k_mrq.ptr(1, d_hist.ptr as _).unwrap();
        k_mrq.ptr(2, out_p as _).unwrap();
        k_mrq.arg(3, r_cnt).unwrap();
        k_mrq.arg(4, first).unwrap();
        k_mrq.ptr(5, d_u_ent.ptr as _).unwrap();
        k_mrq.ptr(6, d_u_len.ptr as _).unwrap();
        k_mrq.ptr(7, d_r_val.ptr as _).unwrap();
        k_mrq.ptr(8, d_status.ptr as _).unwrap();
        list.launch(&k_mrq, [2, r_cnt.div_ceil(16), 1]).unwrap();
    };
    run_mrq(chk_rows, d_out_mrq.ptr);

    // #536: dispatch 1Q explicitly so the benchmark cannot compare MRQ to itself.
    let k_1q = eq_mod.kernel("_ZTS28ik_esimd_pool_dpas_sparse_1q").unwrap();
    k_1q.group_size(16, 1, 1).unwrap();
    let run_1q = |n: u32| {
        k_1q.ptr(0, d_qg.ptr as _).unwrap();
        k_1q.ptr(1, d_hist.ptr as _).unwrap();
        k_1q.ptr(2, d_out_1q.ptr as _).unwrap();
        k_1q.arg(3, n).unwrap();
        k_1q.arg(4, first).unwrap();
        k_1q.ptr(5, d_grp.ptr as _).unwrap();
        k_1q.ptr(6, d_cnt.ptr as _).unwrap();
        k_1q.ptr(7, d_status.ptr as _).unwrap();
        list.launch(&k_1q, [2, n, 1]).unwrap();
    };
    let mk_pool = || Pool {
        tokens: d_hist.ptr as _,
        groups: d_grp.ptr as _,
        counts: d_cnt.ptr as _,
        status: d_status.ptr as _,
    };
    unsafe {
        xmx.attention(&list, first, chk_rows, d_qg.ptr as _, d_out_1q.ptr as _, mk_pool()).unwrap();
    }
    list.sync().unwrap();

    let rd = |p: *mut c_void| -> Vec<f32> {
        let mut v = vec![0f32; chk_rows as usize * 4096];
        unsafe { list.copy(v.as_mut_ptr() as _, p, v.len() * 4, None).unwrap(); }
        list.sync().unwrap();
        v
    };
    let o_ref = rd(d_out_ref.ptr);
    let o_mrq = rd(d_out_mrq.ptr);
    // The production dispatcher must reproduce the explicit MRQ reference bit for bit.
    let default_out = rd(d_out_1q.ptr);
    assert!(default_out.iter().zip(&o_mrq).all(|(x, y)| x.to_bits() == y.to_bits()));
    run_1q(chk_rows);
    let o_1q = rd(d_out_1q.ptr);
    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    };
    let d_mrq_ref = max_diff(&o_mrq, &o_ref);
    let d_1q_ref = max_diff(&o_1q, &o_ref);
    let d_1q_mrq = max_diff(&o_1q, &o_mrq);
    println!(
        "32K Sparse Attention accuracy (64 rows, tail 0..3): max|mrq - fp32| = {d_mrq_ref:.2e} | max|1q - fp32| = {d_1q_ref:.2e} | max|1q - mrq| = {d_1q_mrq:.2e}"
    );
    assert!(d_1q_ref < 5e-4, "sparse_1q accuracy failed: {d_1q_ref}");

    // 2. 32K Prefill benchmark: 10 QSA layers x 2048 rows (realistic ~2800 union vs 512 exact)
    run_mrq(rows, d_out_mrq.ptr);
    run_1q(rows);
    list.sync().unwrap();

    let mut u_lens = vec![0u32; rows.div_ceil(16) as usize];
    unsafe { list.copy(u_lens.as_mut_ptr() as _, d_u_len.ptr, u_lens.len() * 4, None).unwrap(); }
    list.sync().unwrap();
    let avg_union = u_lens.iter().map(|&x| x as f64).sum::<f64>() / u_lens.len() as f64;

    let t_mrq = Instant::now();
    for _ in 0..10 {
        run_mrq(rows, d_out_mrq.ptr);
    }
    list.sync().unwrap();
    let ms_mrq = t_mrq.elapsed().as_secs_f64() * 1e3;

    let t_1q = Instant::now();
    for _ in 0..10 {
        run_1q(rows);
    }
    list.sync().unwrap();
    let ms_1q = t_1q.elapsed().as_secs_f64() * 1e3;

    println!(
        "32K 2K-chunk (10 QSA layers, avg 16Q-union = {avg_union:.0} groups vs 512):\n  sparse_mrq (default) = {ms_mrq:.2} ms\n  sparse_1q  (experiment) = {ms_1q:.2} ms  ({:.2}x faster!)",
        ms_mrq / ms_1q.max(1e-6)
    );
}
