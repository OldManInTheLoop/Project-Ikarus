//! B70-Genauigkeits- und 2K-Benchmark-Test für den nativen Level-Zero-ESIMD-FlashAttention-DPAS
//! (`ik_esimd_pool_dpas_dense`, 16Q/WG, 16 KB SLM, GRF=256):
//! 1. Vergleicht `Xmx::attention` (ESIMD) gegen `Xmx::attention_f32` (exaktes FP32) auf `rows = 64`.
//! 2. Misst 2K causal FlashAttention (`rows = 2048`, 10 QSA-Layer) gegen die bisherigen `50,7 ms`!

#![cfg(feature = "level-zero")]

use ikarus_l0::{CmdList, Device};
use ikarus_prefill::xmx::{Pool, Xmx};
use std::ffi::c_void;
use std::time::Instant;

fn copy(l: &CmdList, dst: *mut c_void, src: *const c_void, bytes: usize) {
    unsafe { l.copy(dst, src, bytes, None).unwrap() };
}

#[test]
#[ignore]
fn esimd_qsa_accuracy_and_2k_bench() {
    let d = Device::open(0xe223).expect("B70 öffnen");
    let l = d.compute_list(true).expect("In-Order CmdList");
    let mut xmx = Xmx::load(&d).expect("Xmx + ESIMD QSA laden");

    let rows = 2048u32;
    let mut h_qg = vec![0.0f32; rows as usize * 16 * 512];
    for (i, v) in h_qg.iter_mut().enumerate() {
        *v = (((i * 29 + 11) % 73) as f32 - 36.0) * 0.03;
    }
    // KV tokens: [rows, 528] (256 B K + 256 B V + 4x f32 scales [sk0, sk1, sv0, sv1])
    let mut h_tok = vec![0u8; rows as usize * 528];
    let mut st = 12345u32;
    for t in 0..rows as usize {
        let base = t * 528;
        for b in 0..512 {
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            h_tok[base + b] = (st >> 24) as u8;
        }
        let scales: [f32; 4] = [0.08, 0.09, 0.07, 0.06];
        for (si, &sc) in scales.iter().enumerate() {
            h_tok[base + 512 + si * 4..base + 512 + (si + 1) * 4]
                .copy_from_slice(&sc.to_le_bytes());
        }
    }
    let mut h_counts = vec![0u32; rows as usize];
    let mut h_groups = vec![0u32; rows as usize * 512];
    for r in 0..rows as usize {
        let full = (r + 1) / 4;
        h_counts[r] = full as u32;
        for g in 0..full {
            h_groups[r * 512 + g] = g as u32;
        }
    }
    let h_status = vec![0u8; rows as usize * 4];

    let d_qg = d.alloc_device(h_qg.len() * 4, 64).unwrap();
    let d_tok = d.alloc_device(h_tok.len(), 64).unwrap();
    let d_grp = d.alloc_device(h_groups.len() * 4, 64).unwrap();
    let d_cnt = d.alloc_device(h_counts.len() * 4, 64).unwrap();
    let d_st = d.alloc_device(h_status.len(), 64).unwrap();
    let d_out_ref = d.alloc_device(rows as usize * 16 * 256 * 4, 64).unwrap();
    let d_out_esimd = d.alloc_device(rows as usize * 16 * 256 * 4, 64).unwrap();

    copy(&l, d_qg.ptr, h_qg.as_ptr() as *const c_void, h_qg.len() * 4);
    copy(&l, d_tok.ptr, h_tok.as_ptr() as *const c_void, h_tok.len());
    copy(&l, d_grp.ptr, h_groups.as_ptr() as *const c_void, h_groups.len() * 4);
    copy(&l, d_cnt.ptr, h_counts.as_ptr() as *const c_void, h_counts.len() * 4);
    copy(&l, d_st.ptr, h_status.as_ptr() as *const c_void, h_status.len());

    let mk_pool = || Pool {
        tokens: d_tok.ptr,
        groups: d_grp.ptr,
        counts: d_cnt.ptr,
        status: d_st.ptr,
    };

    // 1. Genauigkeit auf rows = 64 (ESIMD vs. exaktes FP32 attention_f32)
    let acc_rows = 64u32;
    unsafe {
        xmx.attention_f32(&l, 0, acc_rows, d_qg.ptr, d_out_ref.ptr, mk_pool())
            .unwrap();
        xmx.attention(&l, 0, acc_rows, d_qg.ptr, d_out_esimd.ptr, mk_pool())
            .unwrap();
    }
    l.sync().unwrap();

    let n_acc = acc_rows as usize * 16 * 256;
    let mut h_ref = vec![0.0f32; n_acc];
    let mut h_got = vec![0.0f32; n_acc];
    copy(&l, h_ref.as_mut_ptr() as *mut c_void, d_out_ref.ptr, n_acc * 4);
    copy(&l, h_got.as_mut_ptr() as *mut c_void, d_out_esimd.ptr, n_acc * 4);
    l.sync().unwrap();

    let mut max_err = 0.0f32;
    let mut err2 = 0.0f64;
    let mut nr = 0.0f64;
    for i in 0..n_acc {
        let r = h_ref[i];
        let g = h_got[i];
        assert!(g.is_finite(), "non-finite at {i}");
        let diff = (r - g).abs();
        max_err = max_err.max(diff);
        err2 += (diff as f64) * (diff as f64);
        nr += (r as f64) * (r as f64);
    }
    let rel_l2 = (err2 / nr).sqrt();
    println!(
        "ESIMD QSA Accuracy (rows={acc_rows} vs attention_f32): max_abs_err={max_err:.6}, rel_l2={rel_l2:.6}"
    );
    assert!(max_err < 5e-3, "ESIMD QSA max_abs_err too high: {max_err}");

    // 2. 2K Benchmark (10 QSA-Layer)
    unsafe {
        xmx.attention(&l, 0, rows, d_qg.ptr, d_out_esimd.ptr, mk_pool())
            .unwrap();
    }
    l.sync().unwrap();
    let iters = 10;
    let t0 = Instant::now();
    for _ in 0..iters {
        unsafe {
            xmx.attention(&l, 0, rows, d_qg.ptr, d_out_esimd.ptr, mk_pool())
                .unwrap();
        }
    }
    l.sync().unwrap();
    let ms_layer = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
    println!(
        "2K ESIMD FlashAttention-DPAS (16Q/WG, 16KB SLM): {ms_layer:.3} ms/layer -> {:.1} ms (10L, vorher 50.7 ms)",
        ms_layer * 10.0
    );

    // 3. Sparse Attention (>2048, 32K-Regime): Genauigkeit (first=4096, rows=64) + Speed (rows=2048)
    let sp_first = 4096u32;
    let sp_hist = (sp_first + rows) as usize;
    let mut h_tok_sp = vec![0u8; sp_hist * 528];
    for t in 0..sp_hist {
        let base = t * 528;
        h_tok_sp[base..base + 528].copy_from_slice(&h_tok[(t % rows as usize) * 528..((t % rows as usize) + 1) * 528]);
    }
    let h_st_sp = vec![0u8; sp_hist * 4];
    let mut h_cnt_sp = vec![512u32; rows as usize];
    let mut h_grp_sp = vec![0u32; rows as usize * 512];
    for r in 0..rows as usize {
        let full = (sp_first as usize + r + 1) / 4;
        let sel = full.min(512);
        h_cnt_sp[r] = sel as u32;
        for g in 0..sel {
            // Streng monoton steigende Gruppen im Bereich [0..full)
            h_grp_sp[r * 512 + g] = ((g * full) / sel) as u32;
        }
    }
    let d_tok_sp = d.alloc_device(h_tok_sp.len(), 64).unwrap();
    let d_st_sp = d.alloc_device(h_st_sp.len(), 64).unwrap();
    let d_grp_sp = d.alloc_device(h_grp_sp.len() * 4, 64).unwrap();
    let d_cnt_sp = d.alloc_device(h_cnt_sp.len() * 4, 64).unwrap();
    copy(&l, d_tok_sp.ptr, h_tok_sp.as_ptr() as *const c_void, h_tok_sp.len());
    copy(&l, d_st_sp.ptr, h_st_sp.as_ptr() as *const c_void, h_st_sp.len());
    copy(&l, d_grp_sp.ptr, h_grp_sp.as_ptr() as *const c_void, h_grp_sp.len() * 4);
    copy(&l, d_cnt_sp.ptr, h_cnt_sp.as_ptr() as *const c_void, h_cnt_sp.len() * 4);
    let mk_sp = || Pool {
        tokens: d_tok_sp.ptr,
        groups: d_grp_sp.ptr,
        counts: d_cnt_sp.ptr,
        status: d_st_sp.ptr,
    };
    unsafe {
        xmx.attention_f32(&l, sp_first, acc_rows, d_qg.ptr, d_out_ref.ptr, mk_sp()).unwrap();
        xmx.attention(&l, sp_first, acc_rows, d_qg.ptr, d_out_esimd.ptr, mk_sp()).unwrap();
    }
    l.sync().unwrap();
    copy(&l, h_ref.as_mut_ptr() as *mut c_void, d_out_ref.ptr, n_acc * 4);
    copy(&l, h_got.as_mut_ptr() as *mut c_void, d_out_esimd.ptr, n_acc * 4);
    l.sync().unwrap();
    let (mut sp_max, mut sp_e2, mut sp_nr) = (0.0f32, 0.0f64, 0.0f64);
    for i in 0..n_acc {
        assert!(h_got[i].is_finite(), "sparse non-finite at {i}");
        let diff = (h_ref[i] - h_got[i]).abs();
        sp_max = sp_max.max(diff);
        sp_e2 += (diff as f64).powi(2);
        sp_nr += (h_ref[i] as f64).powi(2);
    }
    println!(
        "ESIMD Sparse QSA Accuracy (first={sp_first}, rows={acc_rows} vs f32): max_abs_err={sp_max:.6}, rel_l2={:.6}",
        (sp_e2 / sp_nr).sqrt()
    );
    assert!(sp_max < 5e-3, "ESIMD Sparse QSA max_abs_err too high: {sp_max}");

    unsafe { xmx.attention(&l, sp_first, rows, d_qg.ptr, d_out_esimd.ptr, mk_sp()).unwrap(); }
    l.sync().unwrap();
    let t_sp = Instant::now();
    for _ in 0..5 {
        unsafe { xmx.attention(&l, sp_first, rows, d_qg.ptr, d_out_esimd.ptr, mk_sp()).unwrap(); }
    }
    l.sync().unwrap();
    let sp_ms_2k = t_sp.elapsed().as_secs_f64() * 1e3 / 5.0;
    println!(
        "Sparse ESIMD QSA (first={sp_first}, 2K rows, 2048 KV/row): {sp_ms_2k:.3} ms/layer -> 32K (30720 rows x 10L) ~ {:.0} ms",
        sp_ms_2k * 15.0 * 10.0
    );

    for p in [d_qg, d_tok, d_grp, d_cnt, d_st, d_out_ref, d_out_esimd, d_tok_sp, d_st_sp, d_grp_sp, d_cnt_sp] {
        let _ = unsafe { d.free(p.ptr) };
    }
}
