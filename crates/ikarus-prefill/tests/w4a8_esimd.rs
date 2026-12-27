//! B70-Integrations- und Genauigkeitstest für Load-Time 4-Bit-DPAS-B + natives Level-Zero-ESIMD-W4A8:
//! 1. Prüft, dass `Xmx::load` das `icpx`-kompilierte Level-Zero-zebin (`esimd_w4a8.bin`) ohne
//!    SYCL-Runtime lädt.
//! 2. Prüft `repack_expert_w4` + `moe_ffn_w4a8` (variable Routing-Verteilung über 256 Experten,
//!    FP32- und FP16-Ausgabe) gegen die exakte FP32-Referenz (`Path::F32`).
//! 3. Misst den echten 2K-End-to-End-Durchsatz (`pack_expert_a_w4a8 + esimd_gu + esimd_dn`,
//!    hochgerechnet auf 40 Layer) sowie die einmalige Repack-Zeit je Expertentensor.

#![cfg(feature = "level-zero")]

use ikarus_l0::Device;
use ikarus_loader::GgmlType;
use ikarus_prefill::xmx::{Path, Product, Routes, W4ExpertWeight, Xmx, w4_expert_sizes};
use std::ffi::c_void;
use std::time::Instant;

fn make_lut() -> Vec<u8> {
    // Minimaler IQ3_S-LUT-Puffer (17536 Bytes): Offset 15488 enthält 512 x 4 Magnituden in {1,3,..,15}.
    let mut lut = vec![0u8; 17536];
    for id in 0..512usize {
        for z in 0..4usize {
            let idx = (id * 7 + z * 3 + 1) & 7;
            lut[15488 + 4 * id + z] = (2 * idx + 1) as u8;
        }
    }
    lut
}

fn fill_iq3s_weights(e: usize, n: usize, k: usize, seed: u32) -> Vec<u8> {
    let blocks_per_row = k / 256;
    let total_blocks = e * n * blocks_per_row;
    let mut buf = vec![0u8; total_blocks * 110];
    let mut st = seed;
    for b in 0..total_blocks {
        let base = b * 110;
        // FP16 d = 0.001 (~0x1419) -> realistische Gewichtsskala ohne Überlauf
        buf[base] = 0x19;
        buf[base + 1] = 0x14;
        for i in 2..110 {
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            buf[base + i] = (st >> 24) as u8;
        }
    }
    buf
}

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    if e == 0 {
        if m == 0 {
            return f32::from_bits(s);
        }
        let v = (m as f32) * (2.0f32).powi(-24);
        return if s != 0 { -v } else { v };
    }
    if e == 31 {
        return f32::from_bits(s | 0x7f80_0000 | (m << 13));
    }
    f32::from_bits(s | ((e + 112) << 23) | (m << 13))
}

fn copy(l: &ikarus_l0::CmdList, dst: *mut c_void, src: *const c_void, bytes: usize) {
    unsafe { l.copy(dst, src, bytes, None).unwrap() };
}

#[test]
#[ignore]
fn w4a8_esimd_accuracy_and_2k_bench() {
    let d = Device::open(0xe223).expect("B70 öffnen");
    let l = d.compute_list(true).expect("In-Order CmdList");
    let mut xmx = Xmx::load(&d).expect("Xmx + ESIMD zebin laden");

    let e = 256u32;
    let n_gu = 512u32;
    let k_gu = 2048u32;
    let n_dn = 2048u32;
    let k_dn = 512u32;

    // 1. Gewichte erzeugen & auf GPU hochladen
    let lut_host = make_lut();
    let d_lut = d.alloc_device(lut_host.len(), 64).unwrap();
    copy(&l, d_lut.ptr, lut_host.as_ptr() as *const c_void, lut_host.len());

    let h_gate = fill_iq3s_weights(e as usize, n_gu as usize, k_gu as usize, 11);
    let h_up = fill_iq3s_weights(e as usize, n_gu as usize, k_gu as usize, 29);
    let h_down = fill_iq3s_weights(e as usize, n_dn as usize, k_dn as usize, 47);

    let d_gate_raw = d.alloc_device(h_gate.len(), 64).unwrap();
    let d_up_raw = d.alloc_device(h_up.len(), 64).unwrap();
    let d_down_raw = d.alloc_device(h_down.len(), 64).unwrap();
    copy(&l, d_gate_raw.ptr, h_gate.as_ptr() as *const c_void, h_gate.len());
    copy(&l, d_up_raw.ptr, h_up.as_ptr() as *const c_void, h_up.len());
    copy(&l, d_down_raw.ptr, h_down.as_ptr() as *const c_void, h_down.len());
    l.sync().unwrap();

    // 2. GPU-Load-Time-Repacking ins 4-Bit-DPAS-B-Layout messen
    let (gu_w4_b, gu_sc_b) = w4_expert_sizes(e, n_gu, k_gu);
    let (dn_w4_b, dn_sc_b) = w4_expert_sizes(e, n_dn, k_dn);
    let d_bg_w4 = d.alloc_device(gu_w4_b, 64).unwrap();
    let d_bg_sc = d.alloc_device(gu_sc_b, 64).unwrap();
    let d_bu_w4 = d.alloc_device(gu_w4_b, 64).unwrap();
    let d_bu_sc = d.alloc_device(gu_sc_b, 64).unwrap();
    let d_bd_w4 = d.alloc_device(dn_w4_b, 64).unwrap();
    let d_bd_sc = d.alloc_device(dn_sc_b, 64).unwrap();

    let t_rep0 = Instant::now();
    unsafe {
        xmx.repack_expert_w4(
            &l,
            GgmlType::IQ3S,
            e,
            n_gu,
            k_gu,
            d_gate_raw.ptr,
            d_lut.ptr,
            d_bg_w4.ptr,
            d_bg_sc.ptr,
        )
        .unwrap();
        xmx.repack_expert_w4(
            &l,
            GgmlType::IQ3S,
            e,
            n_gu,
            k_gu,
            d_up_raw.ptr,
            d_lut.ptr,
            d_bu_w4.ptr,
            d_bu_sc.ptr,
        )
        .unwrap();
        xmx.repack_expert_w4(
            &l,
            GgmlType::IQ3S,
            e,
            n_dn,
            k_dn,
            d_down_raw.ptr,
            d_lut.ptr,
            d_bd_w4.ptr,
            d_bd_sc.ptr,
        )
        .unwrap();
    }
    l.sync().unwrap();
    let repack_ms = t_rep0.elapsed().as_secs_f64() * 1e3;
    println!(
        "repack_expert_w4 (3 Matrizen = 1 Layer): {repack_ms:.2} ms -> 40 Layer ~ {:.2} s",
        repack_ms * 40.0 / 1e3
    );

    let w_gate = W4ExpertWeight {
        w4: d_bg_w4.ptr,
        sc: d_bg_sc.ptr,
        odd4: true,
        n: n_gu,
        k: k_gu,
    };
    let w_up = W4ExpertWeight {
        w4: d_bu_w4.ptr,
        sc: d_bu_sc.ptr,
        odd4: true,
        n: n_gu,
        k: k_gu,
    };
    let w_down = W4ExpertWeight {
        w4: d_bd_w4.ptr,
        sc: d_bd_sc.ptr,
        odd4: true,
        n: n_dn,
        k: k_dn,
    };

    // 3. Genauigkeitstest (rows = 64, ungleichmäßiges Routing, Vergleich gegen Path::F32)
    let rows_acc = 64u32;
    let mut h_x = vec![0.0f32; rows_acc as usize * k_gu as usize];
    for (i, v) in h_x.iter_mut().enumerate() {
        *v = (((i * 37 + 13) % 97) as f32 - 48.0) * 0.02;
    }
    let mut h_ids = vec![0u32; rows_acc as usize * 8];
    for r in 0..rows_acc as usize {
        for s in 0..8usize {
            // Schiefe Verteilung: einige Experten >16 Tokens, einige <8, einige 0
            h_ids[r * 8 + s] = ((r * 3 + s * 17) % 64) as u32;
        }
    }
    let d_x = d.alloc_device(h_x.len() * 4, 64).unwrap();
    let d_ids = d.alloc_device(h_ids.len() * 4, 64).unwrap();
    let d_perm = d.alloc_device(rows_acc as usize * 8 * 4, 64).unwrap();
    let d_off = d.alloc_device(257 * 4, 64).unwrap();
    let d_mid = d
        .alloc_device(rows_acc as usize * 8 * n_gu as usize * 4, 64)
        .unwrap();
    let d_out_ref = d
        .alloc_device(rows_acc as usize * 8 * n_dn as usize * 4, 64)
        .unwrap();
    let d_out_w4_f32 = d
        .alloc_device(rows_acc as usize * 8 * n_dn as usize * 4, 64)
        .unwrap();
    let d_out_w4_f16 = d
        .alloc_device(rows_acc as usize * 8 * n_dn as usize * 2, 64)
        .unwrap();

    copy(&l, d_x.ptr, h_x.as_ptr() as *const c_void, h_x.len() * 4);
    copy(&l, d_ids.ptr, h_ids.as_ptr() as *const c_void, h_ids.len() * 4);
    let routes_acc = Routes {
        rows: rows_acc,
        perm: d_perm.ptr,
        offset: d_off.ptr,
    };
    unsafe {
        xmx.group(&l, d_ids.ptr, routes_acc).unwrap();
        // Exakte FP32-Kontrolle
        xmx.gate_up(
            &l,
            Path::F32,
            routes_acc,
            Product {
                ty: GgmlType::IQ3S,
                w: d_gate_raw.ptr,
                x: d_x.ptr,
                out: d_mid.ptr,
                n: n_gu,
                k: k_gu,
            },
            d_up_raw.ptr,
            d_lut.ptr,
        )
        .unwrap();
        xmx.down(
            &l,
            Path::F32,
            routes_acc,
            Product {
                ty: GgmlType::IQ3S,
                w: d_down_raw.ptr,
                x: d_mid.ptr,
                out: d_out_ref.ptr,
                n: n_dn,
                k: k_dn,
            },
            d_lut.ptr,
        )
        .unwrap();
        // W4A8 ESIMD (FP32 + FP16)
        xmx.moe_ffn_w4a8(
            &l,
            routes_acc,
            d_x.ptr,
            w_gate,
            w_up,
            w_down,
            d_out_w4_f32.ptr,
            false,
        )
        .unwrap();
        xmx.moe_ffn_w4a8(
            &l,
            routes_acc,
            d_x.ptr,
            w_gate,
            w_up,
            w_down,
            d_out_w4_f16.ptr,
            true,
        )
        .unwrap();
    }
    l.sync().unwrap();

    let n_out = rows_acc as usize * 8 * n_dn as usize;
    let mut h_ref = vec![0.0f32; n_out];
    let mut h_got_f32 = vec![0.0f32; n_out];
    let mut h_got_f16 = vec![0u16; n_out];
    copy(&l, h_ref.as_mut_ptr() as *mut c_void, d_out_ref.ptr, n_out * 4);
    copy(&l, h_got_f32.as_mut_ptr() as *mut c_void, d_out_w4_f32.ptr, n_out * 4);
    copy(&l, h_got_f16.as_mut_ptr() as *mut c_void, d_out_w4_f16.ptr, n_out * 2);
    l.sync().unwrap();

    let mut dot = 0.0f64;
    let mut nr = 0.0f64;
    let mut ng = 0.0f64;
    let mut err2 = 0.0f64;
    let mut max_f16_diff = 0.0f32;
    for i in 0..n_out {
        let r = h_ref[i];
        let g = h_got_f32[i];
        let g16 = f16_to_f32(h_got_f16[i]);
        assert!(g.is_finite() && g16.is_finite(), "non-finite at {i}");
        dot += (r as f64) * (g as f64);
        nr += (r as f64) * (r as f64);
        ng += (g as f64) * (g as f64);
        let diff = (r - g) as f64;
        err2 += diff * diff;
        max_f16_diff = max_f16_diff.max((g - g16).abs());
    }
    let cos = dot / (nr.sqrt() * ng.sqrt());
    let rel_l2 = (err2 / nr).sqrt();
    println!(
        "Accuracy (rows={rows_acc}, IQ3_S vs Path::F32): cos={cos:.6}, rel_l2={rel_l2:.6}, max|f32-f16|={max_f16_diff:.6}, nr={nr:.4e}, ng={ng:.4e}"
    );
    println!("  ref[0..8] = {:?}", &h_ref[..8]);
    println!("  f32[0..8] = {:?}", &h_got_f32[..8]);
    println!(
        "  f16[0..8] = {:?}",
        h_got_f16[..8].iter().map(|&h| f16_to_f32(h)).collect::<Vec<_>>()
    );
    assert!(cos > 0.999, "cosine too low: {cos}");
    assert!(rel_l2 < 0.02, "rel_l2 too high: {rel_l2}");

    // 4. 2K-End-to-End-Benchmark (rows = 2048, variables Routing, 10 Iterationen)
    let rows_2k = 2048u32;
    let mut h_ids_2k = vec![0u32; rows_2k as usize * 8];
    for r in 0..rows_2k as usize {
        for s in 0..8usize {
            h_ids_2k[r * 8 + s] = ((r * 7 + s * 31 + (r / 16)) % 256) as u32;
        }
    }
    let d_x_2k = d
        .alloc_device(rows_2k as usize * k_gu as usize * 4, 64)
        .unwrap();
    let d_ids_2k = d.alloc_device(h_ids_2k.len() * 4, 64).unwrap();
    let d_perm_2k = d.alloc_device(rows_2k as usize * 8 * 4, 64).unwrap();
    let d_off_2k = d.alloc_device(257 * 4, 64).unwrap();
    let d_eo_2k = d
        .alloc_device(rows_2k as usize * 8 * n_dn as usize * 2, 64)
        .unwrap();
    copy(&l, d_ids_2k.ptr, h_ids_2k.as_ptr() as *const c_void, h_ids_2k.len() * 4);
    let routes_2k = Routes {
        rows: rows_2k,
        perm: d_perm_2k.ptr,
        offset: d_off_2k.ptr,
    };
    unsafe {
        xmx.group(&l, d_ids_2k.ptr, routes_2k).unwrap();
        // Warmup
        xmx.moe_ffn_w4a8(
            &l, routes_2k, d_x_2k.ptr, w_gate, w_up, w_down, d_eo_2k.ptr, true,
        )
        .unwrap();
    }
    l.sync().unwrap();

    let iters = 10;
    let t0 = Instant::now();
    for _ in 0..iters {
        unsafe {
            xmx.moe_ffn_w4a8(
                &l, routes_2k, d_x_2k.ptr, w_gate, w_up, w_down, d_eo_2k.ptr, true,
            )
            .unwrap();
        }
    }
    l.sync().unwrap();
    let ms_layer = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
    println!(
        "2K E2E moe_ffn_w4a8 (pack_a_i8 + esimd_gu + esimd_dn_f16): {ms_layer:.3} ms/layer -> {:.1} ms (40L)",
        ms_layer * 40.0
    );

    // 5. Decode-GEMV (Option B, #169): Genauigkeit gegen Path::F32 (rows=4) + B=1 Latenz (40L)
    let d_gu_g = d.alloc_device(rows_acc as usize * 8 * n_gu as usize * 4, 64).unwrap();
    let d_gu_u = d.alloc_device(rows_acc as usize * 8 * n_gu as usize * 4, 64).unwrap();
    let d_dn_g = d.alloc_device(rows_acc as usize * 8 * n_dn as usize * 4, 64).unwrap();
    unsafe {
        xmx.moe_gemv_w4(&l, w_gate, d_x.ptr, d_ids.ptr, d_gu_g.ptr, 4, false).unwrap();
        xmx.moe_gemv_w4(&l, w_up, d_x.ptr, d_ids.ptr, d_gu_u.ptr, 4, false).unwrap();
    }
    l.sync().unwrap();
    let mut h_g = vec![0.0f32; 4 * 8 * n_gu as usize];
    let mut h_u = vec![0.0f32; 4 * 8 * n_gu as usize];
    copy(&l, h_g.as_mut_ptr() as *mut c_void, d_gu_g.ptr, h_g.len() * 4);
    copy(&l, h_u.as_mut_ptr() as *mut c_void, d_gu_u.ptr, h_u.len() * 4);
    l.sync().unwrap();
    for i in 0..h_g.len() {
        let g = h_g[i];
        h_g[i] = g * (1.0 / (1.0 + (-g).exp())) * h_u[i];
    }
    copy(&l, d_gu_g.ptr, h_g.as_ptr() as *const c_void, h_g.len() * 4);
    unsafe {
        xmx.moe_gemv_w4(&l, w_down, d_gu_g.ptr, d_ids.ptr, d_dn_g.ptr, 4, true).unwrap();
    }
    l.sync().unwrap();
    let mut h_gemv = vec![0.0f32; 4 * 8 * n_dn as usize];
    copy(&l, h_gemv.as_mut_ptr() as *mut c_void, d_dn_g.ptr, h_gemv.len() * 4);
    l.sync().unwrap();
    let mut max_gemv_err = 0.0f32;
    let mut gemv_err2 = 0.0f64;
    let mut gemv_nr = 0.0f64;
    for i in 0..h_gemv.len() {
        let diff = h_gemv[i] - h_ref[i];
        max_gemv_err = max_gemv_err.max(diff.abs());
        gemv_err2 += (diff as f64) * (diff as f64);
        gemv_nr += (h_ref[i] as f64) * (h_ref[i] as f64);
    }
    let gemv_rel_l2 = (gemv_err2 / gemv_nr).sqrt();
    println!(
        "Decode GEMV moe_gemv_w4 (rows=4, IQ3_S vs Path::F32): rel_l2 = {gemv_rel_l2:.6}, max_abs_err = {max_gemv_err:.6}"
    );
    assert!(gemv_rel_l2 < 1e-3, "moe_gemv_w4 rel_l2 too high: {gemv_rel_l2}");

    // B=1 Decode-Latenz (gate + up + down)
    unsafe {
        xmx.moe_gemv_w4(&l, w_gate, d_x.ptr, d_ids.ptr, d_gu_g.ptr, 1, false).unwrap();
        xmx.moe_gemv_w4(&l, w_up, d_x.ptr, d_ids.ptr, d_gu_u.ptr, 1, false).unwrap();
        xmx.moe_gemv_w4(&l, w_down, d_gu_g.ptr, d_ids.ptr, d_dn_g.ptr, 1, true).unwrap();
    }
    l.sync().unwrap();
    let t_dec = Instant::now();
    for _ in 0..40 {
        unsafe {
            xmx.moe_gemv_w4(&l, w_gate, d_x.ptr, d_ids.ptr, d_gu_g.ptr, 1, false).unwrap();
            xmx.moe_gemv_w4(&l, w_up, d_x.ptr, d_ids.ptr, d_gu_u.ptr, 1, false).unwrap();
            xmx.moe_gemv_w4(&l, w_down, d_gu_g.ptr, d_ids.ptr, d_dn_g.ptr, 1, true).unwrap();
        }
    }
    l.sync().unwrap();
    let dec_40l_ms = t_dec.elapsed().as_secs_f64() * 1e3;
    println!("B=1 Decode moe_gemv_w4 (40L gate+up+down): {dec_40l_ms:.2} ms");

    for p in [
        d_lut, d_gate_raw, d_up_raw, d_down_raw, d_bg_w4, d_bg_sc, d_bu_w4, d_bu_sc, d_bd_w4,
        d_bd_sc, d_x, d_ids, d_perm, d_off, d_mid, d_out_ref, d_out_w4_f32, d_out_w4_f16, d_x_2k,
        d_ids_2k, d_perm_2k, d_off_2k, d_eo_2k, d_gu_g, d_gu_u, d_dn_g,
    ] {
        let _ = unsafe { d.free(p.ptr) };
    }
}

/// Isolierter B70-Skalierungstest für #217/#222/#224: vergleicht 8×2K, 4×4K und 2×8K
/// (jeweils 16.384 Tokens gesamt, identische Routen, hochgerechnet auf 40 Layer × 2 = 32K)
/// mit demselben W4A8-Expertensatz (einmal gleichverteilt, einmal Zipf-schief wie echtes MoE).
#[test]
#[ignore]
fn w4a8_esimd_chunk_scaling_bench() {
    let d = Device::open(0xe223).expect("B70");
    let l = d.compute_list(true).expect("compute list");
    let mut xmx = Xmx::load(&d).expect("Xmx::load");

    let e = 256u32;
    let n_gu = 512u32;
    let k_gu = 2048u32;
    let n_dn = 2048u32;
    let k_dn = 512u32;

    let h_lut = make_lut();
    let h_gate_raw = fill_iq3s_weights(e as usize, n_gu as usize, k_gu as usize, 11);
    let h_up_raw = fill_iq3s_weights(e as usize, n_gu as usize, k_gu as usize, 22);
    let h_down_raw = fill_iq3s_weights(e as usize, n_dn as usize, k_dn as usize, 33);

    let d_lut = d.alloc_device(h_lut.len(), 64).unwrap();
    let d_gate_raw = d.alloc_device(h_gate_raw.len(), 64).unwrap();
    let d_up_raw = d.alloc_device(h_up_raw.len(), 64).unwrap();
    let d_down_raw = d.alloc_device(h_down_raw.len(), 64).unwrap();
    copy(&l, d_lut.ptr, h_lut.as_ptr() as *const c_void, h_lut.len());
    copy(&l, d_gate_raw.ptr, h_gate_raw.as_ptr() as *const c_void, h_gate_raw.len());
    copy(&l, d_up_raw.ptr, h_up_raw.as_ptr() as *const c_void, h_up_raw.len());
    copy(&l, d_down_raw.ptr, h_down_raw.as_ptr() as *const c_void, h_down_raw.len());

    let (gu_w4_b, gu_sc_b) = w4_expert_sizes(e, n_gu, k_gu);
    let (dn_w4_b, dn_sc_b) = w4_expert_sizes(e, n_dn, k_dn);
    let d_bg_w4 = d.alloc_device(gu_w4_b, 64).unwrap();
    let d_bg_sc = d.alloc_device(gu_sc_b, 64).unwrap();
    let d_bu_w4 = d.alloc_device(gu_w4_b, 64).unwrap();
    let d_bu_sc = d.alloc_device(gu_sc_b, 64).unwrap();
    let d_bd_w4 = d.alloc_device(dn_w4_b, 64).unwrap();
    let d_bd_sc = d.alloc_device(dn_sc_b, 64).unwrap();
    unsafe {
        xmx.repack_expert_w4(&l, GgmlType::IQ3S, e, n_gu, k_gu, d_gate_raw.ptr, d_lut.ptr, d_bg_w4.ptr, d_bg_sc.ptr).unwrap();
        xmx.repack_expert_w4(&l, GgmlType::IQ3S, e, n_gu, k_gu, d_up_raw.ptr, d_lut.ptr, d_bu_w4.ptr, d_bu_sc.ptr).unwrap();
        xmx.repack_expert_w4(&l, GgmlType::IQ3S, e, n_dn, k_dn, d_down_raw.ptr, d_lut.ptr, d_bd_w4.ptr, d_bd_sc.ptr).unwrap();
    }
    l.sync().unwrap();

    let w_gate = W4ExpertWeight { w4: d_bg_w4.ptr, sc: d_bg_sc.ptr, n: n_gu, k: k_gu, odd4: true };
    let w_up = W4ExpertWeight { w4: d_bu_w4.ptr, sc: d_bu_sc.ptr, n: n_gu, k: k_gu, odd4: true };
    let w_down = W4ExpertWeight { w4: d_bd_w4.ptr, sc: d_bd_sc.ptr, n: n_dn, k: k_dn, odd4: true };

    let total_rows = 8192usize;
    let h_x: Vec<f32> = (0..total_rows * k_gu as usize).map(|i| ((i * 17 % 97) as f32 - 48.0) * 0.02).collect();
    let d_x = d.alloc_device(h_x.len() * 4, 64).unwrap();
    let d_eo = d.alloc_device(total_rows * 8 * n_dn as usize * 2, 64).unwrap();
    let d_ids = d.alloc_device(total_rows * 8 * 4, 64).unwrap();
    let d_perm = d.alloc_device(total_rows * 8 * 4, 64).unwrap();
    let d_off = d.alloc_device(257 * 4, 64).unwrap();
    copy(&l, d_x.ptr, h_x.as_ptr() as *const c_void, h_x.len() * 4);

    for (label, skewed) in [("uniform", false), ("skewed_moe", true)] {
        let mut h_ids = vec![0u32; total_rows * 8];
        let mut seed = 0x1357_2468u32;
        for r in 0..total_rows {
            let mut used = [false; 256];
            for s in 0..8 {
                let ex = loop {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let raw = if skewed && (seed & 3) != 0 {
                        // 75% der Routen konzentrieren sich auf 64 heisse Experten
                        ((seed >> 16) % 64) as usize
                    } else {
                        ((seed >> 16) % 256) as usize
                    };
                    if !used[raw] { break raw; }
                };
                used[ex] = true;
                h_ids[r * 8 + s] = ex as u32;
            }
        }
        copy(&l, d_ids.ptr, h_ids.as_ptr() as *const c_void, h_ids.len() * 4);
        println!("=== w4a8_esimd Chunk-Skalierung ({label}, 40L hochgerechnet auf 32K = 32768 Tokens) ===");
        for &chunk in &[2048u32, 4096u32, 8192u32] {
            let routes = Routes { rows: chunk, perm: d_perm.ptr, offset: d_off.ptr };
            unsafe {
                xmx.group(&l, d_ids.ptr, routes).unwrap();
                xmx.moe_ffn_w4a8(&l, routes, d_x.ptr, w_gate, w_up, w_down, d_eo.ptr, true).unwrap();
            }
            l.sync().unwrap();
            let iters = 8usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                unsafe {
                    xmx.moe_ffn_w4a8(&l, routes, d_x.ptr, w_gate, w_up, w_down, d_eo.ptr, true).unwrap();
                }
            }
            l.sync().unwrap();
            let ms_layer_chunk = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let chunks_per_32k = 32768.0 / chunk as f64;
            let ms_32k_40l = ms_layer_chunk * chunks_per_32k * 40.0;
            let us_per_tok_40l = ms_32k_40l * 1e3 / 32768.0;
            println!(
                "  chunk={chunk:4}: {ms_layer_chunk:6.3} ms/(L*chunk) | 40L@32K = {ms_32k_40l:7.1} ms | {us_per_tok_40l:5.2} us/tok"
            );
        }
    }

    for p in [
        d_lut, d_gate_raw, d_up_raw, d_down_raw, d_bg_w4, d_bg_sc, d_bu_w4, d_bu_sc, d_bd_w4,
        d_bd_sc, d_x, d_eo, d_ids, d_perm, d_off,
    ] {
        let _ = unsafe { d.free(p.ptr) };
    }
}

/// Einmal je Zeile quantisieren und verteilen (`quant_once`) gegen das Einpacken je Experte: Ausgabe bitgleich, in FP32 und FP16.
/// Dazu FP16 gegen die gerundete FP32-Ausgabe. Zufallswerte mit Nullzeile, Nullblöcken, sehr kleinen und sehr großen Werten.
#[test]
#[ignore]
fn w4a8_quant_once_bit_identical() {
    let d = Device::open(0xe223).expect("B70 öffnen");
    let l = d.compute_list(true).unwrap();
    let mut xmx = Xmx::load(&d).unwrap();
    let up = |b: &[u8]| { let p = d.alloc_device(b.len(), 64).unwrap(); copy(&l, p.ptr, b.as_ptr() as *const c_void, b.len()); l.sync().unwrap(); p };
    let bytes = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let lut = up(&make_lut());
    let mut keep = vec![];
    let w: Vec<W4ExpertWeight> = [(512u32, 2048u32, 11), (512, 2048, 29), (2048, 512, 47)].into_iter().map(|(n, k, seed)| {
        let raw = up(&fill_iq3s_weights(256, n as usize, k as usize, seed));
        let (a, b) = w4_expert_sizes(256, n, k);
        let (w4, sc) = (d.alloc_device(a, 64).unwrap(), d.alloc_device(b, 64).unwrap());
        unsafe { xmx.repack_expert_w4(&l, GgmlType::IQ3S, 256, n, k, raw.ptr, lut.ptr, w4.ptr, sc.ptr).unwrap() };
        l.sync().unwrap();
        let r = W4ExpertWeight { w4: w4.ptr, sc: sc.ptr, odd4: true, n, k };
        keep.extend([raw, w4, sc]);
        r
    }).collect();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
    for rows in [64usize, 65, 321, 4096] {
        let mut x = vec![0f32; rows * 2048];
        for (i, v) in x.iter_mut().enumerate() {
            let (r, b) = (i / 2048, i % 2048 / 32);
            let s = match (r % 7, b % 5) { (3, _) if r == 3 => 0.0, (_, 4) if r % 11 == 0 => 0.0, (1, 0) => 1e-13, (2, 1) => 3e4, _ => 1.0 };
            *v = ((rnd() >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * s;
        }
        // Schiefe Wahl: acht verschiedene Experten je Zeile, manche Experten ohne Zeile, Experte 7 in jeder.
        let mut ids = vec![];
        for _ in 0..rows {
            let mut e = vec![7u32];
            while e.len() < 8 { let c = ((rnd() % 251) * (rnd() % 251) / 251) as u32; if !e.contains(&c) { e.push(c); } }
            ids.extend(e);
        }
        let dx = up(&bytes(&x.iter().map(|v| v.to_bits()).collect::<Vec<_>>()));
        let di = up(&bytes(&ids));
        let (perm, off) = (d.alloc_device(rows * 32, 64).unwrap(), d.alloc_device(257 * 4, 64).unwrap());
        let n = rows * 8 * 2048;
        let out = d.alloc_device(n * 4, 64).unwrap();
        let r = Routes { rows: rows as u32, perm: perm.ptr, offset: off.ptr };
        unsafe { xmx.group(&l, di.ptr, r).unwrap() };
        let mut run = |once: bool, half: bool| {
            xmx.quant_once = once;
            let size = n * if half { 2 } else { 4 };
            let mut h = vec![0xffu8; size];
            unsafe {
                l.zero(out.ptr, size).unwrap();
                xmx.moe_ffn_w4a8(&l, r, dx.ptr, w[0], w[1], w[2], out.ptr, half).unwrap();
            }
            copy(&l, h.as_mut_ptr() as *mut c_void, out.ptr, size);
            l.sync().unwrap();
            h
        };
        let (a, b, c, e) = (run(false, false), run(true, false), run(false, true), run(true, true));
        let f = |i: usize| f32::from_le_bytes(a[i * 4..i * 4 + 4].try_into().unwrap());
        assert!((0..n).filter(|&i| f(i) != 0.0).count() > n / 2, "Ausgabe leer");
        assert!(a == b, "FP32 weicht ab bei {rows} Zeilen: {:?}", (0..n).find(|&i| a[i * 4..i * 4 + 4] != b[i * 4..i * 4 + 4]));
        assert!(c == e, "FP16 weicht ab bei {rows} Zeilen");
        // FP16 = FP32 auf nächste halbe Genauigkeit gerundet.
        let mut worst = 0f32;
        for i in 0..n {
            let (v, h) = (f(i), f16_to_f32(u16::from_le_bytes([c[i * 2], c[i * 2 + 1]])));
            if v.abs() < 65504.0 { worst = worst.max((v - h).abs() / v.abs().max(6.1035156e-5)); }
        }
        assert!(worst <= 1.0 / 2048.0, "FP16-Rundung {worst} bei {rows} Zeilen");
        println!("{rows} Zeilen: bitgleich, FP16-Rundung höchstens {worst:.2e}");
    }
}
