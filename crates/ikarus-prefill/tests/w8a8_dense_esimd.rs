//! B70-Integrations-, Genauigkeits- und 2K-Benchmark-Test für Load-Time 8-Bit-DPAS-B
//! + natives Level-Zero-ESIMD-W8A8-Dense-GEMM (`esimd_w8a8.bin`, 0 SYCL-Runtime):
//! 1. Prüft `repack_dense_w8` + `mm_w8a8` (FP32 & FP16) auf `Q8_0` (`N=260, K=8192, rows=37`,
//!    exakte `hc_down_inject`-Form mit Tail-Spalten) sowie `Q4_K` (`N=12288, K=2048`) gegen `Xmx::mm`.
//! 2. Misst den echten 2K-Durchsatz (`rows=2048`) aller heißen Qwen4-Dense-Projektionen
//!    (`qkv_gate`, `ssm_out`, `attn_q`, `attn_out`, `hc_down_inject`, `hc_up`, `shexp`) und
//!    summiert auf alle 40 Layer (direkt vergleichbar mit `dichte = 175 ms` in OpenCL-FP16).

#![cfg(feature = "level-zero")]

use ikarus_l0::{CmdList, Device};
use ikarus_loader::GgmlType;
use ikarus_prefill::xmx::{
    Path, Product, W8DenseWeight, Xmx, w8_dense_sc32_sizes, w8_dense_sizes,
};
use std::ffi::c_void;
use std::time::Instant;

fn copy(l: &CmdList, dst: *mut c_void, src: *const c_void, bytes: usize) {
    unsafe { l.copy(dst, src, bytes, None).unwrap() };
}

fn fill_q8_0(n: usize, k: usize, seed: u32) -> Vec<u8> {
    let blocks = n * (k / 32);
    let mut buf = vec![0u8; blocks * 34];
    let mut st = seed;
    for b in 0..blocks {
        let base = b * 34;
        // FP16 d = 0.002 (~0x1819)
        buf[base] = 0x19;
        buf[base + 1] = 0x18;
        for i in 2..34 {
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            buf[base + i] = ((st >> 24) as i8 / 2) as u8;
        }
    }
    buf
}

fn fill_q4_k(n: usize, k: usize, seed: u32) -> Vec<u8> {
    let blocks = n * (k / 256);
    let mut buf = vec![0u8; blocks * 144];
    let mut st = seed;
    for b in 0..blocks {
        let base = b * 144;
        // FP16 d = 0.002, dmin = 0.001
        buf[base] = 0x19;
        buf[base + 1] = 0x18;
        buf[base + 2] = 0x19;
        buf[base + 3] = 0x14;
        for i in 4..144 {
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

fn check_accuracy(
    d: &Device,
    l: &CmdList,
    xmx: &mut Xmx,
    label: &str,
    ty: GgmlType,
    rows: u32,
    n: u32,
    k: u32,
    h_w: &[u8],
) {
    let mut h_x = vec![0.0f32; rows as usize * k as usize];
    for (i, v) in h_x.iter_mut().enumerate() {
        *v = (((i * 31 + 17) % 89) as f32 - 44.0) * 0.02;
    }
    let d_w = d.alloc_device(h_w.len(), 64).unwrap();
    let d_x = d.alloc_device(h_x.len() * 4, 64).unwrap();
    let (w8_b, sc_b) = w8_dense_sizes(n, k);
    let d_w8 = d.alloc_device(w8_b, 64).unwrap();
    let d_sc = d.alloc_device(sc_b, 64).unwrap();
    let out_elems = rows as usize * n as usize;
    let d_ref = d.alloc_device(out_elems * 4, 64).unwrap();
    let d_f32 = d.alloc_device(out_elems * 4, 64).unwrap();
    let d_f16 = d.alloc_device(out_elems * 2, 64).unwrap();

    copy(l, d_w.ptr, h_w.as_ptr() as *const c_void, h_w.len());
    copy(l, d_x.ptr, h_x.as_ptr() as *const c_void, h_x.len() * 4);
    unsafe {
        xmx.repack_dense_w8(l, ty, n, k, d_w.ptr, d_w8.ptr, d_sc.ptr)
            .unwrap();
        xmx.mm(
            l,
            Path::F16,
            rows,
            Product {
                ty,
                w: d_w.ptr,
                x: d_x.ptr,
                out: d_ref.ptr,
                n,
                k,
            },
        )
        .unwrap();
        let w = W8DenseWeight {
            w8: d_w8.ptr,
            sc: d_sc.ptr,
            n,
            k,
        };
        xmx.mm_w8a8(l, rows, d_x.ptr, w, d_f32.ptr, false).unwrap();
        xmx.mm_w8a8(l, rows, d_x.ptr, w, d_f16.ptr, true).unwrap();
    }
    l.sync().unwrap();

    let mut h_ref = vec![0.0f32; out_elems];
    let mut h_f32 = vec![0.0f32; out_elems];
    let mut h_f16 = vec![0u16; out_elems];
    copy(l, h_ref.as_mut_ptr() as *mut c_void, d_ref.ptr, out_elems * 4);
    copy(l, h_f32.as_mut_ptr() as *mut c_void, d_f32.ptr, out_elems * 4);
    copy(l, h_f16.as_mut_ptr() as *mut c_void, d_f16.ptr, out_elems * 2);
    l.sync().unwrap();

    let mut dot = 0.0f64;
    let mut nr = 0.0f64;
    let mut ng = 0.0f64;
    let mut err2 = 0.0f64;
    let mut max_f16 = 0.0f32;
    for i in 0..out_elems {
        let r = h_ref[i];
        let g = h_f32[i];
        let g16 = f16_to_f32(h_f16[i]);
        assert!(g.is_finite() && g16.is_finite(), "{label}: non-finite at {i}");
        dot += (r as f64) * (g as f64);
        nr += (r as f64) * (r as f64);
        ng += (g as f64) * (g as f64);
        let diff = (r - g) as f64;
        err2 += diff * diff;
        max_f16 = max_f16.max((g - g16).abs());
    }
    let cos = dot / (nr.sqrt() * ng.sqrt());
    let rel_l2 = (err2 / nr).sqrt();
    println!(
        "Accuracy [{label:24}] rows={rows:3} N={n:5} K={k:4}: cos={cos:.6}, rel_l2={rel_l2:.6}, max|f32-f16|={max_f16:.5}"
    );
    assert!(cos > 0.9999, "{label}: cosine too low: {cos}");
    assert!(rel_l2 < 0.015, "{label}: rel_l2 too high: {rel_l2}");

    for p in [d_w, d_x, d_w8, d_sc, d_ref, d_f32, d_f16] {
        let _ = unsafe { d.free(p.ptr) };
    }
}

fn bench_shape(
    d: &Device,
    l: &CmdList,
    xmx: &mut Xmx,
    label: &str,
    rows: u32,
    n: u32,
    k: u32,
    count_40l: u32,
    out_f16: bool,
) -> f64 {
    let (w8_b, sc_b) = w8_dense_sizes(n, k);
    let d_w8 = d.alloc_device(w8_b, 64).unwrap();
    let d_sc = d.alloc_device(sc_b, 64).unwrap();
    let d_x = d.alloc_device(rows as usize * k as usize * 4, 64).unwrap();
    let d_out = d
        .alloc_device(rows as usize * n as usize * if out_f16 { 2 } else { 4 }, 64)
        .unwrap();
    let w = W8DenseWeight {
        w8: d_w8.ptr,
        sc: d_sc.ptr,
        n,
        k,
    };
    // Warmup
    unsafe { xmx.mm_w8a8(l, rows, d_x.ptr, w, d_out.ptr, out_f16).unwrap() };
    l.sync().unwrap();

    let iters = 15;
    let t0 = Instant::now();
    for _ in 0..iters {
        unsafe { xmx.mm_w8a8(l, rows, d_x.ptr, w, d_out.ptr, out_f16).unwrap() };
    }
    l.sync().unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
    let total_ms = ms * count_40l as f64;
    let tops = (2.0 * rows as f64 * n as f64 * k as f64) / (ms * 1e-3) / 1e12;
    println!(
        "  {label:18} ({count_40l:2}x [{rows}x{n:5}x{k:4}]): {ms:6.3} ms/op | {total_ms:6.1} ms (40L) | {tops:6.1} TOPS"
    );
    for p in [d_w8, d_sc, d_x, d_out] {
        let _ = unsafe { d.free(p.ptr) };
    }
    total_ms
}

#[test]
#[ignore]
fn w8a8_dense_esimd_accuracy_and_2k_bench() {
    let d = Device::open(0xe223).expect("B70 öffnen");
    let l = d.compute_list(true).expect("In-Order CmdList");
    let mut xmx = Xmx::load(&d).expect("Xmx + ESIMD W8A8 laden");

    // 1. Genauigkeit: hc_down_inject (Q8_0, N=260 Tail-Spalten, rows=37) + qkv_gate (Q4_K)
    let h_hc = fill_q8_0(260, 8192, 7);
    check_accuracy(&d, &l, &mut xmx, "hc_down_inject Q8_0", GgmlType::Q8_0, 37, 260, 8192, &h_hc);

    let h_qkv = fill_q4_k(12288, 2048, 19);
    check_accuracy(&d, &l, &mut xmx, "qkv_gate Q4_K", GgmlType::Q4K, 64, 12288, 2048, &h_qkv);

    // 2. 2K-Benchmark aller heißen Qwen4-Dense-Projektionen (40 Layer gesamt)
    println!("=== 2K Dense ESIMD W8A8 (rows = 2048, inkl. pack_dense_a_w8a8) ===");
    let mut sum = 0.0f64;
    sum += bench_shape(&d, &l, &mut xmx, "qkv_gate", 2048, 12288, 2048, 30, false);
    sum += bench_shape(&d, &l, &mut xmx, "ssm_out", 2048, 2048, 4096, 30, false);
    sum += bench_shape(&d, &l, &mut xmx, "attn_q", 2048, 8192, 2048, 10, false);
    sum += bench_shape(&d, &l, &mut xmx, "attn_out", 2048, 2048, 4096, 10, false);
    sum += bench_shape(&d, &l, &mut xmx, "hc_down_inject", 2048, 260, 8192, 80, false);
    sum += bench_shape(&d, &l, &mut xmx, "hc_up (f16)", 2048, 8192, 256, 80, true);
    sum += bench_shape(&d, &l, &mut xmx, "shexp_gu", 2048, 512, 2048, 80, false);
    sum += bench_shape(&d, &l, &mut xmx, "shexp_dn", 2048, 2048, 512, 40, false);
    println!("-----------------------------------------------------------------------");
    println!("TOTAL 2K Hot Dense (40L, W8A8 ESIMD): {sum:.1} ms (vorher ~175 ms OpenCL-FP16)");

    // 3. Verlustfreies per-32 Q8_0 (hc_down_inject, #179): Genauigkeit + 2K (80x)
    let (w8_32, sc_32) = w8_dense_sc32_sizes(260, 8192);
    let d_w_raw = d.alloc_device(h_hc.len(), 64).unwrap();
    let d_w8_32 = d.alloc_device(w8_32, 64).unwrap();
    let d_sc_32 = d.alloc_device(sc_32, 64).unwrap();
    let d_x_32 = d.alloc_device(2048 * 8192 * 4, 64).unwrap();
    let d_o_32 = d.alloc_device(2048 * 260 * 4, 64).unwrap();
    let d_r_32 = d.alloc_device(37 * 260 * 4, 64).unwrap();
    let mut h_x37 = vec![0.0f32; 37 * 8192];
    for (i, v) in h_x37.iter_mut().enumerate() {
        *v = (((i * 31 + 17) % 89) as f32 - 44.0) * 0.02;
    }
    copy(&l, d_w_raw.ptr, h_hc.as_ptr() as *const c_void, h_hc.len());
    copy(&l, d_x_32.ptr, h_x37.as_ptr() as *const c_void, h_x37.len() * 4);
    let w32 = W8DenseWeight { w8: d_w8_32.ptr, sc: d_sc_32.ptr, n: 260, k: 8192 };
    unsafe {
        xmx.repack_dense_w8_q8_sc32(&l, 260, 8192, d_w_raw.ptr, d_w8_32.ptr, d_sc_32.ptr).unwrap();
        xmx.mm(&l, Path::F16, 37, Product { ty: GgmlType::Q8_0, w: d_w_raw.ptr, x: d_x_32.ptr, out: d_r_32.ptr, n: 260, k: 8192 }).unwrap();
        xmx.mm_w8a8_sc32(&l, 37, d_x_32.ptr, w32, d_o_32.ptr, false).unwrap();
    }
    l.sync().unwrap();
    let mut hr = vec![0.0f32; 37 * 260];
    let mut hg = vec![0.0f32; 37 * 260];
    copy(&l, hr.as_mut_ptr() as *mut c_void, d_r_32.ptr, hr.len() * 4);
    copy(&l, hg.as_mut_ptr() as *mut c_void, d_o_32.ptr, hg.len() * 4);
    l.sync().unwrap();
    let (mut dot, mut nr, mut ng, mut e2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..hr.len() {
        dot += hr[i] as f64 * hg[i] as f64;
        nr += (hr[i] as f64).powi(2);
        ng += (hg[i] as f64).powi(2);
        e2 += ((hr[i] - hg[i]) as f64).powi(2);
    }
    let cos32 = dot / (nr.sqrt() * ng.sqrt());
    let rl2_32 = (e2 / nr).sqrt();
    unsafe { xmx.mm_w8a8_sc32(&l, 2048, d_x_32.ptr, w32, d_o_32.ptr, false).unwrap(); }
    l.sync().unwrap();
    let t32 = Instant::now();
    for _ in 0..15 {
        unsafe { xmx.mm_w8a8_sc32(&l, 2048, d_x_32.ptr, w32, d_o_32.ptr, false).unwrap(); }
    }
    l.sync().unwrap();
    let ms32 = t32.elapsed().as_secs_f64() * 1e3 / 15.0;
    println!(
        "hc_down_inject lossless Q8_0 sc=32: cos={cos32:.6}, rel_l2={rl2_32:.6} | {ms32:.3} ms/op -> {:.1} ms (80x, vorher 47.3 ms FP16)",
        ms32 * 80.0
    );
    assert!(cos32 > 0.99999, "sc32 cos too low: {cos32}");
    for p in [d_w_raw, d_w8_32, d_sc_32, d_x_32, d_o_32, d_r_32] {
        let _ = unsafe { d.free(p.ptr) };
    }
}

/// hc_down in 48er Kacheln gegen die 32er: bitgleich bei echten und krummen Zeilenzahlen, dazu die Zeit.
#[test]
#[ignore]
fn hc_down48_bitgleich() {
    let d = Device::open(0xe223).expect("B70 öffnen");
    let l = d.compute_list(true).expect("In-Order CmdList");
    unsafe { std::env::set_var("IKARUS_HC_DOWN48", "0") };
    let mut alt = Xmx::load(&d).expect("Xmx 32");
    unsafe { std::env::remove_var("IKARUS_HC_DOWN48") };
    let mut neu = Xmx::load(&d).expect("Xmx 48");
    let raw = fill_q8_0(260, 8192, 7);
    let (wb, sb) = w8_dense_sc32_sizes(260, 8192);
    let mut st = 1u32;
    let x: Vec<f32> = (0..4096 * 8192).map(|i| {
        st = st.wrapping_mul(1664525).wrapping_add(1013904223);
        ((st >> 8) as f32 / 8388608.0 - 1.0) * (1 + i % 7) as f32
    }).collect();
    let b = [raw.len(), wb, sb, x.len() * 4, 4096 * 260 * 4].map(|n| d.alloc_device(n, 64).unwrap());
    copy(&l, b[0].ptr, raw.as_ptr().cast(), raw.len());
    copy(&l, b[3].ptr, x.as_ptr().cast(), x.len() * 4);
    let w = W8DenseWeight { w8: b[1].ptr, sc: b[2].ptr, n: 260, k: 8192 };
    unsafe { alt.repack_dense_w8_q8_sc32(&l, 260, 8192, b[0].ptr, w.w8, w.sc).unwrap() };
    for rows in [2048u32, 3640, 3649, 3700, 4001, 4096] {
        let mut aus = Vec::new();
        for (name, k) in [("32", &mut alt), ("48", &mut neu)] {
            let mut h = vec![0f32; rows as usize * 260];
            // Alte Werte überschreiben, damit fehlende Zeilen auffallen.
            copy(&l, b[4].ptr, vec![f32::NAN; h.len()].as_ptr().cast(), h.len() * 4);
            unsafe { k.mm_w8a8_sc32(&l, rows, b[3].ptr, w, b[4].ptr, false).unwrap() };
            copy(&l, h.as_mut_ptr().cast(), b[4].ptr, h.len() * 4);
            l.sync().unwrap();
            let t = Instant::now();
            for _ in 0..30 { unsafe { k.mm_w8a8_sc32(&l, rows, b[3].ptr, w, b[4].ptr, false).unwrap() }; }
            l.sync().unwrap();
            println!("{rows:5} Zeilen, {name}er Kachel: {:.0} µs", t.elapsed().as_secs_f64() * 1e6 / 30.0);
            assert!(h.iter().all(|v| v.is_finite()));
            aus.push(h.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        }
        assert!(aus[0] == aus[1], "{rows} Zeilen: nicht bitgleich");
    }
    for p in b { let _ = unsafe { d.free(p.ptr) }; }
}
