#![cfg(feature = "level-zero")]

use ikarus_l0::Device;
use ikarus_loader::dataset::Dataset;
use ikarus_prefill::xmx::{
    Path, Product, W8DenseWeight, W8ExactWeight, Xmx, ZEBIN, w8_dense_sc32_sizes, w8_dense_sizes,
    w8_exact_sizes,
};
use std::ffi::c_void;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

fn lcg(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    ((*seed >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let d = (x - y) as f64;
        num += d * d;
        den += (x as f64) * (x as f64);
    }
    (num / den.max(1e-12)).sqrt()
}

#[test]
#[ignore]
fn w8_sc128_vs_sc32_real_qkv_b70_audit() {
    let path = "/path/to/models/qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
    let ds = Dataset::open(path).expect("open dataset");

    // Pick one real Q5_K, one real IQ4_XS, and one real Q4_K attn_qkv_gate matrix across shards.
    let mut targets = Vec::new();
    for want in [
        ikarus_loader::GgmlType::Q5K,
        ikarus_loader::GgmlType::IQ4XS,
        ikarus_loader::GgmlType::Q4K,
    ] {
        for layer in 0..40 {
            let name = format!("blk.{layer}.attn_qkv_gate.weight");
            if let Some(loc) = ds.tensor(&name)
                && loc.info.ty == want
            {
                let mut f = File::open(&ds.shards[loc.shard].path).expect("open shard file");
                f.seek(SeekFrom::Start(loc.file_offset)).unwrap();
                let mut raw = vec![0u8; loc.info.bytes as usize];
                f.read_exact(&mut raw).unwrap();
                targets.push((name, loc.info.ty, loc.info.dims[1] as u32, loc.info.dims[0] as u32, raw));
                break;
            }
        }
    }
    assert_eq!(targets.len(), 3, "expected Q5_K, IQ4_XS, Q4_K qkv_gate tensors");

    let d = Device::open(0xe223).expect("B70 open");
    let mut xmx = Xmx::load(&d).expect("Xmx load");
    let raw_mod = d.module_native(ZEBIN).expect("ZEBIN load");
    let l = d.compute_list(true).expect("in-order list");

    let rows = 8u32;
    let mut seed = 1337u32;

    for (name, ty, n, k, raw) in targets {
        let x: Vec<f32> = (0..rows as usize * k as usize).map(|_| lcg(&mut seed) * 0.5).collect();
        let bx = d.alloc_device(x.len() * 4, 64).unwrap();
        let bw_gguf = d.alloc_device(raw.len(), 64).unwrap();
        let bo_fp32 = d.alloc_device(rows as usize * n as usize * 4, 64).unwrap();
        let bo_f16 = d.alloc_device(rows as usize * n as usize * 4, 64).unwrap();
        let bo_w8_128_f32 = d.alloc_device(rows as usize * n as usize * 4, 64).unwrap();
        let bo_w8_32_f32 = d.alloc_device(rows as usize * n as usize * 4, 64).unwrap();
        let bo_w8_exact_f32 = d.alloc_device(rows as usize * n as usize * 4, 64).unwrap();
        let bo_dpas_128 = d.alloc_device(rows as usize * n as usize * 4, 64).unwrap();
        let bo_dpas_32 = d.alloc_device(rows as usize * n as usize * 4, 64).unwrap();
        let bo_dpas_exact_w8a8 = d.alloc_device(rows as usize * n as usize * 4, 64).unwrap();
        let bo_dpas_exact_w8a16 = d.alloc_device(rows as usize * n as usize * 4, 64).unwrap();

        let (wb128, sb128) = w8_dense_sizes(n, k);
        let (wb32, sb32) = w8_dense_sc32_sizes(n, k);
        let (wbe, sbe, mne) = w8_exact_sizes(n, k);
        let bw128 = d.alloc_device(wb128, 64).unwrap();
        let bsc128 = d.alloc_device(sb128, 64).unwrap();
        let bw32 = d.alloc_device(wb32, 64).unwrap();
        let bsc32 = d.alloc_device(sb32, 64).unwrap();
        let bwe = d.alloc_device(wbe, 64).unwrap();
        let bsce = d.alloc_device(sbe, 64).unwrap();
        let bmne = d.alloc_device(mne, 64).unwrap();

        let kname = match ty {
            ikarus_loader::GgmlType::Q4K => "prefill_q4",
            ikarus_loader::GgmlType::Q5K => "prefill_q5",
            ikarus_loader::GgmlType::IQ4XS => "prefill_iq4",
            _ => unreachable!(),
        };
        let k_fp32 = raw_mod.kernel(kname).unwrap();
        k_fp32.group_size(16, 1, 1).unwrap();

        unsafe {
            l.copy(bx.ptr, x.as_ptr() as _, x.len() * 4, None).unwrap();
            l.copy(bw_gguf.ptr, raw.as_ptr() as _, raw.len(), None).unwrap();

            // 100% pure FP32 GGUF reference
            k_fp32.ptr(0, bw_gguf.ptr as _).unwrap();
            k_fp32.ptr(1, bx.ptr as _).unwrap();
            k_fp32.ptr(2, bo_fp32.ptr as _).unwrap();
            k_fp32.arg(3, k).unwrap();
            k_fp32.arg(4, rows).unwrap();
            l.launch(&k_fp32, [n, rows.div_ceil(8), 1]).unwrap();

            // Path::F16 (GGUF -> FP16 XMX)
            xmx.mm(
                &l,
                Path::F16,
                rows,
                Product { ty, w: bw_gguf.ptr as _, x: bx.ptr as _, out: bo_f16.ptr as _, n, k },
            ).unwrap();

            // Repack sc128, sc32, and exact (0.000% weight error)
            xmx.repack_dense_w8(&l, ty, n, k, bw_gguf.ptr as _, bw128.ptr as _, bsc128.ptr as _).unwrap();
            xmx.repack_dense_w8_sc32(&l, ty, n, k, bw_gguf.ptr as _, bw32.ptr as _, bsc32.ptr as _).unwrap();
            xmx.repack_dense_w8_exact(&l, ty, n, k, bw_gguf.ptr as _, bwe.ptr as _, bsce.ptr as _, bmne.ptr as _).unwrap();

            let w128 = W8DenseWeight { w8: bw128.ptr as _, sc: bsc128.ptr as _, n, k };
            let w32 = W8DenseWeight { w8: bw32.ptr as _, sc: bsc32.ptr as _, n, k };
            let we = W8ExactWeight { w8: bwe.ptr as _, sc: bsce.ptr as _, min: bmne.ptr as _, n, k };

            // Weight-only error (FP32 activations)
            xmx.mm_decode_w8(&l, w128, false, bx.ptr as _, bo_w8_128_f32.ptr as _, rows).unwrap();
            xmx.mm_decode_w8(&l, w32, true, bx.ptr as _, bo_w8_32_f32.ptr as _, rows).unwrap();
            xmx.mm_decode_w8_exact(&l, we, bx.ptr as _, bo_w8_exact_f32.ptr as _, rows).unwrap();

            // Full XMX-DPAS: sc128, sc32, W8A8_exact, W8A16_exact
            xmx.mm_w8a8(&l, rows, bx.ptr as _, w128, bo_dpas_128.ptr as _, false).unwrap();
            xmx.mm_w8a8_sc32(&l, rows, bx.ptr as _, w32, bo_dpas_32.ptr as _, false).unwrap();
            xmx.mm_w8a8_exact(&l, rows, bx.ptr as _, we, bo_dpas_exact_w8a8.ptr as _).unwrap();
            xmx.mm_w8a16_exact(&l, rows, bx.ptr as _, we, bo_dpas_exact_w8a16.ptr as _).unwrap();
        }
        l.sync().unwrap();

        let read = |buf: *mut c_void| -> Vec<f32> {
            let mut v = vec![0.0f32; rows as usize * n as usize];
            unsafe { l.copy(v.as_mut_ptr() as _, buf as _, v.len() * 4, None).unwrap(); }
            l.sync().unwrap();
            v
        };
        let o_fp32 = read(bo_fp32.ptr);
        let o_f16 = read(bo_f16.ptr);
        let o_128_f32 = read(bo_w8_128_f32.ptr);
        let o_32_f32 = read(bo_w8_32_f32.ptr);
        let o_ex_f32 = read(bo_w8_exact_f32.ptr);
        let o_dpas_128 = read(bo_dpas_128.ptr);
        let o_dpas_32 = read(bo_dpas_32.ptr);
        let o_dpas_ex8 = read(bo_dpas_exact_w8a8.ptr);
        let o_dpas_ex16 = read(bo_dpas_exact_w8a16.ptr);

        println!(
            "{name} ({ty:?} {n}x{k}) vs pure FP32 GGUF:\n  Path::F16 (baseline):  {:.6}%\n  W-only (FP32 act):     sc128 = {:.5}%  |  sc32 = {:.5}%  |  EXACT = {:.6}%\n  XMX-DPAS W8A8:         sc128 = {:.5}%  |  sc32 = {:.5}%  |  EXACT = {:.5}%\n  XMX-DPAS W8A16 EXACT:  {:.6}%",
            rel_l2(&o_fp32, &o_f16) * 100.0,
            rel_l2(&o_fp32, &o_128_f32) * 100.0,
            rel_l2(&o_fp32, &o_32_f32) * 100.0,
            rel_l2(&o_fp32, &o_ex_f32) * 100.0,
            rel_l2(&o_fp32, &o_dpas_128) * 100.0,
            rel_l2(&o_fp32, &o_dpas_32) * 100.0,
            rel_l2(&o_fp32, &o_dpas_ex8) * 100.0,
            rel_l2(&o_fp32, &o_dpas_ex16) * 100.0,
        );
        assert!(rel_l2(&o_fp32, &o_ex_f32) < 1e-5, "{name} exact W-only must be <0.001%");
        assert!(rel_l2(&o_fp32, &o_dpas_ex16) < 5e-4, "{name} W8A16 exact must be <0.05%");

        // Quick 2K prefill speed comparison (30 layers) for the first matrix
        if ty == ikarus_loader::GgmlType::Q5K {
            let r2k = 2048u32;
            let x2k: Vec<f32> = (0..r2k as usize * k as usize).map(|_| lcg(&mut seed) * 0.5).collect();
            let bx2k = d.alloc_device(r2k as usize * k as usize * 4, 64).unwrap();
            let bo2k = d.alloc_device(r2k as usize * n as usize * 4, 64).unwrap();
            unsafe { l.copy(bx2k.ptr, x2k.as_ptr() as _, x2k.len() * 4, None).unwrap(); }
            let w128 = W8DenseWeight { w8: bw128.ptr as _, sc: bsc128.ptr as _, n, k };
            let w32 = W8DenseWeight { w8: bw32.ptr as _, sc: bsc32.ptr as _, n, k };
            let we = W8ExactWeight { w8: bwe.ptr as _, sc: bsce.ptr as _, min: bmne.ptr as _, n, k };
            for _ in 0..2 {
                unsafe {
                    xmx.mm_w8a8(&l, r2k, bx2k.ptr as _, w128, bo2k.ptr as _, false).unwrap();
                    xmx.mm_w8a8_sc32(&l, r2k, bx2k.ptr as _, w32, bo2k.ptr as _, false).unwrap();
                    xmx.mm_w8a8_exact(&l, r2k, bx2k.ptr as _, we, bo2k.ptr as _).unwrap();
                    xmx.mm_w8a16_exact(&l, r2k, bx2k.ptr as _, we, bo2k.ptr as _).unwrap();
                }
            }
            l.sync().unwrap();
            let iters = 5;
            let bench = |xmx: &mut Xmx, mut f: Box<dyn FnMut(&mut Xmx)>| -> f64 {
                let t = Instant::now();
                for _ in 0..iters {
                    for _ in 0..30 { f(xmx); }
                }
                l.sync().unwrap();
                t.elapsed().as_secs_f64() * 1e3 / iters as f64
            };
            let ms128 = bench(&mut xmx, Box::new(|xmx| unsafe { xmx.mm_w8a8(&l, r2k, bx2k.ptr as _, w128, bo2k.ptr as _, false).unwrap(); }));
            let ms32 = bench(&mut xmx, Box::new(|xmx| unsafe { xmx.mm_w8a8_sc32(&l, r2k, bx2k.ptr as _, w32, bo2k.ptr as _, false).unwrap(); }));
            let ms_ex8 = bench(&mut xmx, Box::new(|xmx| unsafe { xmx.mm_w8a8_exact(&l, r2k, bx2k.ptr as _, we, bo2k.ptr as _).unwrap(); }));
            let ms_ex16 = bench(&mut xmx, Box::new(|xmx| unsafe { xmx.mm_w8a16_exact(&l, r2k, bx2k.ptr as _, we, bo2k.ptr as _).unwrap(); }));
            let ms_f16 = bench(&mut xmx, Box::new(|xmx| unsafe {
                xmx.mm(&l, Path::F16, r2k, Product { ty, w: bw_gguf.ptr as _, x: bx2k.ptr as _, out: bo2k.ptr as _, n, k }).unwrap();
            }));
            println!(
                "  2K Prefill (30x {n}x{k}):\n    W8A8 sc128 = {ms128:.2} ms | W8A8 sc32 = {ms32:.2} ms | W8A8 EXACT = {ms_ex8:.2} ms | W8A16 EXACT = {ms_ex16:.2} ms | Path::F16 = {ms_f16:.2} ms"
            );
        }
    }
}
