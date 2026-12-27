use ikarus_prefill::{Error, indexer::*, qsa::Selector};
#[test]
fn projection_layout_and_rotation() {
    let mut x = [0.; 2048];
    x[2047] = 2.;
    let mut w = vec![0; 512 * 4096];
    for h in 0..4 {
        let offset = (h * 128 + 1) * 4096 - 2;
        w[offset..offset + 2].copy_from_slice(&((h + 1) as f32).to_le_bytes()[2..]);
    }
    let k = raw_key(&x, &w[..128 * 4096]).unwrap();
    assert_eq!(k[0], 2.);
    assert_eq!(raw_key(&x, &w), Err(Error::Shape));
    let q = query(&x, &w, &[1.; 128], 1).unwrap();
    for head in q {
        assert!((head[0] - 128f32.sqrt() * 1f32.cos()).abs() < 0.0002);
        assert!((head[32] - 128f32.sqrt() * 1f32.sin()).abs() < 0.0002);
    }
}
#[test]
fn pool_before_normalizing() {
    let mut raw = [[0.; 128]; 4];
    raw[0][0] = 12.;
    raw[1][64] = 4.;
    let k = group_key(&raw, &[1.; 128], 1).unwrap();
    assert!((k[0] / k[64] - 3. * 4f32.cos()).abs() < 1e-5);
    assert!((k[32] / k[64] - 3. * 4f32.sin()).abs() < 1e-5);
    assert_eq!(group_key(&raw, &[1.; 128], 65536), Err(Error::BadPosition));
}
#[test]
fn relu_per_head_and_no_future_key() {
    let q = [[1.; 128], [-3.; 128], [2.; 128], [0.; 128]];
    assert_eq!(score(&q, &[1.; 128]), Ok(384.));
    let mut keys = vec![[1.; 128]; 514];
    keys[0] = [0.; 128];
    keys[513] = [f32::NAN; 128];
    let mut s = Selector::default();
    assert!(
        select(&mut s, 2051, &q, &keys)
            .unwrap()
            .iter()
            .copied()
            .eq(1..=512)
    );
    assert_eq!(select(&mut s, 2055, &q, &keys), Err(Error::NonFinite));
    assert_eq!(select(&mut s, 2051, &q, &keys[..512]), Err(Error::Shape));
}

#[cfg(feature = "level-zero")]
#[test]
#[ignore]
fn index_topk_b70_bitexact_8192() {
    use ikarus_l0::Device;
    use std::ffi::c_void;

    let dev = Device::open(0xe223).expect("B70 open");
    let list = dev.compute_list(true).expect("compute list");
    // Load compiled topk.bin from ikarus-prefill OUT_DIR via ocloc
    let out_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/topk.cl");
    let tmp = std::env::temp_dir().join("ikarus_topk_test_bin.bin");
    let status = std::process::Command::new("ocloc")
        .args([
            "compile",
            "-device",
            "bmg-g31",
            "-file",
            out_dir.to_str().unwrap(),
            "-options",
            "-cl-std=CL2.0",
            "-out_dir",
            std::env::temp_dir().to_str().unwrap(),
            "-output",
            "ikarus_topk_test_bin",
            "-output_no_suffix",
        ])
        .status()
        .expect("ocloc");
    assert!(status.success(), "ocloc topk.cl failed");
    let bin = std::fs::read(&tmp).expect("read topk bin");
    let _ = std::fs::remove_file(&tmp);
    let m = dev.module_native(&bin).expect("module_native");
    let k = m.kernel("index_topk").expect("index_topk");
    k.group_size(16, 1, 1).expect("group_size");

    let rows = 64u32;
    let stride = 8192u32;
    let first = 32768u32 - rows; // n = (first + row + 1) / 4 in [8176..8192]
    let mut scores = vec![0.0f32; (rows * stride) as usize];
    let mut seed = 0x9e37_79b9u32;
    let mut next_u = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    for r in 0..rows as usize {
        let row_s = &mut scores[r * stride as usize..(r + 1) * stride as usize];
        match r % 4 {
            0 => {
                // Random ReLU-like scores (~50% exact 0.0f, ~50% positive)
                for v in row_s.iter_mut() {
                    let u = next_u();
                    *v = if u & 1 == 0 { 0.0f32 } else { (u >> 8) as f32 * 1e-5 };
                }
            }
            1 => {
                // Massive ties right around 512th element + -0.0f / +0.0f
                for (i, v) in row_s.iter_mut().enumerate() {
                    let u = next_u() % 20;
                    *v = if u < 12 {
                        if i & 1 == 0 { 0.0f32 } else { -0.0f32 }
                    } else if u < 18 {
                        3.5f32
                    } else {
                        10.0f32 + (u as f32)
                    };
                }
            }
            2 => {
                // Signed floats (positive & negative)
                for v in row_s.iter_mut() {
                    let u = next_u();
                    *v = ((u >> 8) as f32 / (1u32 << 24) as f32) * 200.0 - 100.0;
                }
            }
            _ => {
                // Sparse tiny values + duplicate clusters
                for v in row_s.iter_mut() {
                    let u = next_u() % 1000;
                    *v = if u < 900 { 0.0f32 } else { (u - 900) as f32 * 0.01 };
                }
            }
        }
    }
    // Inject NaN into last row to test rejection
    scores[(rows as usize - 1) * stride as usize + 1234] = f32::NAN;

    let d_scores = dev.alloc_device(scores.len() * 4, 64).unwrap();
    let d_ids = dev.alloc_device((rows * 512) as usize * 4, 64).unwrap();
    let d_counts = dev.alloc_device(rows as usize * 4, 64).unwrap();
    let mut got_ids = vec![0u32; (rows * 512) as usize];
    let mut got_counts = vec![0u32; rows as usize];

    unsafe {
        list.copy(d_scores.ptr, scores.as_ptr() as *const c_void, scores.len() * 4, None).unwrap();
        k.arg(0, d_scores.ptr).unwrap();
        k.arg(1, d_ids.ptr).unwrap();
        k.arg(2, d_counts.ptr).unwrap();
        k.arg(3, first).unwrap();
        k.arg(4, stride).unwrap();
        list.launch(&k, [rows, 1, 1]).unwrap();
        list.copy(got_ids.as_mut_ptr() as *mut c_void, d_ids.ptr, got_ids.len() * 4, None).unwrap();
        list.copy(got_counts.as_mut_ptr() as *mut c_void, d_counts.ptr, got_counts.len() * 4, None).unwrap();
        list.sync().unwrap();
    }

    // Exact CPU reference comparison for every row
    for r in 0..rows as usize {
        let n = ((first + r as u32 + 1) / 4) as usize;
        if r == rows as usize - 1 {
            assert_eq!(got_counts[r], u32::MAX, "NaN row must return UINT_MAX");
            continue;
        }
        assert_eq!(got_counts[r], 512, "row {r} count mismatch");
        let row_s = &scores[r * stride as usize..r * stride as usize + n];
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&a, &b| {
            let va = if row_s[a] == 0.0 { 0.0 } else { row_s[a] };
            let vb = if row_s[b] == 0.0 { 0.0 } else { row_s[b] };
            vb.total_cmp(&va).then_with(|| a.cmp(&b))
        });
        let mut expected: Vec<u32> = idx[..512].iter().map(|&i| i as u32).collect();
        expected.sort_unstable();
        let got = &got_ids[r * 512..(r + 1) * 512];
        assert_eq!(got, expected.as_slice(), "row {r} (mode {}) top-512 mismatch!", r % 4);
    }
    println!("B70 5-pass radix index_topk: 64/64 rows (n=8176..8192, random/ties/zeros/signed/NaN) 100% BIT-EXACT!");
}

#[test]
#[ignore]
fn index_topk_parallel_b70_audit() {
    use ikarus_l0::Device;
    use std::ffi::c_void;
    use std::time::Instant;

    let dev = Device::open(0xe223).expect("B70 open");
    let list = dev.compute_list(true).expect("compute list");
    let out_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/topk.cl");
    let tmp = std::env::temp_dir().join("ikarus_topk_par_test_bin.bin");
    let status = std::process::Command::new("ocloc")
        .args([
            "compile",
            "-device",
            "bmg-g31",
            "-file",
            out_dir.to_str().unwrap(),
            "-options",
            "-cl-std=CL2.0",
            "-out_dir",
            std::env::temp_dir().to_str().unwrap(),
            "-output",
            "ikarus_topk_par_test_bin",
            "-output_no_suffix",
        ])
        .status()
        .expect("ocloc");
    assert!(status.success(), "ocloc topk.cl failed");
    let bin = std::fs::read(&tmp).expect("read topk bin");
    let _ = std::fs::remove_file(&tmp);
    let m = dev.module_native(&bin).expect("module_native");

    let k_base = m.kernel("index_topk").expect("index_topk");
    k_base.group_size(16, 1, 1).unwrap();
    let k_wg256 = m.kernel("index_topk_wg256").expect("index_topk_wg256");
    k_wg256.group_size(256, 1, 1).unwrap();
    let k_mw_init = m.kernel("index_topk_mw_init").expect("mw_init");
    k_mw_init.group_size(256, 1, 1).unwrap();
    let k_mw_pass = m.kernel("index_topk_mw_pass").expect("mw_pass");
    k_mw_pass.group_size(256, 1, 1).unwrap();
    let k_mw_red = m.kernel("index_topk_mw_reduce").expect("mw_reduce");
    k_mw_red.group_size(256, 1, 1).unwrap();
    let k_mw_cnt = m.kernel("index_topk_mw_count").expect("mw_count");
    k_mw_cnt.group_size(256, 1, 1).unwrap();
    let k_mw_emit = m.kernel("index_topk_mw_emit").expect("mw_emit");
    k_mw_emit.group_size(256, 1, 1).unwrap();

    let run_mw = |d_scores: *mut c_void,
                  d_scratch: *mut c_void,
                  d_ids: *mut c_void,
                  d_counts: *mut c_void,
                  first: u32,
                  stride: u32,
                  rows: u32,
                  parts: u32| {
        k_mw_init.arg(0, d_scratch).unwrap();
        k_mw_init.arg(1, rows).unwrap();
        list.launch(&k_mw_init, [rows, 1, 1]).unwrap();
        for pass in 0u32..4u32 {
            k_mw_pass.arg(0, d_scores).unwrap();
            k_mw_pass.arg(1, d_scratch).unwrap();
            k_mw_pass.arg(2, first).unwrap();
            k_mw_pass.arg(3, stride).unwrap();
            k_mw_pass.arg(4, pass).unwrap();
            k_mw_pass.arg(5, parts).unwrap();
            list.launch(&k_mw_pass, [parts, rows, 1]).unwrap();

            k_mw_red.arg(0, d_scratch).unwrap();
            k_mw_red.arg(1, pass).unwrap();
            list.launch(&k_mw_red, [rows, 1, 1]).unwrap();
        }
        k_mw_cnt.arg(0, d_scores).unwrap();
        k_mw_cnt.arg(1, d_scratch).unwrap();
        k_mw_cnt.arg(2, first).unwrap();
        k_mw_cnt.arg(3, stride).unwrap();
        k_mw_cnt.arg(4, parts).unwrap();
        list.launch(&k_mw_cnt, [parts, rows, 1]).unwrap();

        k_mw_emit.arg(0, d_scores).unwrap();
        k_mw_emit.arg(1, d_scratch).unwrap();
        k_mw_emit.arg(2, d_ids).unwrap();
        k_mw_emit.arg(3, d_counts).unwrap();
        k_mw_emit.arg(4, first).unwrap();
        k_mw_emit.arg(5, stride).unwrap();
        k_mw_emit.arg(6, parts).unwrap();
        list.launch(&k_mw_emit, [parts, rows, 1]).unwrap();
    };

    // 1. Exhaustive bit-exactness verification across boundaries & 256K!
    let mut seed = 0x1234_5678u32;
    let mut next_u = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    for &(first, stride, rows, parts) in &[
        (2043u32, 528u32, 16u32, 16u32),     // crosses n = 511, 512, 513, 514 + unaligned first
        (32752u32, 8192u32, 16u32, 16u32),   // 32K
        (262128u32, 65536u32, 12u32, 32u32), // 256K (n = 65532..65535)
    ] {
        let mut scores = vec![0.0f32; (rows * stride) as usize];
        for r in 0..rows as usize {
            let row_s = &mut scores[r * stride as usize..(r + 1) * stride as usize];
            match r % 6 {
                0 => for v in row_s.iter_mut() {
                    let u = next_u();
                    *v = if u & 1 == 0 { 0.0f32 } else { (u >> 8) as f32 * 1e-5 };
                },
                1 => for (i, v) in row_s.iter_mut().enumerate() {
                    let u = next_u() % 20;
                    *v = if u < 12 {
                        if i & 1 == 0 { 0.0f32 } else { -0.0f32 }
                    } else if u < 18 {
                        3.5f32
                    } else {
                        10.0f32 + (u as f32)
                    };
                },
                2 => for v in row_s.iter_mut() {
                    let u = next_u();
                    *v = ((u >> 8) as f32 / (1u32 << 24) as f32) * 200.0 - 100.0;
                },
                3 => for (i, v) in row_s.iter_mut().enumerate() {
                    *v = if i & 1 == 0 { -0.0f32 } else { 0.0f32 }; // all-equal ±0 ties!
                },
                4 => for v in row_s.iter_mut() {
                    *v = -1.5f32; // all-equal negative ties!
                },
                _ => {
                    for v in row_s.iter_mut() {
                        let u = next_u();
                        *v = ((u >> 8) as f32 / (1u32 << 24) as f32) * 10.0;
                    }
                    if r == rows as usize - 1 {
                        row_s[123] = f32::NAN;
                    } else if r == rows as usize - 2 {
                        row_s[77] = f32::INFINITY;
                    }
                }
            }
        }
        let d_scores = dev.alloc_device(scores.len() * 4, 64).unwrap();
        let d_ids_base = dev.alloc_device((rows * 512) as usize * 4, 64).unwrap();
        let d_cnt_base = dev.alloc_device(rows as usize * 4, 64).unwrap();
        let d_ids_256 = dev.alloc_device((rows * 512) as usize * 4, 64).unwrap();
        let d_cnt_256 = dev.alloc_device(rows as usize * 4, 64).unwrap();
        let d_ids_mw = dev.alloc_device((rows * 512) as usize * 4, 64).unwrap();
        let d_cnt_mw = dev.alloc_device(rows as usize * 4, 64).unwrap();
        let d_scratch = dev.alloc_device(rows as usize * 512 * 4, 64).unwrap();

        unsafe {
            list.copy(d_scores.ptr, scores.as_ptr() as *const c_void, scores.len() * 4, None).unwrap();
            k_base.arg(0, d_scores.ptr).unwrap();
            k_base.arg(1, d_ids_base.ptr).unwrap();
            k_base.arg(2, d_cnt_base.ptr).unwrap();
            k_base.arg(3, first).unwrap();
            k_base.arg(4, stride).unwrap();
            list.launch(&k_base, [rows, 1, 1]).unwrap();

            k_wg256.arg(0, d_scores.ptr).unwrap();
            k_wg256.arg(1, d_ids_256.ptr).unwrap();
            k_wg256.arg(2, d_cnt_256.ptr).unwrap();
            k_wg256.arg(3, first).unwrap();
            k_wg256.arg(4, stride).unwrap();
            k_wg256.arg(5, 0u32).unwrap();
            list.launch(&k_wg256, [rows, 1, 1]).unwrap();

            run_mw(d_scores.ptr, d_scratch.ptr, d_ids_mw.ptr, d_cnt_mw.ptr, first, stride, rows, parts);
            list.sync().unwrap();
        }
        let rd = |p: *mut c_void, len: usize| -> Vec<u32> {
            let mut v = vec![0u32; len];
            unsafe { list.copy(v.as_mut_ptr() as _, p, len * 4, None).unwrap(); }
            list.sync().unwrap();
            v
        };
        let ib = rd(d_ids_base.ptr, (rows * 512) as usize);
        let cb = rd(d_cnt_base.ptr, rows as usize);
        let i256 = rd(d_ids_256.ptr, (rows * 512) as usize);
        let c256 = rd(d_cnt_256.ptr, rows as usize);
        let imw = rd(d_ids_mw.ptr, (rows * 512) as usize);
        let cmw = rd(d_cnt_mw.ptr, rows as usize);

        assert_eq!(c256, cb, "wg256 counts mismatch for stride={stride}");
        assert_eq!(cmw, cb, "mw counts mismatch for stride={stride}");
        for r in 0..rows as usize {
            if cb[r] == u32::MAX { continue; }
            let cnt = cb[r] as usize;
            let s0 = r * 512;
            assert_eq!(&i256[s0..s0 + cnt], &ib[s0..s0 + cnt], "wg256 ids mismatch row {r} stride={stride}");
            assert_eq!(&imw[s0..s0 + cnt], &ib[s0..s0 + cnt], "mw ids mismatch row {r} stride={stride}");
        }
        println!("BIT-EXACT OK: first={first} stride={stride} rows={rows} parts={parts} (base == wg256 == multiwg)");
    }

    // 1b. Explicit positive-tie regression from codex-fast #460 (CUDA 4096-overflow edge case):
    //     Case A: all 8192 scores = +1.0 -> exact [0..512]
    //     Case B: IDs 8190, 8191 = +2.0, rest +1.0 -> exact [0..510, 8190, 8191]
    {
        let (first, stride, rows, parts) = (32767u32, 8192u32, 1u32, 16u32);
        let exp_a: Vec<u32> = (0u32..512u32).collect();
        let mut exp_b: Vec<u32> = (0u32..510u32).collect();
        exp_b.push(8190);
        exp_b.push(8191);
        let mut s_a = vec![1.0f32; stride as usize];
        let mut s_b = vec![1.0f32; stride as usize];
        s_b[8190] = 2.0f32;
        s_b[8191] = 2.0f32;
        let _ = &mut s_a;

        let d_scores = dev.alloc_device(stride as usize * 4, 64).unwrap();
        let d_ids = dev.alloc_device(512 * 4, 64).unwrap();
        let d_cnt = dev.alloc_device(4, 64).unwrap();
        let d_scr = dev.alloc_device(512 * 4, 64).unwrap();

        for (label, scores, expected) in [("all_+1.0", &s_a, &exp_a), ("8190_8191_+2.0", &s_b, &exp_b)] {
            unsafe { list.copy(d_scores.ptr, scores.as_ptr() as _, scores.len() * 4, None).unwrap(); }
            for kind in ["base16", "wg256", "multiwg"] {
                match kind {
                    "base16" => {
                        k_base.arg(0, d_scores.ptr).unwrap();
                        k_base.arg(1, d_ids.ptr).unwrap();
                        k_base.arg(2, d_cnt.ptr).unwrap();
                        k_base.arg(3, first).unwrap();
                        k_base.arg(4, stride).unwrap();
                        list.launch(&k_base, [1, 1, 1]).unwrap();
                    }
                    "wg256" => {
                        k_wg256.arg(0, d_scores.ptr).unwrap();
                        k_wg256.arg(1, d_ids.ptr).unwrap();
                        k_wg256.arg(2, d_cnt.ptr).unwrap();
                        k_wg256.arg(3, first).unwrap();
                        k_wg256.arg(4, stride).unwrap();
                        k_wg256.arg(5, 0u32).unwrap();
                        list.launch(&k_wg256, [1, 1, 1]).unwrap();
                    }
                    _ => run_mw(d_scores.ptr, d_scr.ptr, d_ids.ptr, d_cnt.ptr, first, stride, rows, parts),
                }
                let mut got_ids = vec![0u32; 512];
                let mut got_cnt = [0u32; 1];
                unsafe {
                    list.copy(got_ids.as_mut_ptr() as _, d_ids.ptr, 512 * 4, None).unwrap();
                    list.copy(got_cnt.as_mut_ptr() as _, d_cnt.ptr, 4, None).unwrap();
                }
                list.sync().unwrap();
                assert_eq!(got_cnt[0], 512, "#460 {label} {kind}: count != 512");
                assert_eq!(&got_ids, expected, "#460 {label} {kind}: IDs mismatch");
            }
        }
        println!("BIT-EXACT OK: #460 positive-tie regression (all +1.0 & 8190/8191 +2.0) across base16/wg256/multiwg!");
    }

    // 2. B70 speed benchmark (10 QSA layers): 2K / 8K / 32K / 128K / 256K for B1 & B8
    for &(label, n_groups, parts) in &[
        ("2K", 513u32, 8u32),
        ("8K", 2048u32, 8u32),
        ("32K", 8192u32, 16u32),
        ("128K", 32768u32, 32u32),
        ("256K", 65536u32, 32u32),
    ] {
        let stride = n_groups.next_multiple_of(16);
        let first = n_groups * 4 - 1;
        let max_rows = 8u32;
        let mut scores = vec![0.0f32; (max_rows * stride) as usize];
        for v in scores.iter_mut() {
            let u = next_u();
            *v = if u & 1 == 0 { 0.0f32 } else { (u >> 8) as f32 * 1e-5 };
        }
        let d_scores = dev.alloc_device(scores.len() * 4, 64).unwrap();
        let d_ids = dev.alloc_device((max_rows * 512) as usize * 4, 64).unwrap();
        let d_cnt = dev.alloc_device(max_rows as usize * 4, 64).unwrap();
        let d_scr = dev.alloc_device(max_rows as usize * 512 * 4, 64).unwrap();
        unsafe { list.copy(d_scores.ptr, scores.as_ptr() as _, scores.len() * 4, None).unwrap(); }
        list.sync().unwrap();

        for &(mode, calls, rows) in &[("B1 (10x r=1)", 10u32, 1u32), ("B8 unb (80x r=1)", 80u32, 1u32), ("B8 bat (10x r=8)", 10u32, 8u32)] {
            let iters = if n_groups >= 32768 && calls == 80 { 2 } else { 5 };
            let bench = |mut f: Box<dyn FnMut()>| -> f64 {
                f();
                list.sync().unwrap();
                let t = Instant::now();
                for _ in 0..iters {
                    for _ in 0..calls { f(); }
                }
                list.sync().unwrap();
                t.elapsed().as_secs_f64() * 1e3 / iters as f64
            };
            let ms_base = bench(Box::new(|| {
                k_base.arg(0, d_scores.ptr).unwrap();
                k_base.arg(1, d_ids.ptr).unwrap();
                k_base.arg(2, d_cnt.ptr).unwrap();
                k_base.arg(3, first).unwrap();
                k_base.arg(4, stride).unwrap();
                list.launch(&k_base, [rows, 1, 1]).unwrap();
            }));
            let ms_256 = bench(Box::new(|| {
                k_wg256.arg(0, d_scores.ptr).unwrap();
                k_wg256.arg(1, d_ids.ptr).unwrap();
                k_wg256.arg(2, d_cnt.ptr).unwrap();
                k_wg256.arg(3, first).unwrap();
                k_wg256.arg(4, stride).unwrap();
                k_wg256.arg(5, 0u32).unwrap();
                list.launch(&k_wg256, [rows, 1, 1]).unwrap();
            }));
            let ms_mw = bench(Box::new(|| {
                run_mw(d_scores.ptr, d_scr.ptr, d_ids.ptr, d_cnt.ptr, first, stride, rows, parts);
            }));
            println!(
                "{label:>4} {mode:<17}: base16 = {ms_base:6.2} ms | wg256 = {ms_256:6.2} ms ({:4.1}x) | mw(P={parts:2}) = {ms_mw:6.2} ms ({:4.1}x)",
                ms_base / ms_256.max(1e-6),
                ms_base / ms_mw.max(1e-6),
            );
        }
    }
}
