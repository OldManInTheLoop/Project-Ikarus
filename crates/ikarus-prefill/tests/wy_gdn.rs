//! Regressionstest für die 2-Phasen-WY-GDN-Darstellung (`prefill_gdn_wy_prep` + `prefill_gdn_wy_scan`):
//! Prüft algebraische Äquivalenz gegen die exakte serielle FP32-Rekurrenz für
//! nicht durch 16 teilbare Zeilenzahlen (`rows = 37`) sowie Zustandsübergänge über
//! Chunk-Splits (`19 + 18` vs. `37` am Stück).

const D: usize = 16;
const B: usize = 16;

fn ref_gdn_step(
    state: &mut [[f32; D]; D],
    q: &[f32; D],
    k: &[f32; D],
    v: &[f32; D],
    beta: f32,
    decay: f32,
) -> [f32; D] {
    for row in state.iter_mut() {
        for x in row.iter_mut() {
            *x *= decay;
        }
    }
    let mut pred = [0.0f32; D];
    for (i, &ki) in k.iter().enumerate() {
        for (j, p) in pred.iter_mut().enumerate() {
            *p += ki * state[i][j];
        }
    }
    let mut delta = [0.0f32; D];
    for j in 0..D {
        delta[j] = (v[j] - pred[j]) * beta;
    }
    for i in 0..D {
        for j in 0..D {
            state[i][j] += k[i] * delta[j];
        }
    }
    let mut out = [0.0f32; D];
    let scale = 1.0f32 / (D as f32).sqrt();
    for i in 0..D {
        for j in 0..D {
            out[j] += q[i] * state[i][j];
        }
    }
    for o in out.iter_mut() {
        *o *= scale;
    }
    out
}

/// Exakte Nachbildung von `prefill_gdn_wy_prep` + `prefill_gdn_wy_scan` (B = 16, 0 Divisionen).
fn wy_gdn_run(
    state: &mut [[f32; D]; D],
    qs: &[[f32; D]],
    ks: &[[f32; D]],
    vs: &[[f32; D]],
    betas: &[f32],
    decays: &[f32],
) -> Vec<[f32; D]> {
    let rows = qs.len();
    let scale = 1.0f32 / (D as f32).sqrt();
    let mut outputs = vec![[0.0f32; D]; rows];
    for t0 in (0..rows).step_by(B) {
        let count = (rows - t0).min(B);
        let mut dpre = [0.0f32; B];
        let mut suf = [0.0f32; B];
        let mut p = 1.0f32;
        for i in 0..count {
            p *= decays[t0 + i];
            dpre[i] = p;
        }
        let d_prod = p;
        let mut s = 1.0f32;
        for i in (0..count).rev() {
            suf[i] = s;
            s *= decays[t0 + i];
        }
        let mut a = [[0.0f32; B]; B];
        let mut mqk = [[0.0f32; B]; B];
        for r in 0..count {
            let mut drj = 1.0f32;
            for j in (0..=r).rev() {
                let mut kk = 0.0f32;
                let mut qk = 0.0f32;
                for d in 0..D {
                    kk += ks[t0 + r][d] * ks[t0 + j][d];
                    qk += qs[t0 + r][d] * ks[t0 + j][d];
                }
                if j < r {
                    a[r][j] = betas[t0 + r] * drj * kk;
                }
                mqk[r][j] = drj * qk;
                drj *= decays[t0 + j];
            }
        }
        let mut t_inv = [[0.0f32; B]; B];
        for c in 0..B {
            for r in c..B {
                if r == c {
                    t_inv[r][c] = 1.0;
                } else {
                    let mut sum = 0.0f32;
                    for m in c..r {
                        sum += a[r][m] * t_inv[m][c];
                    }
                    t_inv[r][c] = -sum;
                }
            }
        }
        let mut w = [[0.0f32; D]; B];
        let mut u = [[0.0f32; D]; B];
        let mut q_sc = [[0.0f32; D]; B];
        let mut k_sc = [[0.0f32; D]; B];
        for d in 0..D {
            let mut k_col = [0.0f32; B];
            let mut v_col = [0.0f32; B];
            for i in 0..count {
                k_col[i] = ks[t0 + i][d] * (betas[t0 + i] * dpre[i]);
                v_col[i] = vs[t0 + i][d] * betas[t0 + i];
                q_sc[i][d] = qs[t0 + i][d] * dpre[i];
                k_sc[i][d] = ks[t0 + i][d] * suf[i];
            }
            for i in 0..count {
                let mut wv = k_col[i];
                let mut uv = v_col[i];
                for j in 0..i {
                    wv += t_inv[i][j] * k_col[j];
                    uv += t_inv[i][j] * v_col[j];
                }
                w[i][d] = wv;
                u[i][d] = uv;
            }
        }
        let mut delta = [[0.0f32; D]; B];
        for i in 0..count {
            for col in 0..D {
                let mut ws = 0.0f32;
                for d in 0..D {
                    ws += w[i][d] * state[d][col];
                }
                delta[i][col] = u[i][col] - ws;
            }
        }
        for i in 0..count {
            for col in 0..D {
                let mut qs_v = 0.0f32;
                for d in 0..D {
                    qs_v += q_sc[i][d] * state[d][col];
                }
                for j in 0..=i {
                    qs_v += mqk[i][j] * delta[j][col];
                }
                outputs[t0 + i][col] = qs_v * scale;
            }
        }
        for d in 0..D {
            for col in 0..D {
                let mut upd = state[d][col] * d_prod;
                for i in 0..count {
                    upd += k_sc[i][d] * delta[i][col];
                }
                state[d][col] = upd;
            }
        }
    }
    outputs
}

fn synth_inputs(rows: usize) -> (Vec<[f32; D]>, Vec<[f32; D]>, Vec<[f32; D]>, Vec<f32>, Vec<f32>) {
    let mut qs = vec![[0.0; D]; rows];
    let mut ks = vec![[0.0; D]; rows];
    let mut vs = vec![[0.0; D]; rows];
    let mut betas = vec![0.0; rows];
    let mut decays = vec![0.0; rows];
    for t in 0..rows {
        let mut kn = 0.0f32;
        let mut qn = 0.0f32;
        for d in 0..D {
            let x = ((t * 31 + d * 17 + 5) % 97) as f32 / 97.0 - 0.5;
            let y = ((t * 19 + d * 29 + 11) % 89) as f32 / 89.0 - 0.5;
            let z = ((t * 13 + d * 23 + 7) % 83) as f32 / 83.0 - 0.5;
            qs[t][d] = x;
            ks[t][d] = y;
            vs[t][d] = z;
            qn += x * x;
            kn += y * y;
        }
        for d in 0..D {
            qs[t][d] /= qn.sqrt();
            ks[t][d] /= kn.sqrt();
        }
        betas[t] = 0.05 + 0.25 * (((t * 7 + 3) % 19) as f32 / 19.0);
        decays[t] = 0.85 + 0.14 * (((t * 11 + 1) % 13) as f32 / 13.0);
    }
    (qs, ks, vs, betas, decays)
}

#[test]
fn wy_gdn_matches_exact_on_non_multiple_of_16_and_chunk_split() {
    let rows = 37usize;
    let (qs, ks, vs, betas, decays) = synth_inputs(rows);

    let mut st_ref = [[0.0f32; D]; D];
    let mut out_ref = Vec::with_capacity(rows);
    for t in 0..rows {
        out_ref.push(ref_gdn_step(&mut st_ref, &qs[t], &ks[t], &vs[t], betas[t], decays[t]));
    }

    // 1. Durchlauf am Stück (37 = 16 + 16 + 5)
    let mut st_wy = [[0.0f32; D]; D];
    let out_wy = wy_gdn_run(&mut st_wy, &qs, &ks, &vs, &betas, &decays);

    // 2. Geteilter Durchlauf (19 + 18 über nicht-16er-Grenze!)
    let mut st_split = [[0.0f32; D]; D];
    let mut out_split = wy_gdn_run(&mut st_split, &qs[..19], &ks[..19], &vs[..19], &betas[..19], &decays[..19]);
    out_split.extend(wy_gdn_run(&mut st_split, &qs[19..], &ks[19..], &vs[19..], &betas[19..], &decays[19..]));

    let mut max_out_err = 0.0f32;
    let mut max_split_err = 0.0f32;
    for t in 0..rows {
        for d in 0..D {
            max_out_err = max_out_err.max((out_ref[t][d] - out_wy[t][d]).abs());
            max_split_err = max_split_err.max((out_ref[t][d] - out_split[t][d]).abs());
        }
    }
    let mut max_st_err = 0.0f32;
    let mut max_st_split_err = 0.0f32;
    for i in 0..D {
        for j in 0..D {
            max_st_err = max_st_err.max((st_ref[i][j] - st_wy[i][j]).abs());
            max_st_split_err = max_st_split_err.max((st_ref[i][j] - st_split[i][j]).abs());
        }
    }
    assert!(max_out_err < 1e-5, "WY output err {max_out_err}");
    assert!(max_split_err < 1e-5, "WY split output err {max_split_err}");
    assert!(max_st_err < 1e-5, "WY state err {max_st_err}");
    assert!(max_st_split_err < 1e-5, "WY split state err {max_st_split_err}");
}

#[cfg(feature = "level-zero")]
#[test]
#[ignore]
fn wy_gdn_b70_accuracy_and_2k_bench() {
    use ikarus_l0::Device;
    use ikarus_prefill::xmx::Xmx;
    use std::ffi::c_void;
    use std::time::Instant;

    let dev = Device::open(0xe223).expect("B70 open");
    let mut xmx = Xmx::load(&dev).expect("Xmx load");
    let list = dev.compute_list(true).expect("compute list");

    // 1. Genauigkeit: rows=71 (nicht durch 32 teilbar!) gegen exakt FP32 (scan=false)
    let rows = 71usize;
    let mut packed_host = vec![0.0f32; rows * 8256];
    let mut seed = 0x1234_5678u32;
    let mut next_f = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((seed >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    };
    for t in 0..rows {
        let base = t * 8256;
        // Normalisierte Q/K-Köpfe (wie echte L2-Norm im Modell)
        for h in 0..16 {
            let mut nq = 0.0f32;
            let mut nk = 0.0f32;
            for d in 0..128 {
                let q = next_f();
                let k = next_f();
                packed_host[base + h * 128 + d] = q;
                packed_host[base + 2048 + h * 128 + d] = k;
                nq += q * q;
                nk += k * k;
            }
            let iq = 1.0 / nq.sqrt();
            let ik = 1.0 / nk.sqrt();
            for d in 0..128 {
                packed_host[base + h * 128 + d] *= iq;
                packed_host[base + 2048 + h * 128 + d] *= ik;
            }
        }
        for i in 0..4096 {
            packed_host[base + 4096 + i] = next_f() * 0.5;
        }
        for h in 0..32 {
            packed_host[base + 8192 + h] = 0.05 + 0.4 * (next_f() * 0.5 + 0.5);
            packed_host[base + 8224 + h] = 0.85 + 0.14 * (next_f() * 0.5 + 0.5);
        }
    }

    let packed_dev = dev.alloc_device(packed_host.len() * 4, 64).expect("packed");
    let st_ref = dev.alloc_device(32 * 128 * 128 * 4, 64).expect("st_ref");
    let st_wy = dev.alloc_device(32 * 128 * 128 * 4, 64).expect("st_wy");
    let out_ref = dev.alloc_device(rows * 4096 * 4, 64).expect("out_ref");
    let out_wy = dev.alloc_device(rows * 4096 * 4, 64).expect("out_wy");
    let zero_st = vec![0.0f32; 32 * 128 * 128];
    let mut got_ref = vec![0.0f32; rows * 4096];
    let mut got_wy = vec![0.0f32; rows * 4096];
    let mut s_ref = vec![0.0f32; 32 * 128 * 128];
    let mut s_wy = vec![0.0f32; 32 * 128 * 128];

    unsafe {
        list.copy(packed_dev.ptr, packed_host.as_ptr() as *const c_void, packed_host.len() * 4, None).unwrap();
        list.copy(st_ref.ptr, zero_st.as_ptr() as *const c_void, zero_st.len() * 4, None).unwrap();
        list.copy(st_wy.ptr, zero_st.as_ptr() as *const c_void, zero_st.len() * 4, None).unwrap();
        xmx.gdn(&list, false, rows as u32, st_ref.ptr as *const c_void, packed_dev.ptr as *const c_void, out_ref.ptr as *const c_void).unwrap();
        xmx.gdn(&list, true, rows as u32, st_wy.ptr as *const c_void, packed_dev.ptr as *const c_void, out_wy.ptr as *const c_void).unwrap();
        list.copy(got_ref.as_mut_ptr() as *mut c_void, out_ref.ptr, got_ref.len() * 4, None).unwrap();
        list.copy(got_wy.as_mut_ptr() as *mut c_void, out_wy.ptr, got_wy.len() * 4, None).unwrap();
        list.copy(s_ref.as_mut_ptr() as *mut c_void, st_ref.ptr, s_ref.len() * 4, None).unwrap();
        list.copy(s_wy.as_mut_ptr() as *mut c_void, st_wy.ptr, s_wy.len() * 4, None).unwrap();
        list.sync().unwrap();
    }

    let mut max_out = 0.0f32;
    let mut l2_err = 0.0f64;
    let mut l2_ref = 0.0f64;
    for (a, b) in got_ref.iter().zip(&got_wy) {
        let d = (a - b).abs();
        max_out = max_out.max(d);
        l2_err += (d as f64) * (d as f64);
        l2_ref += (*a as f64) * (*a as f64);
    }
    let rel_out = (l2_err / l2_ref).sqrt();
    let max_st = s_ref.iter().zip(&s_wy).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("B70 WY-GDN B=16 (rows=71 vs exact FP32): max_out={max_out:.6}, rel_l2={rel_out:.6}, max_st={max_st:.6}");
    assert!(rel_out < 5e-3, "WY-GDN B=32 rel_l2 too high: {rel_out}");

    // 2. 2K Benchmark (rows=2048, 30 GDN-Layer hochgerechnet)
    let p2k = dev.alloc_device(2048 * 8256 * 4, 64).expect("p2k");
    let o2k = dev.alloc_device(2048 * 4096 * 4, 64).expect("o2k");
    unsafe {
        for r in 0..2048usize {
            let src = &packed_host[(r % rows) * 8256..(r % rows + 1) * 8256];
            list.copy((p2k.ptr as *mut f32).add(r * 8256) as *mut c_void, src.as_ptr() as *const c_void, 8256 * 4, None).unwrap();
        }
        list.copy(st_wy.ptr, zero_st.as_ptr() as *const c_void, zero_st.len() * 4, None).unwrap();
        list.sync().unwrap();
    }
    // Warmup
    unsafe {
        xmx.gdn(&list, true, 2048, st_wy.ptr as *const c_void, p2k.ptr as *const c_void, o2k.ptr as *const c_void).unwrap();
        list.sync().unwrap();
    }
    let iters = 15usize;
    let t0 = Instant::now();
    unsafe {
        for _ in 0..iters {
            xmx.gdn(&list, true, 2048, st_wy.ptr as *const c_void, p2k.ptr as *const c_void, o2k.ptr as *const c_void).unwrap();
        }
        list.sync().unwrap();
    }
    let per_l = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
    println!("B70 WY-GDN B=16 2K: {per_l:.3} ms/layer -> {:.1} ms (30L)", per_l * 30.0);
}
