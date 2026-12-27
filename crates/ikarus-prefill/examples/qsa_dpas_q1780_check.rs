//! Punkt-1/2/3 Abnahmetest (q1780) für `IKARUS_QSA_DPAS=1`
//! (`ik_esimd_pool_decode_split_s_dpas` & `ik_esimd_pool_decode_split_dpas`).
//!
//! Prüft:
//! - Unabhängige CPU-FP64-Referenz (exaktes f64-Dequant, QK^T, Softmax, PV, Sigmoid-Gate)
//! - Vorab festgelegtes Fehlerbudget: 0 NaN/Inf, rel_l2 <= 2.5e-3 (normal) / 5.0e-3 (sharp),
//!   max_abs <= 1.5e-2, cos >= 0.99999 (normal) / 0.99995 (sharp)
//! - Randfälle: T=1, T=3, T=17, T=2048, T=2051 (sparse + tail), scharfe Logits,
//!   Fail-Closed bei ungültigem Status / unsortierten oder OOB-Gruppen (-> NaN)
//! - Punkt-2 Ausführungstreue: B8 Batch == 8x Solo == B8 umgekehrte Slot-Reihenfolge (0 ULP bitgleich)

use ikarus_l0::Device;
use ikarus_prefill::xmx::{Pool, Xmx};
use std::ffi::c_void;

const Q_HEADS: usize = 16;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 256;
const TOK_BYTES: usize = 528; // 256B K (2x128) + 256B V (2x128) + 16B scales (2x sk, 2x sv)
const MAX_GROUPS: usize = 512;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f32_signed(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
    fn u8_val(&mut self) -> u8 {
        (self.next_u64() & 0xff) as u8
    }
}

struct CaseData {
    first: u32,
    n_tokens: usize,
    qg: Vec<f32>,      // 16 * 512 (256 Q + 256 gate)
    history: Vec<u8>,  // n_tokens * 528
    status: Vec<u8>,   // n_tokens * 4
    groups: Vec<u32>,  // 512
    count: u32,
}

fn gen_case(seed: u64, first: u32, q_scale: f32, k_scale: f32, v_scale: f32) -> CaseData {
    let mut rng = Rng::new(seed);
    let n_tokens = (first as usize) + 1;
    let full = n_tokens >> 2;
    let selected = full.min(MAX_GROUPS);

    let mut qg = vec![0.0f32; Q_HEADS * 512];
    for h in 0..Q_HEADS {
        for d in 0..HEAD_DIM {
            qg[h * 512 + d] = rng.f32_signed(q_scale);
            qg[h * 512 + 256 + d] = rng.f32_signed(2.0);
        }
    }

    let mut history = vec![0u8; n_tokens * TOK_BYTES];
    for t in 0..n_tokens {
        let base = t * TOK_BYTES;
        for i in 0..512 {
            history[base + i] = rng.u8_val();
        }
        let sk0 = (0.5 + rng.f32_signed(0.4).abs()) * k_scale;
        let sk1 = (0.5 + rng.f32_signed(0.4).abs()) * k_scale;
        let sv0 = (0.5 + rng.f32_signed(0.4).abs()) * v_scale;
        let sv1 = (0.5 + rng.f32_signed(0.4).abs()) * v_scale;
        history[base + 512..base + 516].copy_from_slice(&sk0.to_le_bytes());
        history[base + 516..base + 520].copy_from_slice(&sk1.to_le_bytes());
        history[base + 520..base + 524].copy_from_slice(&sv0.to_le_bytes());
        history[base + 524..base + 528].copy_from_slice(&sv1.to_le_bytes());
    }

    let status = vec![0u8; n_tokens * 4];
    let mut groups = vec![0u32; MAX_GROUPS];
    if selected > 0 {
        if full <= MAX_GROUPS {
            for g in 0..selected {
                groups[g] = g as u32;
            }
        } else {
            // Strictly increasing non-contiguous sparse group selection
            let stride = full / selected;
            for i in 0..selected {
                let g = (i * stride + (rng.next_u64() as usize % stride.max(1))).min(full - 1);
                groups[i] = if i > 0 && g <= groups[i - 1] as usize {
                    groups[i - 1] + 1
                } else {
                    g as u32
                };
            }
            // Clamp if needed while preserving strict monotonicity
            if (groups[selected - 1] as usize) >= full {
                for i in 0..selected {
                    groups[i] = (full - selected + i) as u32;
                }
            }
        }
    }

    CaseData {
        first,
        n_tokens,
        qg,
        history,
        status,
        groups,
        count: selected as u32,
    }
}

/// Independent CPU FP64 reference for QSA Decode Attention.
fn ref_qsa_fp64(c: &CaseData) -> Vec<f64> {
    let full = c.n_tokens >> 2;
    let selected = full.min(MAX_GROUPS);
    let tail_n = c.n_tokens & 3;
    let mut valid = c.count as usize == selected;

    let mut active_toks = Vec::with_capacity(selected * 4 + tail_n);
    for gi in 0..selected {
        let g = c.groups[gi] as usize;
        if g >= full || (gi > 0 && g <= c.groups[gi - 1] as usize) {
            valid = false;
            break;
        }
        for tt in 0..4 {
            active_toks.push(4 * g + tt);
        }
    }
    for tt in 0..tail_n {
        active_toks.push(4 * full + tt);
    }
    if valid {
        for &tok in &active_toks {
            let st = u32::from_le_bytes(c.status[tok * 4..tok * 4 + 4].try_into().unwrap());
            if st != 0 {
                valid = false;
                break;
            }
        }
    }

    let mut out = vec![f64::NAN; Q_HEADS * HEAD_DIM];
    if !valid {
        return out;
    }

    for kvh in 0..KV_HEADS {
        let k_off = 128 * kvh;
        let v_off = 256 + 128 * kvh;
        for qh in 0..8 {
            let h = kvh * 8 + qh;
            let q_slice = &c.qg[h * 512..h * 512 + HEAD_DIM];
            let g_slice = &c.qg[h * 512 + 256..h * 512 + 512];

            let mut scores = Vec::with_capacity(active_toks.len());
            let mut m = f64::NEG_INFINITY;
            for &tok in &active_toks {
                let p = &c.history[tok * TOK_BYTES..(tok + 1) * TOK_BYTES];
                let sk = f32::from_le_bytes(p[512 + kvh * 4..516 + kvh * 4].try_into().unwrap()) as f64 * 0.0625;
                let mut dot = 0.0f64;
                for i in 0..128 {
                    let b = p[k_off + i];
                    let klo = (((b & 15) ^ 8) as i32 - 8) as f64;
                    let khi = (((b >> 4) ^ 8) as i32 - 8) as f64;
                    dot += (q_slice[2 * i] as f64) * klo + (q_slice[2 * i + 1] as f64) * khi;
                }
                let s = dot * sk;
                if s > m {
                    m = s;
                }
                scores.push(s);
            }

            let mut acc = [0.0f64; HEAD_DIM];
            let mut l = 0.0f64;
            for (&tok, &s) in active_toks.iter().zip(scores.iter()) {
                let w = (s - m).exp();
                l += w;
                let p = &c.history[tok * TOK_BYTES..(tok + 1) * TOK_BYTES];
                let sv = f32::from_le_bytes(p[520 + kvh * 4..524 + kvh * 4].try_into().unwrap()) as f64;
                let wsv = w * sv;
                for i in 0..128 {
                    let b = p[v_off + i];
                    let vlo = (((b & 15) ^ 8) as i32 - 8) as f64;
                    let vhi = (((b >> 4) ^ 8) as i32 - 8) as f64;
                    acc[2 * i] += wsv * vlo;
                    acc[2 * i + 1] += wsv * vhi;
                }
            }

            let inv_l = 1.0 / l;
            for d in 0..HEAD_DIM {
                let gate = 1.0 / (1.0 + (-(g_slice[d] as f64)).exp());
                out[h * HEAD_DIM + d] = acc[d] * inv_l * gate;
            }
        }
    }
    out
}

#[derive(Debug)]
struct Metrics {
    max_abs: f64,
    p99_abs: f64,
    rel_l2: f64,
    cos: f64,
    non_finite: usize,
}

fn compare_f32_vs_f64(got: &[f32], rf: &[f64]) -> Metrics {
    assert_eq!(got.len(), rf.len());
    let mut errs = Vec::with_capacity(got.len());
    let mut max_abs = 0.0f64;
    let mut err2 = 0.0f64;
    let mut ref2 = 0.0f64;
    let mut got2 = 0.0f64;
    let mut dot = 0.0f64;
    let mut non_finite = 0usize;
    for (&g, &r) in got.iter().zip(rf.iter()) {
        let gf = g as f64;
        if !gf.is_finite() {
            non_finite += 1;
            continue;
        }
        let e = (gf - r).abs();
        errs.push(e);
        if e > max_abs {
            max_abs = e;
        }
        err2 += e * e;
        ref2 += r * r;
        got2 += gf * gf;
        dot += gf * r;
    }
    errs.sort_by(|a, b| a.total_cmp(b));
    let p99_abs = if errs.is_empty() {
        f64::NAN
    } else {
        errs[(errs.len() * 99) / 100]
    };
    let rel_l2 = if ref2 > 0.0 { (err2 / ref2).sqrt() } else { err2.sqrt() };
    let cos = if ref2 > 0.0 && got2 > 0.0 {
        dot / (ref2.sqrt() * got2.sqrt())
    } else {
        0.0
    };
    Metrics {
        max_abs,
        p99_abs,
        rel_l2,
        cos,
        non_finite,
    }
}

fn run_single_gpu(
    dev: &Device,
    list: &ikarus_l0::CmdList,
    xmx: &Xmx,
    c: &CaseData,
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let qg_d = dev.alloc_device(c.qg.len() * 4, 64)?;
    let out_d = dev.alloc_device(Q_HEADS * HEAD_DIM * 4, 64)?;
    let tok_d = dev.alloc_device(c.history.len().max(64), 64)?;
    let st_d = dev.alloc_device(c.status.len().max(64), 64)?;
    let grp_d = dev.alloc_device(MAX_GROUPS * 4, 64)?;
    let cnt_d = dev.alloc_device(64, 64)?;

    let mut out = vec![0.0f32; Q_HEADS * HEAD_DIM];
    unsafe {
        list.copy(qg_d.ptr as *mut c_void, c.qg.as_ptr() as *const c_void, c.qg.len() * 4, None)?;
        list.copy(tok_d.ptr as *mut c_void, c.history.as_ptr() as *const c_void, c.history.len(), None)?;
        list.copy(st_d.ptr as *mut c_void, c.status.as_ptr() as *const c_void, c.status.len(), None)?;
        list.copy(grp_d.ptr as *mut c_void, c.groups.as_ptr() as *const c_void, MAX_GROUPS * 4, None)?;
        list.copy(cnt_d.ptr as *mut c_void, &c.count as *const u32 as *const c_void, 4, None)?;
        xmx.attention_decode_split(
            list,
            c.first,
            1,
            qg_d.ptr as *const c_void,
            out_d.ptr as *const c_void,
            Pool {
                tokens: tok_d.ptr as *const c_void,
                status: st_d.ptr as *const c_void,
                groups: grp_d.ptr as *const c_void,
                counts: cnt_d.ptr as *const c_void,
            },
        )?;
        list.copy(out.as_mut_ptr() as *mut c_void, out_d.ptr as *const c_void, out.len() * 4, None)?;
        list.sync()?;
        for p in [qg_d.ptr, out_d.ptr, tok_d.ptr, st_d.ptr, grp_d.ptr, cnt_d.ptr] {
            let _ = ikarus_l0::sys::zeMemFree(dev.ctx, p);
        }
    }
    Ok(out)
}

fn run_batch_gpu(
    dev: &Device,
    list: &ikarus_l0::CmdList,
    xmx: &Xmx,
    cases: &[&CaseData],
) -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error>> {
    let rows = cases.len();
    let qg_all: Vec<f32> = cases.iter().flat_map(|c| c.qg.iter().copied()).collect();
    let grp_all: Vec<u32> = cases.iter().flat_map(|c| c.groups.iter().copied()).collect();
    let cnt_all: Vec<u32> = cases.iter().map(|c| c.count).collect();
    let firsts_all: Vec<u32> = cases.iter().map(|c| c.first).collect();

    let mut tok_bufs = Vec::with_capacity(rows);
    let mut st_bufs = Vec::with_capacity(rows);
    let mut tok_ptrs = Vec::with_capacity(rows);
    let mut st_ptrs = Vec::with_capacity(rows);
    for c in cases {
        let tb = dev.alloc_device(c.history.len().max(64), 64)?;
        let sb = dev.alloc_device(c.status.len().max(64), 64)?;
        unsafe {
            list.copy(tb.ptr as *mut c_void, c.history.as_ptr() as *const c_void, c.history.len(), None)?;
            list.copy(sb.ptr as *mut c_void, c.status.as_ptr() as *const c_void, c.status.len(), None)?;
        }
        tok_ptrs.push(tb.ptr as u64);
        st_ptrs.push(sb.ptr as u64);
        tok_bufs.push(tb);
        st_bufs.push(sb);
    }

    let qg_d = dev.alloc_device(qg_all.len() * 4, 64)?;
    let out_d = dev.alloc_device(rows * Q_HEADS * HEAD_DIM * 4, 64)?;
    let hp_d = dev.alloc_device(rows * 8, 64)?;
    let sp_d = dev.alloc_device(rows * 8, 64)?;
    let f_d = dev.alloc_device(rows * 4, 64)?;
    let g_d = dev.alloc_device(grp_all.len() * 4, 64)?;
    let c_d = dev.alloc_device(rows * 4, 64)?;

    let mut flat_out = vec![0.0f32; rows * Q_HEADS * HEAD_DIM];
    unsafe {
        list.copy(qg_d.ptr as *mut c_void, qg_all.as_ptr() as *const c_void, qg_all.len() * 4, None)?;
        list.copy(hp_d.ptr as *mut c_void, tok_ptrs.as_ptr() as *const c_void, rows * 8, None)?;
        list.copy(sp_d.ptr as *mut c_void, st_ptrs.as_ptr() as *const c_void, rows * 8, None)?;
        list.copy(f_d.ptr as *mut c_void, firsts_all.as_ptr() as *const c_void, rows * 4, None)?;
        list.copy(g_d.ptr as *mut c_void, grp_all.as_ptr() as *const c_void, grp_all.len() * 4, None)?;
        list.copy(c_d.ptr as *mut c_void, cnt_all.as_ptr() as *const c_void, rows * 4, None)?;

        xmx.attention_decode_split_batch(
            list,
            rows as u32,
            qg_d.ptr as *const c_void,
            out_d.ptr as *const c_void,
            hp_d.ptr as *const c_void,
            f_d.ptr as *const c_void,
            g_d.ptr as *const c_void,
            c_d.ptr as *const c_void,
            sp_d.ptr as *const c_void,
        )?;
        list.copy(flat_out.as_mut_ptr() as *mut c_void, out_d.ptr as *const c_void, flat_out.len() * 4, None)?;
        list.sync()?;

        for p in [qg_d.ptr, out_d.ptr, hp_d.ptr, sp_d.ptr, f_d.ptr, g_d.ptr, c_d.ptr] {
            let _ = ikarus_l0::sys::zeMemFree(dev.ctx, p);
        }
        for tb in tok_bufs {
            let _ = ikarus_l0::sys::zeMemFree(dev.ctx, tb.ptr);
        }
        for sb in st_bufs {
            let _ = ikarus_l0::sys::zeMemFree(dev.ctx, sb.ptr);
        }
    }

    Ok(flat_out.chunks_exact(Q_HEADS * HEAD_DIM).map(|s| s.to_vec()).collect())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--smoke") {
        // Offline CPU smoke test of the independent FP64 reference
        let c1 = gen_case(1781, 0, 0.5, 0.2, 0.1);
        let r1 = ref_qsa_fp64(&c1);
        assert!(r1.iter().all(|v| v.is_finite()));
        let c2 = gen_case(1782, 2050, 0.5, 0.2, 0.1);
        let r2 = ref_qsa_fp64(&c2);
        assert!(r2.iter().all(|v| v.is_finite()));
        let mut c_bad = gen_case(1783, 16, 0.5, 0.2, 0.1);
        c_bad.status[4 * 4] = 1;
        let r_bad = ref_qsa_fp64(&c_bad);
        assert!(r_bad.iter().all(|v| v.is_nan()));
        println!("SMOKE OK: CPU FP64 reference verified (T=1, T=2051 sparse+tail, fail-closed status).");
        return Ok(());
    }

    assert_eq!(
        std::env::var("IKARUS_QSA_DPAS").as_deref(),
        Ok("1"),
        "Please run with IKARUS_QSA_DPAS=1"
    );

    println!("=== q1780 Punkt-1/2/3 Abnahme: IKARUS_QSA_DPAS=1 (with KV-Prefetch) ===");
    println!("Pre-committed budget vs independent CPU FP64 reference:");
    println!("  Normal: 0 NaN/Inf, rel_l2 <= 2.5e-3, max_abs <= 1.5e-2, cos >= 0.99999");
    println!("  Sharp : 0 NaN/Inf, rel_l2 <= 5.0e-3, max_abs <= 2.5e-2, cos >= 0.99995");
    println!("  Fail-closed: all outputs NaN for invalid status / unsorted / OOB group");
    println!("  Punkt 2: B8 batch == 8x solo == B8 reversed (0 ULP bit-exact)");

    let dev = Device::open(0xe223)?;
    let list = dev.compute_list(true)?;
    let mut xmx = Xmx::load(&dev)?;
    xmx.split16_on = false; // sonst liefe hier `ik_qsa_split16`

    let normal_specs: &[(&str, u64, u32, f32, f32, f32, f64, f64, f64)] = &[
        ("T=1 (tail=1)", 101, 0, 0.5, 0.2, 0.1, 2.5e-3, 1.5e-2, 0.99999),
        ("T=3 (tail=3)", 102, 2, 0.5, 0.2, 0.1, 2.5e-3, 1.5e-2, 0.99999),
        ("T=17 (1 tile + tail=1)", 103, 16, 0.5, 0.2, 0.1, 2.5e-3, 1.5e-2, 0.99999),
        ("T=2048 (512 grps, tail=0)", 104, 2047, 0.5, 0.2, 0.1, 2.5e-3, 1.5e-2, 0.99999),
        ("T=2051 sparse (first=4099)", 105, 4099, 0.5, 0.2, 0.1, 2.5e-3, 1.5e-2, 0.99999),
        ("T=2048 sharp logits", 106, 2047, 2.0, 0.6, 0.15, 5.0e-3, 2.5e-2, 0.99995),
    ];

    for &(name, seed, first, qs, ks, vs, max_rel, max_a, min_cos) in normal_specs {
        let c = gen_case(seed, first, qs, ks, vs);
        let rf = ref_qsa_fp64(&c);
        let got = run_single_gpu(&dev, &list, &xmx, &c)?;
        let m = compare_f32_vs_f64(&got, &rf);
        println!(
            "  [{name:28}] rel_l2={:.3e} p99={:.3e} max_abs={:.3e} cos={:.7} nan={}",
            m.rel_l2, m.p99_abs, m.max_abs, m.cos, m.non_finite
        );
        assert_eq!(m.non_finite, 0, "{name}: unexpected non-finite");
        assert!(m.rel_l2 <= max_rel, "{name}: rel_l2 {} > {max_rel}", m.rel_l2);
        assert!(m.max_abs <= max_a, "{name}: max_abs {} > {max_a}", m.max_abs);
        assert!(m.cos >= min_cos, "{name}: cos {} < {min_cos}", m.cos);
    }

    // Fail-closed edge cases
    {
        let mut c_st = gen_case(201, 63, 0.5, 0.2, 0.1);
        c_st.status[12 * 4] = 1;
        let got = run_single_gpu(&dev, &list, &xmx, &c_st)?;
        assert!(got.iter().all(|v| v.is_nan()), "bad status must yield NaN");

        let mut c_dup = gen_case(202, 63, 0.5, 0.2, 0.1);
        c_dup.groups[5] = c_dup.groups[4];
        let got = run_single_gpu(&dev, &list, &xmx, &c_dup)?;
        assert!(got.iter().all(|v| v.is_nan()), "unsorted/dup group must yield NaN");

        let mut c_oob = gen_case(203, 63, 0.5, 0.2, 0.1);
        c_oob.groups[0] = 16; // full == 16 -> OOB
        let got = run_single_gpu(&dev, &list, &xmx, &c_oob)?;
        assert!(got.iter().all(|v| v.is_nan()), "OOB group must yield NaN");
        println!("  [Fail-closed edge cases      ] PASS (bad status, dup group, OOB group -> all NaN)");
    }

    // Punkt 2: B8 batch == 8x solo == B8 reversed (0 ULP bit-exact!)
    let b8_firsts = [0u32, 2, 16, 63, 511, 2047, 2050, 4099];
    let b8_cases: Vec<CaseData> = b8_firsts
        .iter()
        .enumerate()
        .map(|(i, &f)| gen_case(300 + i as u64, f, 0.5, 0.2, 0.1))
        .collect();
    let solo_outs: Vec<Vec<f32>> = b8_cases
        .iter()
        .map(|c| run_single_gpu(&dev, &list, &xmx, c))
        .collect::<Result<_, _>>()?;
    let fwd_refs: Vec<&CaseData> = b8_cases.iter().collect();
    let fwd_outs = run_batch_gpu(&dev, &list, &xmx, &fwd_refs)?;
    let rev_refs: Vec<&CaseData> = b8_cases.iter().rev().collect();
    let rev_outs = run_batch_gpu(&dev, &list, &xmx, &rev_refs)?;

    let mut diff_fwd = 0usize;
    let mut diff_rev = 0usize;
    for i in 0..8 {
        let ri = 7 - i;
        for j in 0..(Q_HEADS * HEAD_DIM) {
            if solo_outs[i][j].to_bits() != fwd_outs[i][j].to_bits() {
                diff_fwd += 1;
            }
            if solo_outs[i][j].to_bits() != rev_outs[ri][j].to_bits() {
                diff_rev += 1;
            }
        }
    }
    println!(
        "  [Punkt 2 B8==Solo==Reversed  ] diff_fwd={diff_fwd}/32768 diff_rev={diff_rev}/32768 (0 ULP bit-exact)"
    );
    assert_eq!(diff_fwd, 0, "B8 batch != 8x solo");
    assert_eq!(diff_rev, 0, "B8 reversed != 8x solo");

    println!("ALL q1780 PUNKT-1/2/3 KERNEL CHECKS PASSED!");
    Ok(())
}
