//! Clean-Room CPU-Referenz für die mathematischen Bausteine eines Qwen4-Decode-Schritts.
//!
//! Dient als unabhängiges FP64/FP32-Orakel für alle späteren OpenCL-AOT-Decode-Kernel auf der B70:
//! - `rmsnorm_f32`: RMS-Normierung mit Gewichtsvektor
//! - `gdn_decode_step_fp32`: exakter GDN-Einzelschritt mit striktem FP32-Zustand `S` (`d_k × d_v`)
//! - `moe_route_topk`: deterministische Top-K-Routerwahl + Softmax-Normierung
//! - `swiglu_f32`: SiLU(gate) * up in FP64-Zwischenrechnung

/// RMS-Normierung eines Eingabevektors `x` mit Gewichten `w` und `eps` (FP64-Akkumulation).
pub fn rmsnorm_f32(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), w.len());
    let mean_sq = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (x.len() as f64);
    let inv_rms = 1.0 / (mean_sq + eps as f64).sqrt();
    x.iter()
        .zip(w.iter())
        .map(|(&xi, &wi)| ((xi as f64) * inv_rms * (wi as f64)) as f32)
        .collect()
}

/// Exakter Gated-DeltaNet-Einzelschritt (1 Kopf, `d_k × d_v`) in FP32-Zustand `state` (`[d_k][d_v]`):
/// 1. `S <- decay * S` (`decay = exp(g)`)
/// 2. `v_pred = S^T · k`
/// 3. `delta = beta * (v - v_pred)`
/// 4. `S <- S + k ⊗ delta`
/// 5. `o = S^T · q`
///
/// Rechnet alle Skalarprodukte in FP64 und speichert den aktualisierten Zustand in FP32
/// (eliminiert die frühere FP16-Rundung von `S0` an der Decode-Grenze).
#[allow(clippy::too_many_arguments)]
pub fn gdn_decode_step_fp32(
    state: &mut [f32],
    d_k: usize,
    d_v: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: f32,
    beta: f32,
) -> Vec<f32> {
    assert_eq!(state.len(), d_k * d_v);
    assert_eq!(q.len(), d_k);
    assert_eq!(k.len(), d_k);
    assert_eq!(v.len(), d_v);

    let dec = decay as f64;
    let b = beta as f64;

    // 1. Zustand abklingen lassen
    for s in state.iter_mut() {
        *s = ((*s as f64) * dec) as f32;
    }

    // 2. v_pred = S^T · k und 3./4. Rank-1-Update + 5. Ausgabe o = S^T · q
    let mut out = vec![0.0_f32; d_v];
    for j in 0..d_v {
        let mut v_pred = 0.0_f64;
        for i in 0..d_k {
            v_pred += (state[i * d_v + j] as f64) * (k[i] as f64);
        }
        let delta = b * ((v[j] as f64) - v_pred);
        let mut oj = 0.0_f64;
        for i in 0..d_k {
            let s_new = (state[i * d_v + j] as f64) + (k[i] as f64) * delta;
            state[i * d_v + j] = s_new as f32;
            oj += (state[i * d_v + j] as f64) * (q[i] as f64);
        }
        out[j] = oj as f32;
    }
    out
}

/// Deterministische Top-K-Routerwahl für MoE (z. B. 8 aus 256) mit Softmax-Normierung.
/// Bei Gleichstand (inkl. `-0.0` vs `+0.0`) gewinnt der kleinere Experten-Index.
pub fn moe_route_topk(logits: &[f32], top_k: usize) -> Vec<(usize, f32)> {
    assert!(top_k > 0 && top_k <= logits.len());
    let max_l = logits
        .iter()
        .copied()
        .map(|v| if v.is_nan() { f32::NEG_INFINITY } else { v })
        .fold(f32::NEG_INFINITY, f32::max) as f64;
    let exps: Vec<f64> = logits
        .iter()
        .map(|&v| {
            if v.is_nan() {
                0.0
            } else {
                ((v as f64) - max_l).exp()
            }
        })
        .collect();
    let sum_exp: f64 = exps.iter().sum();

    let mut ranked: Vec<(usize, f64)> = exps
        .iter()
        .enumerate()
        .map(|(idx, &e)| (idx, e / sum_exp))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let top = &ranked[..top_k];
    let top_sum: f64 = top.iter().map(|&(_, p)| p).sum();
    top.iter()
        .map(|&(idx, p)| (idx, (p / top_sum) as f32))
        .collect()
}

/// Exakte SwiGLU-Aktivierung: `silu(gate) * up`.
pub fn swiglu_f32(gate: &[f32], up: &[f32]) -> Vec<f32> {
    assert_eq!(gate.len(), up.len());
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| {
            let gf = g as f64;
            let silu = gf / (1.0 + (-gf).exp());
            (silu * (u as f64)) as f32
        })
        .collect()
}

/// Exakte IEEE-754 binary16 → f32 Konvertierung (inkl. Subnormals).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let mant = (bits & 0x03ff) as u32;
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

#[inline]
fn qk_scale_min(sc_bytes: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (sc_bytes[j] & 63, sc_bytes[j + 4] & 63)
    } else {
        (
            (sc_bytes[j + 4] & 0x0f) | ((sc_bytes[j - 4] >> 6) << 4),
            (sc_bytes[j + 4] >> 4) | ((sc_bytes[j] >> 6) << 4),
        )
    }
}

/// Dequantisiert einen GGUF-`Q5_K`-Block (176 Bytes → 256 FP32-Werte).
pub fn dequant_q5_k_block(blk: &[u8]) -> [f32; 256] {
    assert_eq!(blk.len(), 176);
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
    let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) as f64;
    let sc_bytes = &blk[4..16];
    let qh = &blk[16..48];
    let qs = &blk[48..176];
    let mut out = [0.0_f32; 256];
    for ig in 0..4 {
        let (sc0, m0) = qk_scale_min(sc_bytes, ig * 2);
        let (sc1, m1) = qk_scale_min(sc_bytes, ig * 2 + 1);
        let d0 = d * (sc0 as f64);
        let mn0 = dmin * (m0 as f64);
        let d1 = d * (sc1 as f64);
        let mn1 = dmin * (m1 as f64);
        let u1 = 1u8 << (ig * 2);
        let u2 = 1u8 << (ig * 2 + 1);
        for l in 0..32 {
            let qb = qs[ig * 32 + l];
            let hb = qh[l];
            let q0 = (qb & 0x0f) | if (hb & u1) != 0 { 16 } else { 0 };
            let q1 = (qb >> 4) | if (hb & u2) != 0 { 16 } else { 0 };
            out[ig * 64 + l] = (d0 * (q0 as f64) - mn0) as f32;
            out[ig * 64 + 32 + l] = (d1 * (q1 as f64) - mn1) as f32;
        }
    }
    out
}

/// Dequantisiert einen GGUF-`Q6_K`-Block (210 Bytes → 256 FP32-Werte).
pub fn dequant_q6_k_block(blk: &[u8]) -> [f32; 256] {
    assert_eq!(blk.len(), 210);
    let ql = &blk[0..128];
    let qh = &blk[128..192];
    let sc = &blk[192..208];
    let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]])) as f64;
    let mut out = [0.0_f32; 256];
    for n128 in 0..2 {
        let ql_off = n128 * 64;
        let qh_off = n128 * 32;
        let sc_off = n128 * 8;
        let base = n128 * 128;
        for l in 0..32 {
            let is = l / 16;
            let ql0 = ql[ql_off + l];
            let ql1 = ql[ql_off + 32 + l];
            let qhb = qh[qh_off + l];
            let q1 = (((ql0 & 0x0f) | ((qhb & 3) << 4)) as i32) - 32;
            let q2 = (((ql1 & 0x0f) | (((qhb >> 2) & 3) << 4)) as i32) - 32;
            let q3 = (((ql0 >> 4) | (((qhb >> 4) & 3) << 4)) as i32) - 32;
            let q4 = (((ql1 >> 4) | (((qhb >> 6) & 3) << 4)) as i32) - 32;
            out[base + l] = (d * ((sc[sc_off + is] as i8) as f64) * (q1 as f64)) as f32;
            out[base + 32 + l] = (d * ((sc[sc_off + is + 2] as i8) as f64) * (q2 as f64)) as f32;
            out[base + 64 + l] = (d * ((sc[sc_off + is + 4] as i8) as f64) * (q3 as f64)) as f32;
            out[base + 96 + l] = (d * ((sc[sc_off + is + 6] as i8) as f64) * (q4 as f64)) as f32;
        }
    }
    out
}

/// Wertetabelle von IQ4_NL und IQ4_XS (ggml `kvalues_iq4nl`).
pub const IQ4NL_VALUES: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// IQ4_NL: f16-Skala, 32 Werte zu 4 Bit: die niedrigen Halbbytes sind Werte 0..16, die hohen 16..32.
pub fn dequant_iq4_nl_block(blk: &[u8]) -> [f32; 32] {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    std::array::from_fn(|i| d * f32::from(IQ4NL_VALUES[usize::from((blk[2 + i % 16] >> (i / 16 * 4)) & 15)]))
}

/// IQ3_S: f16-Skala, 256 Werte. 64 Codes (8 Bit + 1 hohes Bit) zu 4 Beträgen, 32 Vorzeichenbytes, 8 Skalen zu 4 Bit.
pub fn dequant_iq3_s_block(blk: &[u8; 110]) -> [f32; 256] {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    std::array::from_fn(|v| {
        let i = v / 4;
        let code = usize::from(blk[2 + i]) | usize::from((blk[66 + i / 8] >> (i % 8)) & 1) << 8;
        let scale = f32::from(1 + 2 * ((blk[106 + v / 64] >> (v / 32 % 2 * 4)) & 15));
        let x = d * scale * f32::from(crate::iq_tables::IQ3S_GRID[code].to_le_bytes()[v % 4]);
        if blk[74 + v / 8] >> (v % 8) & 1 == 1 { -x } else { x }
    })
}

/// Q2_0: f16-Skala (oft negativ), 64 Werte zu 2 Bit, Wert (q - 1) · d.
pub fn dequant_q2_0_block(blk: &[u8]) -> [f32; 64] {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    std::array::from_fn(|i| (i32::from((blk[2 + i / 4] >> (2 * (i % 4))) & 3) - 1) as f32 * d)
}

/// Dequantisiert einen GGUF-`Q8_0`-Block (34 Bytes → 32 FP32-Werte).
pub fn dequant_q8_0_block(blk: &[u8]) -> [f32; 32] {
    assert_eq!(blk.len(), 34);
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
    let mut out = [0.0_f32; 32];
    for i in 0..32 {
        out[i] = (d * ((blk[2 + i] as i8) as f64)) as f32;
    }
    out
}

/// Dequantisiert einen GGUF-`Q4_K`-Block (144 Bytes → 256 FP32-Werte).
pub fn dequant_q4_k_block(blk: &[u8]) -> [f32; 256] {
    assert_eq!(blk.len(), 144);
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
    let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) as f64;
    let sc_bytes = &blk[4..16];
    let qs = &blk[16..144];
    let mut out = [0.0_f32; 256];
    for ig in 0..4 {
        let (sc0, m0) = qk_scale_min(sc_bytes, ig * 2);
        let (sc1, m1) = qk_scale_min(sc_bytes, ig * 2 + 1);
        let d0 = d * (sc0 as f64);
        let mn0 = dmin * (m0 as f64);
        let d1 = d * (sc1 as f64);
        let mn1 = dmin * (m1 as f64);
        for l in 0..32 {
            let qb = qs[ig * 32 + l];
            out[ig * 64 + l] = (d0 * ((qb & 0x0f) as f64) - mn0) as f32;
            out[ig * 64 + 32 + l] = (d1 * ((qb >> 4) as f64) - mn1) as f32;
        }
    }
    out
}

/// Dequantisiert einen GGUF-`IQ4_XS`-Block (136 Bytes → 256 FP32-Werte).
pub fn dequant_iq4_xs_block(blk: &[u8]) -> [f32; 256] {
    const TABLE: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    assert_eq!(blk.len(), 136);
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
    let sc_h = u16::from_le_bytes([blk[2], blk[3]]);
    let sc_l = &blk[4..8];
    let qs = &blk[8..136];
    let mut out = [0.0_f32; 256];
    for ib in 0..8 {
        let ls_lo = ((sc_l[ib / 2] >> ((ib & 1) * 4)) & 0x0f) as i32;
        let ls_hi = ((sc_h >> (ib * 2)) & 0x03) as i32;
        let dl = d * ((ls_lo | (ls_hi << 4)) - 32) as f64;
        for l in 0..16 {
            let qb = qs[ib * 16 + l];
            out[ib * 32 + l] = (dl * (TABLE[(qb & 0x0f) as usize] as f64)) as f32;
            out[ib * 32 + 16 + l] = (dl * (TABLE[(qb >> 4) as usize] as f64)) as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_scales_unit_vector_identically() {
        let x = [3.0_f32, 4.0, 0.0, 0.0];
        let w = [1.0_f32; 4];
        let y = rmsnorm_f32(&x, &w, 0.0);
        // rms = sqrt((9+16)/4) = 2.5
        assert!((y[0] - 1.2).abs() < 1e-6);
        assert!((y[1] - 1.6).abs() < 1e-6);
    }

    #[test]
    fn gdn_fp32_step_matches_exact_delta_rule_without_fp16_drift() {
        // 2x2 Zustand, decay=0.5, beta=1.0 -> bei k=[1,0] ersetzt der Schritt Zeile 0 exakt durch v.
        let mut s = vec![2.0_f32, 4.0, 6.0, 8.0];
        let q = [1.0_f32, 0.5];
        let k = [1.0_f32, 0.0];
        let v = [10.0_f32, 20.0];
        let o = gdn_decode_step_fp32(&mut s, 2, 2, &q, &k, &v, 0.5, 1.0);
        // Nach decay: [1, 2; 3, 4]. v_pred = [1, 2]. delta = [9, 18].
        // S_new = [10, 20; 3, 4]. o = S_new^T · [1, 0.5] = [11.5, 22.0].
        assert_eq!(s, vec![10.0, 20.0, 3.0, 4.0]);
        assert!((o[0] - 11.5).abs() < 1e-6);
        assert!((o[1] - 22.0).abs() < 1e-6);
    }

    #[test]
    fn moe_route_topk_normalizes_and_breaks_ties_by_index() {
        let mut logits = vec![0.0_f32; 16];
        logits[5] = 2.0;
        logits[2] = 2.0; // Gleichstand mit 5 -> Index 2 muss zuerst kommen
        let top = moe_route_topk(&logits, 2);
        assert_eq!(top[0].0, 2);
        assert_eq!(top[1].0, 5);
        assert!((top[0].1 + top[1].1 - 1.0).abs() < 1e-6);
        assert!((top[0].1 - 0.5).abs() < 1e-6);
    }

    #[test]
    fn swiglu_matches_analytic_value() {
        let y = swiglu_f32(&[0.0, 1.0], &[5.0, 2.0]);
        assert_eq!(y[0], 0.0);
        let expected = 2.0 / (1.0 + (-1.0_f64).exp());
        assert!((y[1] as f64 - expected).abs() < 1e-6);
    }
}
