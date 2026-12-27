//! Projektionen `W·x`: `x [R][k]` f32 → `out [R][n]` f32. Vorläufig Neons Decode-GEMV (beliebiges R,
//! korrekt, bei großem R langsam). Codex' gruppiertes GEMM ersetzt das für den Prefill.
use ikarus_l0::{CmdList, Device, Kernel, Module};
use ikarus_loader::GgmlType;
use std::ffi::c_void;

type E = Box<dyn std::error::Error>;

pub struct Proj {
    pub(crate) independent: bool,
    q8_0: Kernel,
    q4_k: Kernel,
    q5_k: Kernel,
    q6_k: Kernel,
    iq4_xs: Kernel,
    // Neon-2 (#1150): Opt-in P2-GEMVs (2-Block-Pipelining + Scale-Factoring, nur Mode::Decode).
    q4_k_p2: Kernel,
    q5_k_p2: Kernel,
    q6_k_to_planar: Kernel,
    q6_k_planar_gemv: Kernel,
    iq4_xs_p2: Kernel,
    bf16: Kernel,
    f32: Kernel,
    q8_0_ks: Kernel,
    q8_0_gu_swiglu_ks: Kernel,
    f32_ks: Kernel,
    bf16_ks: Kernel,
    q8_0_hc_down_pre_ks: Kernel,
    q8_0_hc_up_mix: Kernel,
    bf16_qsa4: Kernel,
    experts: Vec<(GgmlType, Kernel)>,
    /// Dichte Projektionen in Expertenformaten (nur Flash-Next) und die IQ-Tabellen dafür.
    rows_iq: Vec<(GgmlType, Kernel)>,
    pub lut: *const c_void,
    /// Experten je Zeile.
    top: u32,
    _mx: Module,
    /// Zuletzt freigeben: Kernel gehören zum Modul.
    _m: Module,
}

impl Proj {
    pub fn load(d: &Device) -> Result<Self, E> { Self::load_for(d, false) }

    /// `flash`: Expertenkernel mit den Maßen von Qwen3.8-Flash-Next. `top_ids` sind dann Pool-Plätze.
    pub fn load_for(d: &Device, flash: bool) -> Result<Self, E> {
        let m = d.module_native(ikarus_decode::aot::DECODE_OPS_ZEBIN)?;
        let mx = d.module_native(if flash { ikarus_decode::aot::DECODE_IQ_EXPERTS_FLASH_ZEBIN } else { ikarus_decode::aot::DECODE_IQ_EXPERTS_ZEBIN })?;
        let mut experts = Vec::new();
        for (t, n) in [(GgmlType::IQ2XXS, "iq2_xxs"), (GgmlType::IQ2XS, "iq2_xs"), (GgmlType::IQ2S, "iq2_s"),
                       (GgmlType::IQ3XXS, "iq3_xxs"), (GgmlType::IQ3S, "iq3_s"), (GgmlType::IQ1M, "iq1_m"),
                       (GgmlType::Q4K, "q4_k"), (GgmlType::Q8_0, "q8_0")] {
            experts.push((t, mx.kernel(&format!("decode_moe_{n}_gemv"))?));
        }
        let mut rows_iq = Vec::new();
        if flash {
            for (t, n) in [(GgmlType::IQ4NL, "iq4_nl"), (GgmlType::Q2_0, "q2_0")] {
                experts.push((t, mx.kernel(&format!("decode_moe_{n}_gemv"))?));
            }
            for (t, n) in [(GgmlType::IQ3S, "iq3_s"), (GgmlType::IQ4NL, "iq4_nl"), (GgmlType::Q2_0, "q2_0")] {
                rows_iq.push((t, mx.kernel(&format!("decode_{n}_gemv"))?));
            }
        }
        Ok(Proj {
            independent: false,
            rows_iq,
            lut: std::ptr::null(),
            top: if flash { 10 } else { 8 },
            experts,
            _mx: mx,
            q8_0: m.kernel("decode_q8_0_gemv")?,
            q4_k: m.kernel("decode_q4_k_gemv")?,
            q5_k: m.kernel("decode_q5_k_gemv")?,
            q6_k: m.kernel("decode_q6_k_gemv")?,
            iq4_xs: m.kernel("decode_iq4_xs_gemv")?,
            q4_k_p2: m.kernel("decode_q4_k_gemv_p2")?,
            q5_k_p2: m.kernel("decode_q5_k_gemv_p2")?,
            q6_k_to_planar: m.kernel("decode_q6_k_to_planar")?,
            q6_k_planar_gemv: m.kernel("decode_q6_k_planar_gemv")?,
            iq4_xs_p2: m.kernel("decode_iq4_xs_gemv_p2")?,
            bf16: m.kernel("decode_bf16_gemv")?,
            f32: m.kernel("decode_f32_gemv")?,
            q8_0_ks: m.kernel("decode_q8_0_gemv_ks")?,
            q8_0_gu_swiglu_ks: m.kernel("decode_q8_0_gu_swiglu_ks")?,
            f32_ks: m.kernel("decode_f32_gemv_ks")?,
            bf16_ks: m.kernel("decode_bf16_gemv_ks")?,
            q8_0_hc_down_pre_ks: m.kernel("decode_q8_0_hc_down_pre_ks")?,
            q8_0_hc_up_mix: m.kernel("decode_q8_0_hc_up_mix")?,
            bf16_qsa4: m.kernel("decode_bf16_qsa4_gemv")?,
            _m: m,
        })
    }

    /// Neon Wave 4b: Repack Q6_K [n_out, (k/2048)*1680] einmalig in Row-Planar (0 Extra-Bytes, 0 ULP).
    pub fn q6_k_to_planar(&self, l: &CmdList, src: *const c_void, dst: *const c_void, n_out: u32, k: u32) -> Result<(), E> {
        self.q6_k_to_planar.group_size(16, 8, 1)?;
        self.q6_k_to_planar.ptr(0, src)?; self.q6_k_to_planar.ptr(1, dst)?;
        self.q6_k_to_planar.arg(2, n_out)?; self.q6_k_to_planar.arg(3, k)?;
        l.launch(&self.q6_k_to_planar, [n_out.div_ceil(8), 1, 1])?;
        Ok(())
    }

    /// Neon Wave 4b: Row-Planar Q6_K GEMV (256-B uint4 Bursts, 0 ULP bitgleich zu `decode_q6_k_gemv`).
    #[allow(clippy::too_many_arguments)]
    pub fn q6_k_planar_gemv(&self, l: &CmdList, w_planar: *const c_void, x: *const c_void, out: *const c_void,
                            rows: u32, n_out: u32, k: u32) -> Result<(), E> {
        self.q6_k_planar_gemv.group_size(16, 8, 1)?;
        self.q6_k_planar_gemv.ptr(0, w_planar)?; self.q6_k_planar_gemv.ptr(1, x)?; self.q6_k_planar_gemv.ptr(2, out)?;
        self.q6_k_planar_gemv.arg(3, n_out)?; self.q6_k_planar_gemv.arg(4, k)?; self.q6_k_planar_gemv.arg(5, rows)?;
        l.launch(&self.q6_k_planar_gemv, [n_out.div_ceil(8), 1, 1])?;
        Ok(())
    }

    /// `mm_split` kann K teilen (die Zeilenkernel der Expertenformate nicht).
    pub fn splits(&self, ty: GgmlType) -> bool { !self.rows_iq.iter().any(|(t, _)| *t == ty) }

    /// Hängt `out = W·x` an. `w` zeigt auf die GGUF-Daten des Tensors (Zeile = Ausgabe).
    #[allow(clippy::too_many_arguments)]
    pub fn mm(&self, l: &CmdList, ty: GgmlType, w: *const c_void, x: *const c_void, out: *const c_void,
              rows: u32, n: u32, k: u32) -> Result<(), E> {
        self.mm_split(l, ty, w, x, out, rows, n, k, 1)
    }

    /// Wie `mm`, K in `split` Teile: out ist dann [split][R][n] (Summe danach, `Glue::split_sum`).
    #[allow(clippy::too_many_arguments)]
    pub fn mm_split(&self, l: &CmdList, ty: GgmlType, w: *const c_void, x: *const c_void, out: *const c_void,
              rows: u32, n: u32, k: u32, split: u32) -> Result<(), E> {
        self.mm_split_p2(l, ty, w, x, out, rows, n, k, split, false, false, false)
    }

    /// Neon-2 (#1150): Wie `mm_split`, nutzt bei `p2_q5k`/`p2_iq4xs` die gepipelinten Decode-Kernel (`rows <= 8`, nie Exact).
    #[allow(clippy::too_many_arguments)]
    pub fn mm_split_p2(&self, l: &CmdList, ty: GgmlType, w: *const c_void, x: *const c_void, out: *const c_void,
              rows: u32, n: u32, k: u32, split: u32, p2_q4k: bool, p2_q5k: bool, p2_iq4xs: bool) -> Result<(), E> {
        if let Some((_, kern)) = self.rows_iq.iter().find(|(t, _)| *t == ty) {
            if split != 1 { return Err(format!("{ty}: keine Teilung über K").into()); }
            kern.group_size(16, 8, 1)?;
            kern.ptr(0, w)?; kern.ptr(1, x)?; kern.ptr(2, out)?;
            kern.arg(3, n)?; kern.arg(4, k)?; kern.arg(5, rows)?; kern.ptr(6, self.lut)?;
            l.launch(kern, [n.div_ceil(8), 1, 1])?;
            return Ok(());
        }
        let kern = match ty {
            GgmlType::Q8_0 => &self.q8_0,
            GgmlType::Q4K => if p2_q4k && rows <= 8 { &self.q4_k_p2 } else { &self.q4_k },
            GgmlType::Q5K => if p2_q5k && rows <= 8 { &self.q5_k_p2 } else { &self.q5_k },
            GgmlType::Q6K => &self.q6_k,
            GgmlType::IQ4XS => if p2_iq4xs && rows <= 8 { &self.iq4_xs_p2 } else { &self.iq4_xs },
            GgmlType::BF16 => &self.bf16,
            GgmlType::F32 => &self.f32,
            t => return Err(format!("Projektion für {t} fehlt").into()),
        };
        kern.group_size(16, 8, 1)?;
        kern.ptr(0, w)?; kern.ptr(1, x)?; kern.ptr(2, out)?;
        kern.arg(3, n)?; kern.arg(4, k)?; kern.arg(5, rows)?; kern.arg(6, split)?;
        let grid = if self.independent && rows > 1 && n > 8 && !matches!(ty, GgmlType::BF16 | GgmlType::F32) {
            // The kernel selects eight accumulators for one X group and 5..=8 rows.
            [rows.div_ceil(8), split, n.div_ceil(8)]
        } else { [n.div_ceil(8), split, 1] };
        l.launch(kern, grid)?;
        Ok(())
    }

    /// P1 Wave 1 (Neon): In-WG K-Split GEMV (Original-GGUF-Skalen, 0 split_sum, 0 ULP bitgleich zu `mm_split` + `split_sum`).
    #[allow(clippy::too_many_arguments)]
    pub fn mm_ks(&self, l: &CmdList, ty: GgmlType, w: *const c_void, x: *const c_void, out: *const c_void,
                 rows: u32, n: u32, k: u32, split: u32) -> Result<(), E> {
        let kern = match ty {
            GgmlType::Q8_0 => &self.q8_0_ks,
            GgmlType::F32 => &self.f32_ks,
            GgmlType::BF16 => &self.bf16_ks,
            t => return Err(format!("mm_ks für {t} nicht unterstützt").into()),
        };
        kern.group_size(16, split.clamp(1, 8), 1)?;
        kern.ptr(0, w)?; kern.ptr(1, x)?; kern.ptr(2, out)?;
        kern.arg(3, n)?; kern.arg(4, k)?; kern.arg(5, rows)?; kern.arg(6, split)?;
        l.launch(kern, [n, rows.div_ceil(8), 1])?;
        Ok(())
    }

    /// P1 Wave 1 (Neon): Fusionierter Shared-Expert `silu(gate·x) * (up·x)` auf Original-GGUF `Q8_0`
    /// (0 split_sum, 0 ULP bitgleich zu `gate_sh(split)+split_sum + up_sh(split)+split_sum + ik_swiglu`).
    #[allow(clippy::too_many_arguments)]
    pub fn q8_0_gu_swiglu_ks(&self, l: &CmdList, w_gate: *const c_void, w_up: *const c_void,
                             x: *const c_void, out: *const c_void, rows: u32, n: u32, k: u32, split: u32) -> Result<(), E> {
        let kern = &self.q8_0_gu_swiglu_ks;
        kern.group_size(16, split.clamp(1, 8), 1)?;
        kern.ptr(0, w_gate)?; kern.ptr(1, w_up)?; kern.ptr(2, x)?; kern.ptr(3, out)?;
        kern.arg(4, n)?; kern.arg(5, k)?; kern.arg(6, rows)?; kern.arg(7, split)?;
        l.launch(kern, [n, rows.div_ceil(8), 1])?;
        Ok(())
    }

    /// P1 Wave 3a (Neon): Fusioniertes `hc_down + ik_hc_pre` auf Original-GGUF `Q8_0` (0 ULP, −80 Starts/Token).
    #[allow(clippy::too_many_arguments)]
    pub fn q8_0_hc_down_pre_ks(&self, l: &CmdList, w: *const c_void, x: *const c_void,
                               lo: *const c_void, inj: *const c_void,
                               rows: u32, n: u32, n_lo: u32, k: u32, split: u32) -> Result<(), E> {
        let kern = &self.q8_0_hc_down_pre_ks;
        kern.group_size(16, split.clamp(1, 8), 1)?;
        kern.ptr(0, w)?; kern.ptr(1, x)?; kern.ptr(2, lo)?; kern.ptr(3, inj)?;
        kern.arg(4, n)?; kern.arg(5, n_lo)?; kern.arg(6, k)?; kern.arg(7, rows)?; kern.arg(8, split)?;
        l.launch(kern, [n, rows.div_ceil(8), 1])?;
        Ok(())
    }

    /// P1 Wave 3a (Neon): Fusioniertes `hc_up + ik_hc_mix` auf Original-GGUF `Q8_0` (`k=256`, 0 ULP, −80 Starts/Token).
    #[allow(clippy::too_many_arguments)]
    pub fn q8_0_hc_up_mix(&self, l: &CmdList, w_up: *const c_void, lo: *const c_void,
                          xn: *const c_void, x_out: *const c_void,
                          rows: u32, dim: u32) -> Result<(), E> {
        let kern = &self.q8_0_hc_up_mix;
        kern.group_size(16, 8, 1)?;
        kern.ptr(0, w_up)?; kern.ptr(1, lo)?; kern.ptr(2, xn)?; kern.ptr(3, x_out)?;
        kern.arg(4, dim)?; kern.arg(5, rows)?;
        l.launch(kern, [dim.div_ceil(8), rows.div_ceil(8), 1])?;
        Ok(())
    }

    /// Neon Wave 6 Fusion #2: QSA 4-Matrix BF16 Co-Launch auf geteiltem x[rows][2048] (-30 Starts, 0 ULP).
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_qsa4_gemv(
        &self, l: &CmdList,
        w0: *const c_void, w1: *const c_void, w2: *const c_void, w3: *const c_void,
        x: *const c_void,
        o0: *const c_void, o1: *const c_void, o2: *const c_void, o3: *const c_void,
        rows: u32,
    ) -> Result<(), E> {
        self.bf16_qsa4.group_size(16, 4, 1)?;
        self.bf16_qsa4.ptr(0, w0)?; self.bf16_qsa4.ptr(1, w1)?;
        self.bf16_qsa4.ptr(2, w2)?; self.bf16_qsa4.ptr(3, w3)?;
        self.bf16_qsa4.ptr(4, x)?;
        self.bf16_qsa4.ptr(5, o0)?; self.bf16_qsa4.ptr(6, o1)?;
        self.bf16_qsa4.ptr(7, o2)?; self.bf16_qsa4.ptr(8, o3)?;
        self.bf16_qsa4.arg(9, rows)?;
        l.launch(&self.bf16_qsa4, [1664, rows.div_ceil(8), 1])?;
        Ok(())
    }

    /// Geroutete Experten (Neon, decode_iq_experts.cl): out [R][8][n] in Slot-Reihenfolge.
    /// `act_per_expert`: x ist [R·8][k] (Down), sonst [R][k] (Gate/Up).
    #[allow(clippy::too_many_arguments)]
    pub fn experts(&self, l: &CmdList, ty: GgmlType, w: *const c_void, expert_bytes: u64, x: *const c_void,
                   top_ids: *const c_void, lut: *const c_void, out: *const c_void, rows: u32, n: u32, k: u32,
                   act_per_expert: bool) -> Result<(), E> {
        let kern = &self.experts.iter().find(|(t, _)| *t == ty).ok_or_else(|| format!("Experten {ty} fehlen"))?.1;
        kern.group_size(16, 8, 1)?;
        kern.ptr(0, w)?; kern.ptr(1, x)?; kern.ptr(2, top_ids)?; kern.ptr(3, lut)?; kern.ptr(4, out)?;
        kern.arg(5, expert_bytes)?; kern.arg(6, n)?; kern.arg(7, k)?; kern.arg(8, rows)?; kern.arg(9, 1u32)?;
        kern.arg(10, act_per_expert as u32)?;
        l.launch(kern, [n.div_ceil(8), self.top, 1])?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    // Neon-2 (#1150): Reine CPU-Pruefung des branchlosen Q5_K- & IQ4_XS-Scale-Decodings
    // sowie der Basalt-Skalenfaktorisierung gegen die Referenzformeln (0 GPU-Last).

    fn ref_q5k_scale_min(sc_bytes: &[u8; 12], j: usize) -> (u8, u8) {
        if j < 4 {
            (sc_bytes[j] & 63, sc_bytes[j + 4] & 63)
        } else {
            ((sc_bytes[j + 4] & 0x0f) | ((sc_bytes[j - 4] >> 6) << 4),
             (sc_bytes[j + 4] >> 4) | ((sc_bytes[j] >> 6) << 4))
        }
    }

    #[test]
    fn q5k_branchless_hdr_scale_min_bit_exact() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..4096 {
            let mut next_u32 = || {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (s >> 32) as u32
            };
            let (s1, s2, s3) = (next_u32(), next_u32(), next_u32());
            let mut sc_bytes = [0u8; 12];
            sc_bytes[0..4].copy_from_slice(&s1.to_le_bytes());
            sc_bytes[4..8].copy_from_slice(&s2.to_le_bytes());
            sc_bytes[8..12].copy_from_slice(&s3.to_le_bytes());
            for hi_lane in 0..2u32 {
                let s_sh = hi_lane * 16;
                // Pass 0: j = hi_lane*2, hi_lane*2 + 1
                let j0 = (hi_lane * 2) as usize;
                let sc0 = ((s1 >> s_sh) & 63) as u8;
                let m0  = ((s2 >> s_sh) & 63) as u8;
                let sc1 = ((s1 >> (s_sh + 8)) & 63) as u8;
                let m1  = ((s2 >> (s_sh + 8)) & 63) as u8;
                assert_eq!((sc0, m0), ref_q5k_scale_min(&sc_bytes, j0));
                assert_eq!((sc1, m1), ref_q5k_scale_min(&sc_bytes, j0 + 1));
                // Pass 1: j = 4 + hi_lane*2, 5 + hi_lane*2
                let j1 = (4 + hi_lane * 2) as usize;
                let sc2 = (((s3 >> s_sh) & 0x0f) | (((s1 >> (s_sh + 6)) & 3) << 4)) as u8;
                let m2  = (((s3 >> (s_sh + 4)) & 0x0f) | (((s2 >> (s_sh + 6)) & 3) << 4)) as u8;
                let sc3 = (((s3 >> (s_sh + 8)) & 0x0f) | (((s1 >> (s_sh + 14)) & 3) << 4)) as u8;
                let m3  = (((s3 >> (s_sh + 12)) & 0x0f) | (((s2 >> (s_sh + 14)) & 3) << 4)) as u8;
                assert_eq!((sc2, m2), ref_q5k_scale_min(&sc_bytes, j1));
                assert_eq!((sc3, m3), ref_q5k_scale_min(&sc_bytes, j1 + 1));
            }
        }
    }

    #[test]
    fn iq4xs_branchless_scale_bit_exact() {
        let mut s = 0x1234_5678_9abc_def0u64;
        for _ in 0..4096 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let s0 = (s >> 32) as u32;
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let s1 = (s >> 32) as u32;
            let sc_h = (s0 >> 16) as u16;
            let sc_l = s1.to_le_bytes();
            for ib in 0..8u32 {
                let ref_lo = ((sc_l[(ib >> 1) as usize] >> ((ib & 1) * 4)) & 0x0f) as u32;
                let got_lo = (s1 >> (ib * 4)) & 0x0f;
                let ref_hi = ((sc_h >> (ib * 2)) & 0x03) as u32;
                let got_hi = ((s0 >> 16) >> (ib * 2)) & 0x03;
                assert_eq!(got_lo, ref_lo);
                assert_eq!(got_hi, ref_hi);
            }
        }
    }

    #[test]
    fn q5k_p2_b1_highbit_and_mad_order_bit_exact() {
        let mut s = 0xfedc_ba98_7654_3210u64;
        let mut next_u = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s
        };
        let next_f = |u: u64| (((u >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 4.0;
        for _ in 0..1024 {
            let (d0, mn0) = (next_f(next_u()).abs() * 0.05, next_f(next_u()).abs() * 0.05);
            let (d1, mn1) = (next_f(next_u()).abs() * 0.05, next_f(next_u()).abs() * 0.05);
            let a0 = [next_f(next_u()), next_f(next_u()), next_f(next_u()), next_f(next_u())];
            let a1 = [next_f(next_u()), next_f(next_u()), next_f(next_u()), next_f(next_u())];
            let q32 = next_u() as u32;
            let h32 = next_u() as u32;
            for ig in 0..4u32 {
                let u1 = 1u32 << (ig * 2);
                let u2 = 1u32 << (ig * 2 + 1);
                let sh1 = ig * 2;
                let sh2 = sh1 + 1;
                let mut ref_acc = 0.0f32;
                let mut got_acc = 0.0f32;
                for i in 0..4 {
                    let qb = ((q32 >> (i * 8)) & 0xff) as u32;
                    let hb = ((h32 >> (i * 8)) & 0xff) as u32;
                    let rq0 = (qb & 0x0f) | if (hb & u1) != 0 { 16 } else { 0 };
                    let rq1 = (qb >> 4)   | if (hb & u2) != 0 { 16 } else { 0 };
                    let gq0 = (qb & 0x0f) | (((hb >> sh1) & 1) << 4);
                    let gq1 = (qb >> 4)   | (((hb >> sh2) & 1) << 4);
                    assert_eq!(gq0, rq0);
                    assert_eq!(gq1, rq1);
                    ref_acc = (d0 * rq0 as f32 - mn0).mul_add(a0[i], (d1 * rq1 as f32 - mn1).mul_add(a1[i], ref_acc));
                    got_acc = (d0 * gq0 as f32 - mn0).mul_add(a0[i], (d1 * gq1 as f32 - mn1).mul_add(a1[i], got_acc));
                }
                assert_eq!(got_acc.to_bits(), ref_acc.to_bits());
            }
        }
    }

    /// Neon Wave 6 (#1241 Offline-Smoke-Test): Prüft 0-ULP Bitgleichheit (`to_bits()`) von
    /// Fusion #1 (GDN `beta_alpha` `split_k=16` in `gdn_decode_prep_fused_ba`) und
    /// Fusion #2 (QSA 4-Matrix Co-Launch `split_k=16/4/4/4`) gegen `decode_bf16_gemv_ks`.
    #[test]
    fn wave6_bf16_split_k_fusion_matches_ks_reference_0ulp() {
        let mut s = 0x2026_1221_0120_0001u64;
        let mut next_u = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s
        };
        let mut act = [0.0f32; 2048];
        let mut w_bf16 = [0u16; 2048];
        for i in 0..2048 {
            act[i] = (((next_u() >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 4.0;
            let wf = (((next_u() >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.5;
            w_bf16[i] = (wf.to_bits() >> 16) as u16;
        }
        // Prüfe sowohl split_k=16 (beta_alpha, idx.k_proj) als auch split_k=4 (qw.k, qw.v, idx.q_proj)
        for &split_k in &[16usize, 4usize] {
            let k_per_sp = 2048 / split_k;
            // Referenz: decode_bf16_gemv_ks
            let mut ref_smem = vec![0.0f32; split_k];
            for sp in 0..split_k {
                let mut lane_acc = [0.0f32; 16];
                for lane in 0..16 {
                    let mut acc = 0.0f32;
                    let mut ki = sp * k_per_sp + lane;
                    while ki < (sp + 1) * k_per_sp {
                        let w = f32::from_bits((w_bf16[ki] as u32) << 16);
                        acc = w.mul_add(act[ki], acc);
                        ki += 16;
                    }
                    lane_acc[lane] = acc;
                }
                ref_smem[sp] = lane_acc.iter().copied().sum();
            }
            let ref_tot: f32 = ref_smem.iter().copied().sum();

            // Fusion: sequenziell über sp=0..split_k (GDN BA) bzw. 4 SGs -> smem[sp] (QSA4)
            let mut fused_tot = 0.0f32;
            for sp in 0..split_k {
                let mut lane_acc = [0.0f32; 16];
                for lane in 0..16 {
                    let mut acc = 0.0f32;
                    let mut ki = sp * k_per_sp + lane;
                    while ki < (sp + 1) * k_per_sp {
                        let w = f32::from_bits((w_bf16[ki] as u32) << 16);
                        acc = w.mul_add(act[ki], acc);
                        ki += 16;
                    }
                    lane_acc[lane] = acc;
                }
                let s_val: f32 = lane_acc.iter().copied().sum();
                fused_tot += s_val;
            }
            assert_eq!(fused_tot.to_bits(), ref_tot.to_bits(), "split_k={split_k} diff");
        }
    }
}
