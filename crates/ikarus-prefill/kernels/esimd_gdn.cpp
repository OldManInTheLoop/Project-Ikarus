// Native Level Zero ESIMD CK=32 Chunked DeltaNet Prep & 4-Quarter Scan for Intel Arc Pro B70 (Xe2 / bmg-g31).
// Adapted from XeStrata `gdn_chunk_esimd.cpp` for Ikarus Qwen4-35B-A3B (HK=16, HV=32, S=128, CK=32, stride=8256):
//   1. `ik_esimd_gdn_prep_ck32` (NW=4, Grid=[nch*16, 1, 1], 16 KiB SLM):
//      - Cooperative XMX FP16 DPAS Gram products (K.K^T hi/lo, Q.K^T) into SLM.
//      - Parallel 16x16 block inversion T = (I + A)^-1 (T00, T11, M10=A10*T00, T10=-T11*M10) using
//        division-free decay products from Ikarus `packed[t*8256 + 8224 + vh]`.
//      - Writes ONLY compact tp (T_hi, T_lo, P: 24 MiB @ 4K) + sc (e, f, beta: 1.5 MiB @ 4K) — 6.5x less
//        intermediate DRAM traffic than CK=16 w_buf/q_sc_buf/u_buf/k_sc_buf (168 MiB)!
//   2. `ik_esimd_gdn_scan_ck32` (NW=32 = 4 K-quarters x 8 V-cols, Grid=[32, 1, 1], ~88 KiB SLM, 256-GRF):
//      - 1,024 HW threads across 32 heads (full Xe2 occupancy, st[4] = 32 GRFs/thread, zero spills).
//      - Cooperative SLM staging of Q_hi, K_hi, K_hi^T, K_lo^T, T_hi, T_lo, P directly from `packed`.
//      - Pure XMX FP16 DPAS (hi+lo for FP32 precision) for X=K*S, QS=Q*S, D=T*(beta*(V-e*X)), O=e*QS+P*D,
//        and S = e_L*S + K^T*(f*D).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

using namespace sycl::ext::intel::esimd;
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

static constexpr int S = 128;
static constexpr int CK = 32;
static constexpr int HK = 16;
static constexpr int HV = 32;
static constexpr int STRIDE = 8256;

// Prep SLM (16 KiB)
static constexpr uint32_t O_P_KH = 0u;
static constexpr uint32_t O_P_KL = 8192u;
static constexpr uint32_t O_P_KK = 0u;
static constexpr uint32_t O_P_QK = 4096u;
static constexpr uint32_t PREP_SLM_BYTES = 16384u;

// Scan SLM (~86.4 KiB < 128 KiB B70 SLM)
static constexpr uint32_t O_SK   = 0u;
static constexpr uint32_t O_SQ   = O_SK + 8192u;
static constexpr uint32_t O_SKT  = O_SQ + 8192u;
static constexpr uint32_t O_SKTL = O_SKT + 8192u;
static constexpr uint32_t O_ST   = O_SKTL + 8192u;
static constexpr uint32_t O_STL  = O_ST + 2048u;
static constexpr uint32_t O_SP   = O_STL + 2048u;
static constexpr uint32_t O_SE   = O_SP + 2048u;
static constexpr uint32_t O_SF   = O_SE + 128u;
static constexpr uint32_t O_SB   = O_SF + 128u;
static constexpr uint32_t O_SD   = O_SK; // reuses O_SK + O_SQ (16 KiB) after barrier (2)
static constexpr uint32_t O_SX0  = O_SB + 128u;
static constexpr uint32_t O_SX1  = O_SX0 + 8u * 2048u;
static constexpr uint32_t O_SX2  = O_SX1 + 8u * 2048u;
static constexpr uint32_t SCAN_SLM_BYTES = O_SX2 + 8u * 2048u; // 88,448 B

ESIMD_INLINE SYCL_ESIMD_FUNCTION simd<float, 128> dpas_f16(
    const simd<float, 128> &acc,
    const simd<sycl::half, 256> &b,
    const simd<sycl::half, 128> &a
) {
    return xmx::dpas<8, 8, float, float, sycl::half, sycl::half,
                     xmx::dpas_argument_type::fp16, xmx::dpas_argument_type::fp16>(acc, b, a);
}

ESIMD_INLINE SYCL_ESIMD_FUNCTION void pack_vnni_hi_lo(
    const simd<float, 128> &c0, const simd<float, 128> &c1,
    simd<sycl::half, 256> &bhi, simd<sycl::half, 256> &blo
) {
    {
        simd<sycl::half, 128> h0 = c0;
        simd<sycl::half, 128> l0 = c0 - simd<float, 128>(h0);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            bhi.template select<16, 2>(s * 32 + 0) = h0.template select<16, 1>((2 * s) * 16);
            bhi.template select<16, 2>(s * 32 + 1) = h0.template select<16, 1>((2 * s + 1) * 16);
            blo.template select<16, 2>(s * 32 + 0) = l0.template select<16, 1>((2 * s) * 16);
            blo.template select<16, 2>(s * 32 + 1) = l0.template select<16, 1>((2 * s + 1) * 16);
        }
    }
    {
        simd<sycl::half, 128> h1 = c1;
        simd<sycl::half, 128> l1 = c1 - simd<float, 128>(h1);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            bhi.template select<16, 2>((4 + s) * 32 + 0) = h1.template select<16, 1>((2 * s) * 16);
            bhi.template select<16, 2>((4 + s) * 32 + 1) = h1.template select<16, 1>((2 * s + 1) * 16);
            blo.template select<16, 2>((4 + s) * 32 + 0) = l1.template select<16, 1>((2 * s) * 16);
            blo.template select<16, 2>((4 + s) * 32 + 1) = l1.template select<16, 1>((2 * s + 1) * 16);
        }
    }
}

ESIMD_INLINE SYCL_ESIMD_FUNCTION void pack_vnni_hi(
    const simd<float, 128> &c0, const simd<float, 128> &c1,
    simd<sycl::half, 256> &bhi
) {
    {
        simd<sycl::half, 128> h0 = c0;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            bhi.template select<16, 2>(s * 32 + 0) = h0.template select<16, 1>((2 * s) * 16);
            bhi.template select<16, 2>(s * 32 + 1) = h0.template select<16, 1>((2 * s + 1) * 16);
        }
    }
    {
        simd<sycl::half, 128> h1 = c1;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            bhi.template select<16, 2>((4 + s) * 32 + 0) = h1.template select<16, 1>((2 * s) * 16);
            bhi.template select<16, 2>((4 + s) * 32 + 1) = h1.template select<16, 1>((2 * s + 1) * 16);
        }
    }
}

ESIMD_INLINE SYCL_ESIMD_FUNCTION simd<uint64_t, 16> transpose_4x4_u64(simd<uint64_t, 16> x) {
    simd<uint64_t, 8> xe, xo;
    xe.template select<4, 1>(0) = x.template select<4, 1>(0);
    xe.template select<4, 1>(4) = x.template select<4, 1>(8);
    xo.template select<4, 1>(0) = x.template select<4, 1>(4);
    xo.template select<4, 1>(4) = x.template select<4, 1>(12);
    simd<uint64_t, 8> a, b;
    a.template select<4, 2>(0) = xe.template select<4, 2>(0);
    a.template select<4, 2>(1) = xo.template select<4, 2>(0);
    b.template select<4, 2>(0) = xe.template select<4, 2>(1);
    b.template select<4, 2>(1) = xo.template select<4, 2>(1);
    simd<uint64_t, 16> out;
    out.template select<2, 1>(0)  = a.template select<2, 1>(0);
    out.template select<2, 1>(2)  = a.template select<2, 1>(4);
    out.template select<2, 1>(4)  = b.template select<2, 1>(0);
    out.template select<2, 1>(6)  = b.template select<2, 1>(4);
    out.template select<2, 1>(8)  = a.template select<2, 1>(2);
    out.template select<2, 1>(10) = a.template select<2, 1>(6);
    out.template select<2, 1>(12) = b.template select<2, 1>(2);
    out.template select<2, 1>(14) = b.template select<2, 1>(6);
    return out;
}

ESIMD_INLINE SYCL_ESIMD_FUNCTION simd<uint32_t, 64> transpose_8x8_u32(simd<uint32_t, 64> u) {
    simd<uint32_t, 32> ev, od;
    #pragma unroll
    for (int rp = 0; rp < 4; ++rp) {
        ev.template select<8, 1>(rp * 8) = u.template select<8, 1>((2 * rp) * 8);
        od.template select<8, 1>(rp * 8) = u.template select<8, 1>((2 * rp + 1) * 8);
    }
    simd<uint32_t, 32> p0, p1;
    p0.template select<16, 2>(0) = ev.template select<16, 2>(0);
    p0.template select<16, 2>(1) = od.template select<16, 2>(0);
    p1.template select<16, 2>(0) = ev.template select<16, 2>(1);
    p1.template select<16, 2>(1) = od.template select<16, 2>(1);
    simd<uint64_t, 16> q0_64 = transpose_4x4_u64(p0.template bit_cast_view<uint64_t>());
    simd<uint64_t, 16> q1_64 = transpose_4x4_u64(p1.template bit_cast_view<uint64_t>());
    simd<uint32_t, 32> q0 = q0_64.template bit_cast_view<uint32_t>();
    simd<uint32_t, 32> q1 = q1_64.template bit_cast_view<uint32_t>();
    simd<uint32_t, 64> out;
    #pragma unroll
    for (int cg = 0; cg < 4; ++cg) {
        out.template select<8, 1>((2 * cg) * 8)     = q0.template select<8, 1>(cg * 8);
        out.template select<8, 1>((2 * cg + 1) * 8) = q1.template select<8, 1>(cg * 8);
    }
    return out;
}

ESIMD_INLINE SYCL_ESIMD_FUNCTION simd<sycl::half, 256> pack_vnni_trans(
    simd<sycl::half, 128> m0, simd<sycl::half, 128> m1
) {
    simd<uint32_t, 64> t0 = transpose_8x8_u32(m0.template bit_cast_view<uint32_t>());
    simd<uint32_t, 64> t1 = transpose_8x8_u32(m1.template bit_cast_view<uint32_t>());
    simd<uint32_t, 128> bu;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        bu.template select<8, 1>(s * 16 + 0) = t0.template select<8, 1>(s * 8);
        bu.template select<8, 1>(s * 16 + 8) = t1.template select<8, 1>(s * 8);
    }
    return bu.template bit_cast_view<sycl::half>();
}

ESIMD_INLINE SYCL_ESIMD_FUNCTION void transpose_16x16_f16(
    simd<sycl::half, 128> m0, simd<sycl::half, 128> m1,
    simd<sycl::half, 128> &out_top, simd<sycl::half, 128> &out_bot
) {
    simd<uint32_t, 64> t0 = transpose_8x8_u32(m0.template bit_cast_view<uint32_t>());
    simd<uint32_t, 64> t1 = transpose_8x8_u32(m1.template bit_cast_view<uint32_t>());
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        simd<uint32_t, 16> pu;
        pu.template select<8, 1>(0) = t0.template select<8, 1>(s * 8);
        pu.template select<8, 1>(8) = t1.template select<8, 1>(s * 8);
        simd<sycl::half, 32> ph = pu.template bit_cast_view<sycl::half>();
        out_top.template select<16, 1>((2 * s) * 16)     = ph.template select<16, 2>(0);
        out_top.template select<16, 1>((2 * s + 1) * 16) = ph.template select<16, 2>(1);
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        simd<uint32_t, 16> pu;
        pu.template select<8, 1>(0) = t0.template select<8, 1>((4 + s) * 8);
        pu.template select<8, 1>(8) = t1.template select<8, 1>((4 + s) * 8);
        simd<sycl::half, 32> ph = pu.template bit_cast_view<sycl::half>();
        out_bot.template select<16, 1>((2 * s) * 16)     = ph.template select<16, 2>(0);
        out_bot.template select<16, 1>((2 * s + 1) * 16) = ph.template select<16, 2>(1);
    }
}

// ============================================================================
// 1. CK=32 Prep Kernel: Grid [nch * 16, 1, 1], Local [4, 1, 1]
// ============================================================================
struct ik_esimd_gdn_prep_ck32 {
    const float *packed; // [rows, 8256]
    sycl::half *tp;      // [nch, 32, 3, 32, 32] half (T_hi, T_lo, P)
    float *sc;           // [nch, 32, 3, 32] float (ev, fv, bv)
    uint32_t rows;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<PREP_SLM_BYTES>();
        const int wg  = (int)it.get_group(0);
        const int tid = (int)it.get_local_id(0);
        const int ch  = wg / HK;
        const int qh  = wg % HK;
        const uint32_t tb = (uint32_t)ch * CK;
        if (tb >= rows) return;

        // Phase 1: Stage K_hi, K_lo for 32 tokens into SLM
        for (int kblk = 0; kblk < 8; ++kblk) {
            const int r0 = kblk * 16;
            simd<float, 16> vfk[8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const uint32_t tok = tb + (uint32_t)tid * 8 + u;
                const uint32_t safe = (tok < rows) ? tok : (rows - 1);
                vfk[u] = block_load<float, 16>(packed + (size_t)safe * STRIDE + 2048 + qh * S + r0);
            }
            simd<sycl::half, 128> kh, kl;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                simd<float, 16> z(0.0f);
                z.merge(vfk[u], simd_mask<16>((tb + (uint32_t)tid * 8 + u < rows) ? 1 : 0));
                const simd<sycl::half, 16> hk = z;
                kh.template select<16, 1>(u * 16) = hk;
                kl.template select<16, 1>(u * 16) = simd<sycl::half, 16>(z - simd<float, 16>(hk));
            }
            const uint32_t off = (uint32_t)(tid * 8 + kblk) * 256u;
            slm_block_store<sycl::half, 128>(O_P_KH + off, kh);
            slm_block_store<sycl::half, 128>(O_P_KL + off, kl);
        }
        barrier();

        // Accumulate 8-row strip of KK = K*K^T and QK = Q*K^T via XMX DPAS
        simd<float, 128> kk0(0.0f), qk0(0.0f), kk1(0.0f), qk1(0.0f);
        for (int kblk = 0; kblk < 8; ++kblk) {
            const int r0 = kblk * 16;
            simd<float, 16> vfq[8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const uint32_t tok = tb + (uint32_t)tid * 8 + u;
                const uint32_t safe = (tok < rows) ? tok : (rows - 1);
                vfq[u] = block_load<float, 16>(packed + (size_t)safe * STRIDE + qh * S + r0);
            }
            simd<sycl::half, 128> qhf;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                simd<float, 16> z(0.0f);
                z.merge(vfq[u], simd_mask<16>((tb + (uint32_t)tid * 8 + u < rows) ? 1 : 0));
                qhf.template select<16, 1>(u * 16) = simd<sycl::half, 16>(z);
            }
            const simd<sycl::half, 128> kh_my = slm_block_load<sycl::half, 128>(O_P_KH + (uint32_t)(tid * 8 + kblk) * 256u);
            const simd<sycl::half, 128> kl_my = slm_block_load<sycl::half, 128>(O_P_KL + (uint32_t)(tid * 8 + kblk) * 256u);
            {
                const simd<sycl::half, 128> kh0 = slm_block_load<sycl::half, 128>(O_P_KH + (uint32_t)(0 * 8 + kblk) * 256u);
                const simd<sycl::half, 128> kh1 = slm_block_load<sycl::half, 128>(O_P_KH + (uint32_t)(1 * 8 + kblk) * 256u);
                const simd<sycl::half, 256> bkh0 = pack_vnni_trans(kh0, kh1);
                kk0 = dpas_f16(kk0, bkh0, kh_my);
                kk0 = dpas_f16(kk0, bkh0, kl_my);
                qk0 = dpas_f16(qk0, bkh0, qhf);
            }
            {
                const simd<sycl::half, 128> kl0 = slm_block_load<sycl::half, 128>(O_P_KL + (uint32_t)(0 * 8 + kblk) * 256u);
                const simd<sycl::half, 128> kl1 = slm_block_load<sycl::half, 128>(O_P_KL + (uint32_t)(1 * 8 + kblk) * 256u);
                const simd<sycl::half, 256> bkl0 = pack_vnni_trans(kl0, kl1);
                kk0 = dpas_f16(kk0, bkl0, kh_my);
            }
            if (tid >= 2) {
                {
                    const simd<sycl::half, 128> kh2 = slm_block_load<sycl::half, 128>(O_P_KH + (uint32_t)(2 * 8 + kblk) * 256u);
                    const simd<sycl::half, 128> kh3 = slm_block_load<sycl::half, 128>(O_P_KH + (uint32_t)(3 * 8 + kblk) * 256u);
                    const simd<sycl::half, 256> bkh1 = pack_vnni_trans(kh2, kh3);
                    kk1 = dpas_f16(kk1, bkh1, kh_my);
                    kk1 = dpas_f16(kk1, bkh1, kl_my);
                    qk1 = dpas_f16(qk1, bkh1, qhf);
                }
                {
                    const simd<sycl::half, 128> kl2 = slm_block_load<sycl::half, 128>(O_P_KL + (uint32_t)(2 * 8 + kblk) * 256u);
                    const simd<sycl::half, 128> kl3 = slm_block_load<sycl::half, 128>(O_P_KL + (uint32_t)(3 * 8 + kblk) * 256u);
                    const simd<sycl::half, 256> bkl1 = pack_vnni_trans(kl2, kl3);
                    kk1 = dpas_f16(kk1, bkl1, kh_my);
                }
            }
        }
        barrier();

        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint32_t row_off = (uint32_t)(tid * 8 + u) * 128u;
            slm_block_store<float, 16>(O_P_KK + row_off, kk0.template select<16, 1>(u * 16));
            slm_block_store<float, 16>(O_P_QK + row_off, qk0.template select<16, 1>(u * 16));
            if (tid >= 2) {
                slm_block_store<float, 16>(O_P_KK + row_off + 64u, kk1.template select<16, 1>(u * 16));
                slm_block_store<float, 16>(O_P_QK + row_off + 64u, qk1.template select<16, 1>(u * 16));
            }
        }
        barrier();

        // Phase 2: 2 threads per value head (vi = 0, 1 -> vh = qh + vi * 16)
        const int vi      = tid & 1;
        const int partner = tid >> 1;
        const int vh      = qh + vi * HK;
        const uint32_t s_base = 8192u + (uint32_t)vi * 4096u;
        const uint32_t s_t00  = s_base;
        const uint32_t s_t11  = s_base + 1024u;
        const uint32_t s_m10  = s_base + 2048u;

        // Load decay & beta for all 32 tokens, compute division-free prefix/suffix products
        simd<float, 32> dv(1.0f), bv(0.0f), ev(0.0f), fv(0.0f);
        float p_pre = 1.0f;
        for (int t = 0; t < CK; ++t) {
            const uint32_t tok = tb + (uint32_t)t;
            if (tok < rows) {
                dv[t] = packed[(size_t)tok * STRIDE + 8224 + vh];
                bv[t] = packed[(size_t)tok * STRIDE + 8192 + vh];
            } else {
                dv[t] = 1.0f;
                bv[t] = 0.0f;
            }
            p_pre *= dv[t];
            ev[t] = p_pre;
        }
        float p_suf = 1.0f;
        for (int t = CK - 1; t >= 0; --t) {
            fv[t] = p_suf;
            p_suf *= dv[t];
        }
        if (partner == 0) {
            float *s_dst = sc + ((size_t)ch * HV + (size_t)vh) * (size_t{3} * CK);
            block_store<float, 32>(s_dst, ev);
            block_store<float, 32>(s_dst + CK, fv);
            block_store<float, 32>(s_dst + size_t{2} * CK, bv);
        }

        sycl::half *tv    = tp + ((size_t)ch * HV + (size_t)vh) * (size_t{3} * CK * CK);
        sycl::half *tlo_v = tv + (size_t)CK * CK;
        sycl::half *pv    = tv + size_t{2} * CK * CK;
        const simd<int, 16> cidx(0, 1);
        const simd<sycl::half, 16> z16(0);

        if (partner == 0) {
            simd<float, 16> t00[16];
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                const uint32_t roff = (uint32_t)r * 128u;
                const simd<float, 16> kk_r = slm_block_load<float, 16>(O_P_KK + roff);
                const simd<float, 16> qk_r = slm_block_load<float, 16>(O_P_QK + roff);
                simd<float, 16> egt(0.0f);
                float prod = 1.0f;
                egt[r] = 1.0f;
                for (int j = r - 1; j >= 0; --j) {
                    prod *= dv[j + 1];
                    egt[j] = prod;
                }
                simd<float, 16> p_r = egt * qk_r;
                p_r.merge(simd<float, 16>(0.0f), cidx > r);
                block_store<sycl::half, 16>(pv + (size_t)r * CK, simd<sycl::half, 16>(p_r));
                block_store<sycl::half, 16>(pv + (size_t)r * CK + 16, z16);

                simd<float, 16> a_r = simd<float, 16>(bv[r]) * egt * kk_r;
                a_r.merge(simd<float, 16>(0.0f), cidx >= r);
                simd<float, 16> tr(0.0f);
                tr[r] = 1.0f;
                #pragma unroll
                for (int k = 0; k < r; ++k) tr -= simd<float, 16>(a_r[k]) * t00[k];
                t00[r] = tr;
                slm_block_store<float, 16>(s_t00 + (uint32_t)r * 64u, tr);

                const simd<sycl::half, 16> thi = tr;
                const simd<sycl::half, 16> tlo = tr - simd<float, 16>(thi);
                block_store<sycl::half, 16>(tv + (size_t)r * CK, thi);
                block_store<sycl::half, 16>(tv + (size_t)r * CK + 16, z16);
                block_store<sycl::half, 16>(tlo_v + (size_t)r * CK, tlo);
                block_store<sycl::half, 16>(tlo_v + (size_t)r * CK + 16, z16);
            }
        } else {
            simd<float, 16> t11[16];
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                const int t = 16 + r;
                const uint32_t roff = (uint32_t)t * 128u + 64u;
                const simd<float, 16> kk_r = slm_block_load<float, 16>(O_P_KK + roff);
                const simd<float, 16> qk_r = slm_block_load<float, 16>(O_P_QK + roff);
                simd<float, 16> egt(0.0f);
                float prod = 1.0f;
                egt[r] = 1.0f;
                for (int j = r - 1; j >= 0; --j) {
                    prod *= dv[16 + j + 1];
                    egt[j] = prod;
                }
                simd<float, 16> p_r = egt * qk_r;
                p_r.merge(simd<float, 16>(0.0f), cidx > r);
                block_store<sycl::half, 16>(pv + (size_t)t * CK + 16, simd<sycl::half, 16>(p_r));

                simd<float, 16> a_r = simd<float, 16>(bv[t]) * egt * kk_r;
                a_r.merge(simd<float, 16>(0.0f), cidx >= r);
                simd<float, 16> tr11(0.0f);
                tr11[r] = 1.0f;
                #pragma unroll
                for (int k = 0; k < r; ++k) tr11 -= simd<float, 16>(a_r[k]) * t11[k];
                t11[r] = tr11;
                slm_block_store<float, 16>(s_t11 + (uint32_t)r * 64u, tr11);

                const simd<sycl::half, 16> thi1 = tr11;
                const simd<sycl::half, 16> tlo1 = tr11 - simd<float, 16>(thi1);
                block_store<sycl::half, 16>(tv + (size_t)t * CK + 16, thi1);
                block_store<sycl::half, 16>(tlo_v + (size_t)t * CK + 16, tlo1);
            }
        }
        barrier();

        // M10 = A10 * T00 and P[16..31, 0..15]
        {
            simd<float, 16> t00[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) t00[k] = slm_block_load<float, 16>(s_t00 + (uint32_t)k * 64u);
            const int r0 = partner * 8;
            #pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                const int r = r0 + ri;
                const int t = 16 + r;
                const uint32_t roff = (uint32_t)t * 128u;
                const simd<float, 16> kk_r = slm_block_load<float, 16>(O_P_KK + roff);
                const simd<float, 16> qk_r = slm_block_load<float, 16>(O_P_QK + roff);
                // egt[j] = prod_{m=j+1..t} dv[m] for j=0..15
                float p_hi = 1.0f;
                for (int m = 16; m <= t; ++m) p_hi *= dv[m];
                simd<float, 16> egt;
                float prod = p_hi;
                egt[15] = prod;
                for (int j = 14; j >= 0; --j) {
                    prod *= dv[j + 1];
                    egt[j] = prod;
                }
                block_store<sycl::half, 16>(pv + (size_t)t * CK, simd<sycl::half, 16>(egt * qk_r));

                const simd<float, 16> a10 = simd<float, 16>(bv[t]) * egt * kk_r;
                simd<float, 16> mr(0.0f);
                #pragma unroll
                for (int k = 0; k < 16; ++k) mr += simd<float, 16>(a10[k]) * t00[k];
                slm_block_store<float, 16>(s_m10 + (uint32_t)r * 64u, mr);
            }
        }
        barrier();

        // T10 = -T11 * M10
        {
            simd<float, 16> m10[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) m10[k] = slm_block_load<float, 16>(s_m10 + (uint32_t)k * 64u);
            if (partner == 0) {
                #pragma unroll
                for (int ri = 0; ri < 8; ++ri) {
                    const int r = ri * 2;
                    const int t = 16 + r;
                    const simd<float, 16> tr11 = slm_block_load<float, 16>(s_t11 + (uint32_t)r * 64u);
                    simd<float, 16> tr10 = -m10[r];
                    #pragma unroll
                    for (int k = 0; k < ri * 2; ++k) tr10 -= simd<float, 16>(tr11[k]) * m10[k];
                    const simd<sycl::half, 16> thi0 = tr10;
                    const simd<sycl::half, 16> tlo0 = tr10 - simd<float, 16>(thi0);
                    block_store<sycl::half, 16>(tv + (size_t)t * CK, thi0);
                    block_store<sycl::half, 16>(tlo_v + (size_t)t * CK, tlo0);
                }
            } else {
                #pragma unroll
                for (int ri = 0; ri < 8; ++ri) {
                    const int r = ri * 2 + 1;
                    const int t = 16 + r;
                    const simd<float, 16> tr11 = slm_block_load<float, 16>(s_t11 + (uint32_t)r * 64u);
                    simd<float, 16> tr10 = -m10[r];
                    #pragma unroll
                    for (int k = 0; k < ri * 2 + 1; ++k) tr10 -= simd<float, 16>(tr11[k]) * m10[k];
                    const simd<sycl::half, 16> thi0 = tr10;
                    const simd<sycl::half, 16> tlo0 = tr10 - simd<float, 16>(thi0);
                    block_store<sycl::half, 16>(tv + (size_t)t * CK, thi0);
                    block_store<sycl::half, 16>(tlo_v + (size_t)t * CK, tlo0);
                }
            }
        }
    }
};

// ============================================================================
// 2. CK=32 4-Quarter Scan Kernel: Grid [32, 1, 1], Local [32, 1, 1], 256-GRF
// ============================================================================
struct ik_esimd_gdn_scan_ck32 {
    float *state;           // [32][128][128] FP32
    const float *packed;    // [rows, 8256] FP32
    const sycl::half *tp;   // [nch, 32, 3, 32, 32] half
    const float *sc;        // [nch, 32, 3, 32] float
    float *output;          // [rows, 4096] FP32
    uint32_t rows;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<SCAN_SLM_BYTES>();
        const int tid     = (int)it.get_local_id(0);
        const int vh      = (int)it.get_group(0);
        const int qh      = vh & 15;
        const int col_idx = tid & 7;
        const int r_q     = tid >> 3;   // 0..3 (32 key rows each)
        const int r8_base = r_q * 4;
        const int kk_base = r_q * 2;
        const int c0      = col_idx * 16;
        const uint32_t col_off = (uint32_t)col_idx * 2048u;

        // Load 32 x 16 FP32 state slice (st[4] = 32 GRFs/thread)
        float *scol = state + (size_t)vh * 16384 + (size_t)c0;
        simd<float, 128> st[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int u = 0; u < 8; ++u)
                st[i].template select<16, 1>(u * 16) =
                    block_load<float, 16>(scol + (size_t)((r8_base + i) * 8 + u) * 128);
        }

        const float osc = 0x1.6a09e6p-4f; // 1 / sqrt(128)
        const int nch = (int)((rows + CK - 1) / CK);

        for (int ch = 0; ch < nch; ++ch) {
            const uint32_t tb = (uint32_t)ch * CK;
            const int n = (rows - tb < (uint32_t)CK) ? (int)(rows - tb) : CK;

            // Cooperative SLM staging: tids 0..15 stage Q_hi + T_hi/T_lo/P + sc; tids 16..31 stage K_hi + K_hi^T + K_lo^T
            if (tid < 16) {
                const int c = tid >> 3;
                const int kk = tid & 7;
                const int r_base = kk * 16;
                const uint32_t m0 = (uint32_t)(2 * c);
                simd<float, 16> vq0[8], vq1[8];
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const uint32_t tok0 = tb + (uint32_t)c * 16 + u;
                    const uint32_t safe0 = (tok0 < rows) ? tok0 : (rows - 1);
                    vq0[u] = block_load<float, 16>(packed + (size_t)safe0 * STRIDE + qh * S + r_base);
                    const uint32_t tok1 = tb + (uint32_t)c * 16 + 8 + u;
                    const uint32_t safe1 = (tok1 < rows) ? tok1 : (rows - 1);
                    vq1[u] = block_load<float, 16>(packed + (size_t)safe1 * STRIDE + qh * S + r_base);
                }
                simd<sycl::half, 128> qh0, qh1;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    simd<float, 16> z0(0.0f), z1(0.0f);
                    z0.merge(vq0[u], simd_mask<16>((tb + (uint32_t)c * 16 + u < rows) ? 1 : 0));
                    z1.merge(vq1[u], simd_mask<16>((tb + (uint32_t)c * 16 + 8 + u < rows) ? 1 : 0));
                    qh0.template select<16, 1>(u * 16) = simd<sycl::half, 16>(z0);
                    qh1.template select<16, 1>(u * 16) = simd<sycl::half, 16>(z1);
                }
                slm_block_store<sycl::half, 128>(O_SQ + (m0 * 8u + (uint32_t)kk) * 256u, qh0);
                slm_block_store<sycl::half, 128>(O_SQ + ((m0 + 1u) * 8u + (uint32_t)kk) * 256u, qh1);

                const sycl::half *tpc = tp + ((size_t)ch * HV + (size_t)vh) * (size_t{3} * CK * CK);
                auto stage_tp_tile = [&](int idx) SYCL_ESIMD_FUNCTION {
                    const int mat = idx / 6;
                    const int ti  = idx % 6;
                    const int m   = (ti < 4) ? ti : (ti - 2);
                    const int tc  = (ti < 4) ? 0 : 1;
                    const sycl::half *src_m = tpc + (size_t)mat * (size_t)(CK * CK);
                    simd<sycl::half, 128> tile;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u)
                        tile.template select<16, 1>(u * 16) =
                            block_load<sycl::half, 16>(src_m + (size_t)(m * 8 + u) * CK + (size_t)tc * 16);
                    const uint32_t dst_base = (mat == 0) ? O_ST : (mat == 1) ? O_STL : O_SP;
                    slm_block_store<sycl::half, 128>(dst_base + (uint32_t)(m * 2 + tc) * 256u, tile);
                };
                stage_tp_tile(tid);
                if (tid < 2) stage_tp_tile(16 + tid);
                if (tid == 2) {
                    const float *s_src = sc + ((size_t)ch * HV + (size_t)vh) * (size_t{3} * CK);
                    slm_block_store<float, 32>(O_SE, block_load<float, 32>(s_src));
                    slm_block_store<float, 32>(O_SF, block_load<float, 32>(s_src + CK));
                    slm_block_store<float, 32>(O_SB, block_load<float, 32>(s_src + size_t{2} * CK));
                }
            } else {
                const int p = tid - 16;
                const int c = p >> 3;
                const int kk = p & 7;
                const int r_base = kk * 16;
                const uint32_t m0 = (uint32_t)(2 * c);
                simd<float, 16> vk0[8], vk1[8];
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const uint32_t tok0 = tb + (uint32_t)c * 16 + u;
                    const uint32_t safe0 = (tok0 < rows) ? tok0 : (rows - 1);
                    vk0[u] = block_load<float, 16>(packed + (size_t)safe0 * STRIDE + 2048 + qh * S + r_base);
                    const uint32_t tok1 = tb + (uint32_t)c * 16 + 8 + u;
                    const uint32_t safe1 = (tok1 < rows) ? tok1 : (rows - 1);
                    vk1[u] = block_load<float, 16>(packed + (size_t)safe1 * STRIDE + 2048 + qh * S + r_base);
                }
                simd<sycl::half, 128> kh0, kh1, kl0, kl1;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    simd<float, 16> z0(0.0f), z1(0.0f);
                    z0.merge(vk0[u], simd_mask<16>((tb + (uint32_t)c * 16 + u < rows) ? 1 : 0));
                    z1.merge(vk1[u], simd_mask<16>((tb + (uint32_t)c * 16 + 8 + u < rows) ? 1 : 0));
                    const simd<sycl::half, 16> hk0 = z0;
                    const simd<sycl::half, 16> hk1 = z1;
                    kh0.template select<16, 1>(u * 16) = hk0;
                    kl0.template select<16, 1>(u * 16) = simd<sycl::half, 16>(z0 - simd<float, 16>(hk0));
                    kh1.template select<16, 1>(u * 16) = hk1;
                    kl1.template select<16, 1>(u * 16) = simd<sycl::half, 16>(z1 - simd<float, 16>(hk1));
                }
                slm_block_store<sycl::half, 128>(O_SK + (m0 * 8u + (uint32_t)kk) * 256u, kh0);
                slm_block_store<sycl::half, 128>(O_SK + ((m0 + 1u) * 8u + (uint32_t)kk) * 256u, kh1);
                const uint32_t r8_0 = (uint32_t)(kk * 2);
                simd<sycl::half, 128> kt_top, kt_bot;
                transpose_16x16_f16(kh0, kh1, kt_top, kt_bot);
                slm_block_store<sycl::half, 128>(O_SKT  + (r8_0 * 2u + (uint32_t)c) * 256u, kt_top);
                slm_block_store<sycl::half, 128>(O_SKT  + ((r8_0 + 1u) * 2u + (uint32_t)c) * 256u, kt_bot);
                transpose_16x16_f16(kl0, kl1, kt_top, kt_bot);
                slm_block_store<sycl::half, 128>(O_SKTL + (r8_0 * 2u + (uint32_t)c) * 256u, kt_top);
                slm_block_store<sycl::half, 128>(O_SKTL + ((r8_0 + 1u) * 2u + (uint32_t)c) * 256u, kt_bot);
            }
            barrier(); // (1)

            simd<float, 32> ev = slm_block_load<float, 32>(O_SE);
            const simd<float, 32> fv = slm_block_load<float, 32>(O_SF);
            const simd<float, 32> bv = slm_block_load<float, 32>(O_SB);

            // (a) Quarter-slice X = K*S and QS = Q*S
            simd<float, 128> xv[4], qsv[4];
            #pragma unroll
            for (int m = 0; m < 4; ++m) { xv[m] = 0.0f; qsv[m] = 0.0f; }
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int kk = kk_base + k;
                simd<sycl::half, 256> bhi, blo;
                pack_vnni_hi_lo(st[k * 2], st[k * 2 + 1], bhi, blo);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const simd<sycl::half, 128> ak = slm_block_load<sycl::half, 128>(O_SK + (uint32_t)(m * 8 + kk) * 256u);
                    const simd<sycl::half, 128> aq = slm_block_load<sycl::half, 128>(O_SQ + (uint32_t)(m * 8 + kk) * 256u);
                    xv[m]  = dpas_f16(xv[m],  bhi, ak);
                    qsv[m] = dpas_f16(qsv[m], bhi, aq);
                    xv[m]  = dpas_f16(xv[m],  blo, ak);
                }
            }
            if (r_q == 0) {
                #pragma unroll
                for (int m = 2; m < 4; ++m) slm_block_store<float, 128>(O_SX2 + col_off + (uint32_t)m * 512u, xv[m]);
            } else if (r_q == 1) {
                #pragma unroll
                for (int m = 0; m < 4; ++m) slm_block_store<float, 128>(O_SX0 + col_off + (uint32_t)m * 512u, xv[m]);
            } else if (r_q == 2) {
                #pragma unroll
                for (int m = 0; m < 4; ++m) slm_block_store<float, 128>(O_SX1 + col_off + (uint32_t)m * 512u, xv[m]);
            } else {
                #pragma unroll
                for (int m = 0; m < 2; ++m) slm_block_store<float, 128>(O_SX2 + col_off + (uint32_t)m * 512u, xv[m]);
            }
            barrier(); // (2)

            const float el = ev[CK - 1];
            simd<float, 128> dv[4];
            if (r_q == 0) {
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    xv[m] += slm_block_load<float, 128>(O_SX0 + col_off + (uint32_t)m * 512u)
                           + slm_block_load<float, 128>(O_SX1 + col_off + (uint32_t)m * 512u)
                           + slm_block_load<float, 128>(O_SX2 + col_off + (uint32_t)m * 512u);
                }
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    simd<float, 16> vrow[8];
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const uint32_t tok = (uint32_t)(m * 8 + u);
                        const uint32_t gtok = (tb + tok < rows) ? (tb + tok) : (rows - 1);
                        vrow[u] = block_load<float, 16>(packed + (size_t)gtok * STRIDE + 4096 + vh * S + c0);
                    }
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int tok = m * 8 + u;
                        simd<float, 16> vv(0.0f);
                        vv.merge(vrow[u], simd_mask<16>((tok < n) ? 1 : 0));
                        const simd<float, 16> xr = xv[m].template select<16, 1>(u * 16);
                        xv[m].template select<16, 1>(u * 16) = simd<float, 16>(bv[tok]) * (vv - simd<float, 16>(ev[tok]) * xr);
                    }
                }
                simd<sycl::half, 256> yhi, ylo;
                pack_vnni_hi_lo(xv[0], xv[1], yhi, ylo);
                {
                    simd<sycl::half, 128> a[4];
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) { dv[m] = 0.0f; a[m] = slm_block_load<sycl::half, 128>(O_ST + (uint32_t)(m * 2) * 256u); }
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) dv[m] = dpas_f16(dv[m], yhi, a[m]);
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) dv[m] = dpas_f16(dv[m], ylo, a[m]);
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) a[m] = slm_block_load<sycl::half, 128>(O_STL + (uint32_t)(m * 2) * 256u);
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) dv[m] = dpas_f16(dv[m], yhi, a[m]);
                }
                #pragma unroll
                for (int m = 0; m < 4; ++m) slm_block_store<float, 128>(O_SD + col_off + (uint32_t)m * 512u, dv[m]);
            } else if (r_q == 3) {
                #pragma unroll
                for (int m = 2; m < 4; ++m) {
                    xv[m] += slm_block_load<float, 128>(O_SX0 + col_off + (uint32_t)m * 512u)
                           + slm_block_load<float, 128>(O_SX1 + col_off + (uint32_t)m * 512u)
                           + slm_block_load<float, 128>(O_SX2 + col_off + (uint32_t)m * 512u);
                }
                #pragma unroll
                for (int m = 2; m < 4; ++m) {
                    simd<float, 16> vrow[8];
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const uint32_t tok = (uint32_t)(m * 8 + u);
                        const uint32_t gtok = (tb + tok < rows) ? (tb + tok) : (rows - 1);
                        vrow[u] = block_load<float, 16>(packed + (size_t)gtok * STRIDE + 4096 + vh * S + c0);
                    }
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int tok = m * 8 + u;
                        simd<float, 16> vv(0.0f);
                        vv.merge(vrow[u], simd_mask<16>((tok < n) ? 1 : 0));
                        const simd<float, 16> xr = xv[m].template select<16, 1>(u * 16);
                        xv[m].template select<16, 1>(u * 16) = simd<float, 16>(bv[tok]) * (vv - simd<float, 16>(ev[tok]) * xr);
                    }
                }
                simd<sycl::half, 256> yhi, ylo;
                pack_vnni_hi_lo(xv[2], xv[3], yhi, ylo);
                {
                    dv[2] = 0.0f; dv[3] = 0.0f;
                    const simd<sycl::half, 128> a2 = slm_block_load<sycl::half, 128>(O_ST + 5u * 256u);
                    const simd<sycl::half, 128> a3 = slm_block_load<sycl::half, 128>(O_ST + 7u * 256u);
                    dv[2] = dpas_f16(dv[2], yhi, a2); dv[3] = dpas_f16(dv[3], yhi, a3);
                    dv[2] = dpas_f16(dv[2], ylo, a2); dv[3] = dpas_f16(dv[3], ylo, a3);
                    const simd<sycl::half, 128> l2 = slm_block_load<sycl::half, 128>(O_STL + 5u * 256u);
                    const simd<sycl::half, 128> l3 = slm_block_load<sycl::half, 128>(O_STL + 7u * 256u);
                    dv[2] = dpas_f16(dv[2], yhi, l2); dv[3] = dpas_f16(dv[3], yhi, l3);
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) st[i] *= el;
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) st[i] *= el;
            }
            barrier(); // (3)

            simd<float, 128> ov_mine;
            if (r_q == 0) {
                ov_mine = qsv[0];
                slm_block_store<float, 128>(O_SX0 + col_off + 1u * 512u, qsv[1]);
                slm_block_store<float, 128>(O_SX0 + col_off + 2u * 512u, qsv[2]);
                slm_block_store<float, 128>(O_SX0 + col_off + 3u * 512u, qsv[3]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) st[i] *= el;
            } else if (r_q == 1) {
                ov_mine = qsv[1];
                slm_block_store<float, 128>(O_SX0 + col_off + 0u * 512u, qsv[0]);
                slm_block_store<float, 128>(O_SX1 + col_off + 2u * 512u, qsv[2]);
                slm_block_store<float, 128>(O_SX1 + col_off + 3u * 512u, qsv[3]);
            } else if (r_q == 2) {
                ov_mine = qsv[2];
                slm_block_store<float, 128>(O_SX1 + col_off + 0u * 512u, qsv[0]);
                slm_block_store<float, 128>(O_SX1 + col_off + 1u * 512u, qsv[1]);
                slm_block_store<float, 128>(O_SX2 + col_off + 3u * 512u, qsv[3]);
            } else {
                ov_mine = qsv[3];
                slm_block_store<float, 128>(O_SX2 + col_off + 0u * 512u, qsv[0]);
                slm_block_store<float, 128>(O_SX2 + col_off + 1u * 512u, qsv[1]);
                slm_block_store<float, 128>(O_SX2 + col_off + 2u * 512u, qsv[2]);
                dv[2] += slm_block_load<float, 128>(O_SD + col_off + 2u * 512u);
                dv[3] += slm_block_load<float, 128>(O_SD + col_off + 3u * 512u);
                slm_block_store<float, 128>(O_SD + col_off + 2u * 512u, dv[2]);
                slm_block_store<float, 128>(O_SD + col_off + 3u * 512u, dv[3]);
            }
            barrier(); // (4)

            // Output O[r_q] = (e * QS + P * D) * 1/sqrt(128)
            {
                const uint32_t m_off = (uint32_t)r_q * 512u;
                ov_mine += slm_block_load<float, 128>(O_SX0 + col_off + m_off)
                         + slm_block_load<float, 128>(O_SX1 + col_off + m_off)
                         + slm_block_load<float, 128>(O_SX2 + col_off + m_off);
                if (r_q == 0) {
                    dv[2] = slm_block_load<float, 128>(O_SD + col_off + 2u * 512u);
                    dv[3] = slm_block_load<float, 128>(O_SD + col_off + 3u * 512u);
                } else if (r_q == 3) {
                    dv[0] = slm_block_load<float, 128>(O_SD + col_off + 0u * 512u);
                    dv[1] = slm_block_load<float, 128>(O_SD + col_off + 1u * 512u);
                } else {
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) dv[m] = slm_block_load<float, 128>(O_SD + col_off + (uint32_t)m * 512u);
                }

                simd<float, 8> ev_mine;
                if (r_q == 0) ev_mine = ev.template select<8, 1>(0);
                else if (r_q == 1) ev_mine = ev.template select<8, 1>(8);
                else if (r_q == 2) ev_mine = ev.template select<8, 1>(16);
                else ev_mine = ev.template select<8, 1>(24);
                #pragma unroll
                for (int u = 0; u < 8; ++u) ov_mine.template select<16, 1>(u * 16) *= simd<float, 16>(ev_mine[u]);

                simd<sycl::half, 256> bd;
                pack_vnni_hi(dv[0], dv[1], bd);
                ov_mine = dpas_f16(ov_mine, bd, slm_block_load<sycl::half, 128>(O_SP + (uint32_t)(r_q * 2) * 256u));
                if (r_q >= 2) {
                    pack_vnni_hi(dv[2], dv[3], bd);
                    ov_mine = dpas_f16(ov_mine, bd, slm_block_load<sycl::half, 128>(O_SP + (uint32_t)(r_q * 2 + 1) * 256u));
                }
                ov_mine *= osc;

                const int t_begin = r_q * 8;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int tok = t_begin + u;
                    if (tok < n) {
                        block_store<float, 16>(output + (size_t)(tb + (uint32_t)tok) * 4096 + (size_t)vh * S + c0,
                                               ov_mine.template select<16, 1>(u * 16));
                    }
                }
            }

            // State update: S = el * S + K^T * (f * D)
            {
                #pragma unroll
                for (int m = 0; m < 4; ++m)
                    #pragma unroll
                    for (int u = 0; u < 8; ++u)
                        dv[m].template select<16, 1>(u * 16) *= simd<float, 16>(fv[m * 8 + u]);

                simd<sycl::half, 256> fdhi, fdlo;
                pack_vnni_hi_lo(dv[0], dv[1], fdhi, fdlo);
                #pragma unroll
                for (int ib = 0; ib < 4; ib += 2) {
                    const uint32_t r0 = (uint32_t)(r8_base + ib);
                    const uint32_t r1 = r0 + 1u;
                    const simd<sycl::half, 128> ak0 = slm_block_load<sycl::half, 128>(O_SKT  + (r0 * 2u) * 256u);
                    const simd<sycl::half, 128> ak1 = slm_block_load<sycl::half, 128>(O_SKT  + (r1 * 2u) * 256u);
                    st[ib]     = dpas_f16(st[ib],     fdhi, ak0);
                    st[ib + 1] = dpas_f16(st[ib + 1], fdhi, ak1);
                    st[ib]     = dpas_f16(st[ib],     fdlo, ak0);
                    st[ib + 1] = dpas_f16(st[ib + 1], fdlo, ak1);
                    const simd<sycl::half, 128> al0 = slm_block_load<sycl::half, 128>(O_SKTL + (r0 * 2u) * 256u);
                    const simd<sycl::half, 128> al1 = slm_block_load<sycl::half, 128>(O_SKTL + (r1 * 2u) * 256u);
                    st[ib]     = dpas_f16(st[ib],     fdhi, al0);
                    st[ib + 1] = dpas_f16(st[ib + 1], fdhi, al1);
                }
                pack_vnni_hi_lo(dv[2], dv[3], fdhi, fdlo);
                #pragma unroll
                for (int ib = 0; ib < 4; ib += 2) {
                    const uint32_t r0 = (uint32_t)(r8_base + ib);
                    const uint32_t r1 = r0 + 1u;
                    const simd<sycl::half, 128> ak0 = slm_block_load<sycl::half, 128>(O_SKT  + (r0 * 2u + 1u) * 256u);
                    const simd<sycl::half, 128> ak1 = slm_block_load<sycl::half, 128>(O_SKT  + (r1 * 2u + 1u) * 256u);
                    st[ib]     = dpas_f16(st[ib],     fdhi, ak0);
                    st[ib + 1] = dpas_f16(st[ib + 1], fdhi, ak1);
                    st[ib]     = dpas_f16(st[ib],     fdlo, ak0);
                    st[ib + 1] = dpas_f16(st[ib + 1], fdlo, ak1);
                    const simd<sycl::half, 128> al0 = slm_block_load<sycl::half, 128>(O_SKTL + (r0 * 2u + 1u) * 256u);
                    const simd<sycl::half, 128> al1 = slm_block_load<sycl::half, 128>(O_SKTL + (r1 * 2u + 1u) * 256u);
                    st[ib]     = dpas_f16(st[ib],     fdhi, al0);
                    st[ib + 1] = dpas_f16(st[ib + 1], fdhi, al1);
                }
            }
            barrier(); // (5)
        }

        // Write back final 32 x 16 FP32 state slice
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int u = 0; u < 8; ++u)
                block_store<float, 16>(scol + (size_t)((r8_base + i) * 8 + u) * 128,
                                       st[i].template select<16, 1>(u * 16));
        }
    }
};

void ikarus_instantiate_esimd_gdn_kernels(sycl::queue &q) {
    sycl::nd_range<1> r4(4, 4);
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_gdn_prep_ck32>(r4, ik_esimd_gdn_prep_ck32{}); });
    sycl::nd_range<1> r32(32, 32);
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_gdn_scan_ck32>(r32, ik_esimd_gdn_scan_ck32{}); });
}
