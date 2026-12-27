// Native Level Zero ESIMD W4A8 DPAS-B MoE Expert Kernels for Intel Arc Pro B70 (Xe2 / bmg-g31).
// Compiled AOT by `icpx -fsycl -O3 -fsycl-targets=spir64_gen -Xs "-device bmg"` into a standalone
// Level Zero zebin ELF loaded directly via `ikarus_l0::Device::module_native` (zero SYCL runtime!).
//
// Weight layout B_w4[E, N/16, K/32, 4, 16] uint32_t (4 bits/weight, 256 B per 16x32 tile):
//   q[p * 16 + n] (p = 0..3):
//     low nibbles  -> k_quad = p     (k = 4*p .. 4*p+3)
//     high nibbles -> k_quad = p + 4 (k = 4*(p+4) .. 4*(p+4)+3)
//   Mode ODD4=true  (IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS): w_i8 = 2*q - 15 in {-15,-13,...,+15}
//   Mode ODD4=false (IQ1_M, Q4_K, etc.):                      w_i8 = q - 8    in {-8,-7,...,+7}
// Scale layout B_sc[E, N/16, K/32, 16] sycl::half (1 scale per N-col per 32 K-elements).
//
// Activation layout A_i8[total_t8, K/32, 256] int8_t (8 M-rows x 32 K-elems row-major per tile),
//                   A_sc[total_t8, K/32, 8]   float  (1 scale per M-row per 32 K-elements).
//
// Gate+Up fuses SiLU(gate)*up AND online per-32 int8 quantization directly into mid_i8 + mid_sc
// (exact DPAS-A layout for Down -> zero intermediate FP32/FP16 mid buffer, zero pack_mid kernel!).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

template <bool ODD4>
ESIMD_INLINE simd<int8_t, 512> unpack_w4_vnni(simd<uint32_t, 64> packed) {
    simd<int8_t, 512> out;
    if constexpr (ODD4) {
        simd<uint32_t, 64> lo_u = (packed & 0x0F0F0F0Fu) << 1;
        simd<uint32_t, 64> hi_u = ((packed >> 4) & 0x0F0F0F0Fu) << 1;
        out.select<256, 1>(0)   = lo_u.bit_cast_view<int8_t>() - int8_t(15);
        out.select<256, 1>(256) = hi_u.bit_cast_view<int8_t>() - int8_t(15);
    } else {
        simd<uint32_t, 64> lo_u = packed & 0x0F0F0F0Fu;
        simd<uint32_t, 64> hi_u = (packed >> 4) & 0x0F0F0F0Fu;
        out.select<256, 1>(0)   = lo_u.bit_cast_view<int8_t>() - int8_t(8);
        out.select<256, 1>(256) = hi_u.bit_cast_view<int8_t>() - int8_t(8);
    }
    return out;
}

// Binary search for expert e in [0..255] owning 16-row tile `tile`.
// Prefix count of 16-row tiles before expert e is `e + (offset[e] >> 4)`.
ESIMD_INLINE uint32_t find_expert16(const uint32_t *offset, uint32_t tile) {
    uint32_t lo = 0, hi = 256;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        uint32_t mid = (lo + hi) >> 1;
        uint32_t off = offset[mid];
        uint32_t pref = mid + (off >> 4);
        if (pref <= tile) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// Quantize one 8-row x 32-col float tile (stored as two 8x16 halves `v0` and `v1`)
// into DPAS-A int8[8][32] (`mid_i8`) and per-row float[16] (`mid_sc`: [0..7]=scale, [8..15]=sum(q)).
ESIMD_INLINE void quantize_store_mid_8x32(
    simd<float, 128> v0,
    simd<float, 128> v1,
    uint32_t valid_rows,
    int8_t *dst_i8,
    float *dst_sc
) {
    simd<int8_t, 256> q_out(0);
    simd<float, 16> sc_out(0.f);
    #pragma unroll
    for (uint32_t r = 0; r < 8; ++r) {
        if (r < valid_rows) {
            simd<float, 16> r0 = v0.select<16, 1>(r * 16);
            simd<float, 16> r1 = v1.select<16, 1>(r * 16);
            simd<float, 16> am = max(abs(r0), abs(r1));
            float mx = hmax<float>(am);
            float sc = mx * (1.0f / 127.0f);
            float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
            sc_out[r] = sc;
            // Round to nearest int8 in [-127, 127]
            simd<int32_t, 16> q0 = rnde<float>(r0 * inv);
            simd<int32_t, 16> q1 = rnde<float>(r1 * inv);
            int32_t qsum = reduce<int32_t>(q0 + q1, std::plus<>{});
            sc_out[r + 8] = float(qsum);
            q_out.select<16, 1>(r * 32)      = q0;
            q_out.select<16, 1>(r * 32 + 16) = q1;
        }
    }
    block_store<int8_t, 256>(dst_i8, q_out);
    block_store<float, 16>(dst_sc, sc_out);
}

template <bool ODD4>
ESIMD_INLINE SYCL_ESIMD_FUNCTION void rescale_u4_8x16(
    simd<float, 128> &c,
    simd<int32_t, 128> acc_i,
    simd<float, 16> sa_and_sum,
    simd<float, 16> sb
) {
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float s0 = sa_and_sum[r];
        float qsum = sa_and_sum[r + 8];
        if constexpr (ODD4) {
            // Restore a40d2f5 rounding: (2*dot - 15*qsum) * (s0 * sb) for 0-ULP parity (#1647).
            c.select<16, 1>(r * 16) += (simd<float, 16>(acc_i.select<16, 1>(r * 16)) * 2.0f - 15.0f * qsum) * (s0 * sb);
        } else {
            // Restore a40d2f5 rounding: (dot - 8*qsum) * (s0 * sb) for 0-ULP parity (#1647).
            c.select<16, 1>(r * 16) += (simd<float, 16>(acc_i.select<16, 1>(r * 16)) - 8.0f * qsum) * (s0 * sb);
        }
    }
}

// ============================================================================
// Fused Gate+Up MoE Expert W4A8 Kernel:
//   Grid: [N/32, total_16row_tiles, 1], Local: [1, 1, 1]
//   Each ESIMD thread owns 16 M-rows (2x8) x 32 N-cols (2x16) for one expert.
//   Outputs quantized mid_i8 + mid_sc directly in DPAS-A layout for Down!
// ============================================================================
template <bool ODD4>
struct esimd_exp_gu_w4a8_impl {
    const int8_t *a_i8;
    const float *a_sc;
    const uint32_t *bg_w4;
    const sycl::half *bg_sc;
    const uint32_t *bu_w4;
    const sycl::half *bu_sc;
    int8_t *mid_i8;
    float *mid_sc;
    const uint32_t *offset;
    uint32_t k;
    uint32_t n;

    ESIMD_INLINE SYCL_ESIMD_FUNCTION void operator()(sycl::nd_item<2> item) const {
        const uint32_t nx = item.get_global_id(1);   // 0..N/32-1 (SYCL dim 1 = Level Zero globalX)
        const uint32_t tile = item.get_global_id(0); // 0..total_16row_tiles-1 (SYCL dim 0 = Level Zero globalY)
        if (nx >= (n >> 5)) return;

        const uint32_t e = find_expert16(offset, tile);
        const uint32_t lo = offset[e];
        const uint32_t end = offset[e + 1];
        const uint32_t m_tile_idx = tile - e - (lo >> 4);
        const uint32_t start = lo + m_tile_idx * 16;
        if (start >= end) return;

        const uint32_t m_cnt = (end - start < 16) ? (end - start) : 16;
        const bool has_r1 = (m_cnt > 8);
        const uint32_t t8_0 = (lo >> 3) + e + m_tile_idx * 2;
        const uint32_t t8_1 = t8_0 + 1;

        const uint32_t k_tiles = k >> 5; // K / 32
        const uint32_t n_tiles = n >> 4; // N / 16
        const uint32_t nt0 = nx * 2;
        const uint32_t nt1 = nt0 + 1;

        const size_t a0_base = (size_t)t8_0 * k_tiles * 256;
        const size_t a1_base = (size_t)t8_1 * k_tiles * 256;
        const size_t asc0_base = (size_t)t8_0 * k_tiles * 16;
        const size_t asc1_base = (size_t)t8_1 * k_tiles * 16;

        const size_t bg0_base = ((size_t)e * n_tiles + nt0) * k_tiles * 64;
        const size_t bg1_base = ((size_t)e * n_tiles + nt1) * k_tiles * 64;
        const size_t bsc0_base = ((size_t)e * n_tiles + nt0) * k_tiles * 16;
        const size_t bsc1_base = ((size_t)e * n_tiles + nt1) * k_tiles * 16;

        simd<float, 128> c00(0.f), c01(0.f), c10(0.f), c11(0.f);
        simd<float, 128> u00(0.f), u01(0.f), u10(0.f), u11(0.f);

        // Neon-2: Full software-pipelined K-loop (hides 100% of Gate, Up, and A loads behind XMX DPAS + rescale).
        if (k_tiles > 0) {
            simd<int8_t, 256> a0 = block_load<int8_t, 256>(a_i8 + a0_base);
            simd<float, 16> sa0 = block_load<float, 16>(a_sc + asc0_base);
            simd<int8_t, 256> a1;
            simd<float, 16> sa1;
            if (has_r1) {
                a1 = block_load<int8_t, 256>(a_i8 + a1_base);
                sa1 = block_load<float, 16>(a_sc + asc1_base);
            }
            simd<uint32_t, 64> pg0 = block_load<uint32_t, 64>(bg_w4 + bg0_base);
            simd<uint32_t, 64> pg1 = block_load<uint32_t, 64>(bg_w4 + bg1_base);
            simd<float, 16> sbg0 = block_load<sycl::half, 16>(bg_sc + bsc0_base);
            simd<float, 16> sbg1 = block_load<sycl::half, 16>(bg_sc + bsc1_base);

            for (uint32_t kt = 0; kt < k_tiles; ++kt) {
                // Issue Up weight loads BEFORE Gate DPAS+rescale to overlap latency
                simd<uint32_t, 64> pu0 = block_load<uint32_t, 64>(bu_w4 + bg0_base + (size_t)kt * 64);
                simd<uint32_t, 64> pu1 = block_load<uint32_t, 64>(bu_w4 + bg1_base + (size_t)kt * 64);
                simd<float, 16> sbu0 = block_load<sycl::half, 16>(bu_sc + bsc0_base + (size_t)kt * 16);
                simd<float, 16> sbu1 = block_load<sycl::half, 16>(bu_sc + bsc1_base + (size_t)kt * 16);

                // Phase 1: Native Xe2 u4 x s8 DPAS for Gate
                {
                    simd<int32_t, 128> i00 = xmx::dpas<8, 8, int32_t, int32_t, uint32_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(simd<int32_t, 128>(0), pg0, a0);
                    simd<int32_t, 128> i01 = xmx::dpas<8, 8, int32_t, int32_t, uint32_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(simd<int32_t, 128>(0), pg1, a0);
                    rescale_u4_8x16<ODD4>(c00, i00, sa0, sbg0);
                    rescale_u4_8x16<ODD4>(c01, i01, sa0, sbg1);
                    if (has_r1) {
                        simd<int32_t, 128> i10 = xmx::dpas<8, 8, int32_t, int32_t, uint32_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(simd<int32_t, 128>(0), pg0, a1);
                        simd<int32_t, 128> i11 = xmx::dpas<8, 8, int32_t, int32_t, uint32_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(simd<int32_t, 128>(0), pg1, a1);
                        rescale_u4_8x16<ODD4>(c10, i10, sa1, sbg0);
                        rescale_u4_8x16<ODD4>(c11, i11, sa1, sbg1);
                    }
                }

                // Issue next-iteration Gate + A loads BEFORE Up DPAS+rescale
                const bool has_next = (kt + 1 < k_tiles);
                simd<int8_t, 256> a0_n, a1_n;
                simd<float, 16> sa0_n, sa1_n;
                if (has_next) {
                    const size_t kn = (size_t)(kt + 1);
                    pg0 = block_load<uint32_t, 64>(bg_w4 + bg0_base + kn * 64);
                    pg1 = block_load<uint32_t, 64>(bg_w4 + bg1_base + kn * 64);
                    sbg0 = block_load<sycl::half, 16>(bg_sc + bsc0_base + kn * 16);
                    sbg1 = block_load<sycl::half, 16>(bg_sc + bsc1_base + kn * 16);
                    a0_n = block_load<int8_t, 256>(a_i8 + a0_base + kn * 256);
                    sa0_n = block_load<float, 16>(a_sc + asc0_base + kn * 16);
                    if (has_r1) {
                        a1_n = block_load<int8_t, 256>(a_i8 + a1_base + kn * 256);
                        sa1_n = block_load<float, 16>(a_sc + asc1_base + kn * 16);
                    }
                }

                // Phase 2: Native Xe2 u4 x s8 DPAS for Up
                {
                    simd<int32_t, 128> j00 = xmx::dpas<8, 8, int32_t, int32_t, uint32_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(simd<int32_t, 128>(0), pu0, a0);
                    simd<int32_t, 128> j01 = xmx::dpas<8, 8, int32_t, int32_t, uint32_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(simd<int32_t, 128>(0), pu1, a0);
                    rescale_u4_8x16<ODD4>(u00, j00, sa0, sbu0);
                    rescale_u4_8x16<ODD4>(u01, j01, sa0, sbu1);
                    if (has_r1) {
                        simd<int32_t, 128> j10 = xmx::dpas<8, 8, int32_t, int32_t, uint32_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(simd<int32_t, 128>(0), pu0, a1);
                        simd<int32_t, 128> j11 = xmx::dpas<8, 8, int32_t, int32_t, uint32_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(simd<int32_t, 128>(0), pu1, a1);
                        rescale_u4_8x16<ODD4>(u10, j10, sa1, sbu0);
                        rescale_u4_8x16<ODD4>(u11, j11, sa1, sbu1);
                    }
                }

                if (has_next) {
                    a0 = a0_n; sa0 = sa0_n;
                    if (has_r1) { a1 = a1_n; sa1 = sa1_n; }
                }
            }
        }

        // SiLU(gate) * up + online per-32 int8 quantization directly into Down's DPAS-A layout!
        const uint32_t out_kt = n >> 5; // N / 32 (16 for N=512)
        c00 = c00 * (1.f / (1.f + exp(-c00))) * u00;
        c01 = c01 * (1.f / (1.f + exp(-c01))) * u01;
        quantize_store_mid_8x32(
            c00, c01,
            (m_cnt < 8) ? m_cnt : 8,
            mid_i8 + ((size_t)t8_0 * out_kt + nx) * 256,
            mid_sc + ((size_t)t8_0 * out_kt + nx) * 16
        );
        if (has_r1) {
            c10 = c10 * (1.f / (1.f + exp(-c10))) * u10;
            c11 = c11 * (1.f / (1.f + exp(-c11))) * u11;
            quantize_store_mid_8x32(
                c10, c11,
                m_cnt - 8,
                mid_i8 + ((size_t)t8_1 * out_kt + nx) * 256,
                mid_sc + ((size_t)t8_1 * out_kt + nx) * 16
            );
        }
    }
};

// ============================================================================
// Down MoE Expert W4A8 Kernel:
//   Grid: [N/32, total_16row_tiles, 1], Local: [1, 1, 1]
//   Reads mid_i8 + mid_sc (L2-resident!) and writes deterministic half [rows, 8, N]
//   at perm[start + r] (or float when OUT_F16 == false).
// ============================================================================
template <bool ODD4, bool OUT_F16>
struct esimd_exp_dn_w4a8_impl {
    const int8_t *a_i8;
    const float *a_sc;
    const uint32_t *b_w4;
    const sycl::half *b_sc;
    void *out;
    const uint32_t *offset;
    const uint32_t *perm;
    uint32_t k;
    uint32_t n;

    ESIMD_INLINE SYCL_ESIMD_FUNCTION void operator()(sycl::nd_item<2> item) const {
        const uint32_t nx = item.get_global_id(1);   // 0..N/32-1 (SYCL dim 1 = Level Zero globalX)
        const uint32_t tile = item.get_global_id(0); // 0..total_16row_tiles-1 (SYCL dim 0 = Level Zero globalY)
        if (nx >= (n >> 5)) return;

        const uint32_t e = find_expert16(offset, tile);
        const uint32_t lo = offset[e];
        const uint32_t end = offset[e + 1];
        const uint32_t m_tile_idx = tile - e - (lo >> 4);
        const uint32_t start = lo + m_tile_idx * 16;
        if (start >= end) return;

        const uint32_t m_cnt = (end - start < 16) ? (end - start) : 16;
        const bool has_r1 = (m_cnt > 8);
        const uint32_t t8_0 = (lo >> 3) + e + m_tile_idx * 2;
        const uint32_t t8_1 = t8_0 + 1;

        const uint32_t k_tiles = k >> 5;
        const uint32_t n_tiles = n >> 4;
        const uint32_t nt0 = nx * 2;
        const uint32_t nt1 = nt0 + 1;

        const size_t a0_base = (size_t)t8_0 * k_tiles * 256;
        const size_t a1_base = (size_t)t8_1 * k_tiles * 256;
        const size_t asc0_base = (size_t)t8_0 * k_tiles * 16;
        const size_t asc1_base = (size_t)t8_1 * k_tiles * 16;

        const size_t b0_base = ((size_t)e * n_tiles + nt0) * k_tiles * 64;
        const size_t b1_base = ((size_t)e * n_tiles + nt1) * k_tiles * 64;
        const size_t bsc0_base = ((size_t)e * n_tiles + nt0) * k_tiles * 16;
        const size_t bsc1_base = ((size_t)e * n_tiles + nt1) * k_tiles * 16;

        simd<float, 128> c00(0.f), c01(0.f), c10(0.f), c11(0.f);

        // Neon-2: Software-pipelined Down K-loop (overlaps kt+1 weight+activation loads with kt DPAS+rescale).
        if (k_tiles > 0) {
            simd<int8_t, 256> a0 = block_load<int8_t, 256>(a_i8 + a0_base);
            simd<float, 16> sa0 = block_load<float, 16>(a_sc + asc0_base);
            simd<int8_t, 256> a1;
            simd<float, 16> sa1;
            if (has_r1) {
                a1 = block_load<int8_t, 256>(a_i8 + a1_base);
                sa1 = block_load<float, 16>(a_sc + asc1_base);
            }
            simd<uint32_t, 64> p0 = block_load<uint32_t, 64>(b_w4 + b0_base);
            simd<uint32_t, 64> p1 = block_load<uint32_t, 64>(b_w4 + b1_base);
            simd<float, 16> sb0 = block_load<sycl::half, 16>(b_sc + bsc0_base);
            simd<float, 16> sb1 = block_load<sycl::half, 16>(b_sc + bsc1_base);

            for (uint32_t kt = 0; kt < k_tiles; ++kt) {
                const bool has_next = (kt + 1 < k_tiles);
                simd<int8_t, 256> a0_n, a1_n;
                simd<float, 16> sa0_n, sa1_n;
                simd<uint32_t, 64> p0_n, p1_n;
                simd<float, 16> sb0_n, sb1_n;
                if (has_next) {
                    const size_t kn = (size_t)(kt + 1);
                    p0_n = block_load<uint32_t, 64>(b_w4 + b0_base + kn * 64);
                    p1_n = block_load<uint32_t, 64>(b_w4 + b1_base + kn * 64);
                    sb0_n = block_load<sycl::half, 16>(b_sc + bsc0_base + kn * 16);
                    sb1_n = block_load<sycl::half, 16>(b_sc + bsc1_base + kn * 16);
                    a0_n = block_load<int8_t, 256>(a_i8 + a0_base + kn * 256);
                    sa0_n = block_load<float, 16>(a_sc + asc0_base + kn * 16);
                    if (has_r1) {
                        a1_n = block_load<int8_t, 256>(a_i8 + a1_base + kn * 256);
                        sa1_n = block_load<float, 16>(a_sc + asc1_base + kn * 16);
                    }
                }

                simd<int32_t, 128> i00 = xmx::dpas<8, 8, int32_t, int32_t, uint32_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(simd<int32_t, 128>(0), p0, a0);
                simd<int32_t, 128> i01 = xmx::dpas<8, 8, int32_t, int32_t, uint32_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(simd<int32_t, 128>(0), p1, a0);
                rescale_u4_8x16<ODD4>(c00, i00, sa0, sb0);
                rescale_u4_8x16<ODD4>(c01, i01, sa0, sb1);

                if (has_r1) {
                    simd<int32_t, 128> i10 = xmx::dpas<8, 8, int32_t, int32_t, uint32_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(simd<int32_t, 128>(0), p0, a1);
                    simd<int32_t, 128> i11 = xmx::dpas<8, 8, int32_t, int32_t, uint32_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(simd<int32_t, 128>(0), p1, a1);
                    rescale_u4_8x16<ODD4>(c10, i10, sa1, sb0);
                    rescale_u4_8x16<ODD4>(c11, i11, sa1, sb1);
                }

                if (has_next) {
                    p0 = p0_n; p1 = p1_n; sb0 = sb0_n; sb1 = sb1_n;
                    a0 = a0_n; sa0 = sa0_n;
                    if (has_r1) { a1 = a1_n; sa1 = sa1_n; }
                }
            }
        }

        const uint32_t col = nx * 32;
        const uint32_t n0_rows = (m_cnt < 8) ? m_cnt : 8;
        for (uint32_t r = 0; r < n0_rows; ++r) {
            const uint32_t dst = perm[start + r];
            const size_t off = (size_t)dst * n + col;
            if constexpr (OUT_F16) {
                auto *p = reinterpret_cast<sycl::half *>(out);
                block_store<sycl::half, 16>(p + off,      c00.select<16, 1>(r * 16));
                block_store<sycl::half, 16>(p + off + 16, c01.select<16, 1>(r * 16));
            } else {
                auto *p = reinterpret_cast<float *>(out);
                block_store<float, 16>(p + off,      c00.select<16, 1>(r * 16));
                block_store<float, 16>(p + off + 16, c01.select<16, 1>(r * 16));
            }
        }
        if (has_r1) {
            const uint32_t n1_rows = m_cnt - 8;
            for (uint32_t r = 0; r < n1_rows; ++r) {
                const uint32_t dst = perm[start + 8 + r];
                const size_t off = (size_t)dst * n + col;
                if constexpr (OUT_F16) {
                    auto *p = reinterpret_cast<sycl::half *>(out);
                    block_store<sycl::half, 16>(p + off,      c10.select<16, 1>(r * 16));
                    block_store<sycl::half, 16>(p + off + 16, c11.select<16, 1>(r * 16));
                } else {
                    auto *p = reinterpret_cast<float *>(out);
                    block_store<float, 16>(p + off,      c10.select<16, 1>(r * 16));
                    block_store<float, 16>(p + off + 16, c11.select<16, 1>(r * 16));
                }
            }
        }
    }
};

// Explicit kernel entry point structs (direct fields, no inheritance -> clean 1:1 Level Zero arg_index 0..N).
#define DEF_GU_KERNEL(NAME, ODD4) \
struct NAME { \
    const int8_t *a_i8; \
    const float *a_sc; \
    const uint32_t *bg_w4; \
    const sycl::half *bg_sc; \
    const uint32_t *bu_w4; \
    const sycl::half *bu_sc; \
    int8_t *mid_i8; \
    float *mid_sc; \
    const uint32_t *offset; \
    uint32_t k; \
    uint32_t n; \
    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL { \
        esimd_exp_gu_w4a8_impl<ODD4>{a_i8, a_sc, bg_w4, bg_sc, bu_w4, bu_sc, mid_i8, mid_sc, offset, k, n}(item); \
    } \
};

#define DEF_DN_KERNEL(NAME, ODD4, OUT_F16) \
struct NAME { \
    const int8_t *a_i8; \
    const float *a_sc; \
    const uint32_t *b_w4; \
    const sycl::half *b_sc; \
    void *out; \
    const uint32_t *offset; \
    const uint32_t *perm; \
    uint32_t k; \
    uint32_t n; \
    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL { \
        esimd_exp_dn_w4a8_impl<ODD4, OUT_F16>{a_i8, a_sc, b_w4, b_sc, out, offset, perm, k, n}(item); \
    } \
};

DEF_GU_KERNEL(ik_esimd_exp_gu_odd4, true)
DEF_GU_KERNEL(ik_esimd_exp_gu_s4, false)
DEF_DN_KERNEL(ik_esimd_exp_dn_odd4_f16, true, true)
DEF_DN_KERNEL(ik_esimd_exp_dn_odd4_f32, true, false)
DEF_DN_KERNEL(ik_esimd_exp_dn_s4_f16, false, true)
DEF_DN_KERNEL(ik_esimd_exp_dn_s4_f32, false, false)

// ============================================================================
// Neon Rang 1 Teil 2: Fused Down + Weighted Atomic FP32 Combine into y[rows, 2048]
//   Eliminates `eo [rows, 8, 2048]` DRAM write+read (-78 GiB FP32 / -39 GiB FP16 @ 16K)
//   while keeping full FP32 precision via hardware Xe2 L2 FP32 atomic_fadd.
// ============================================================================
template <bool ODD4>
struct esimd_exp_dn_w4a8_atomic_impl {
    const int8_t *a_i8;
    const float *a_sc;
    const uint32_t *b_w4;
    const sycl::half *b_sc;
    float *y_out;
    const float *top_w;
    const uint32_t *offset;
    const uint32_t *perm;
    uint32_t k;
    uint32_t n;

    ESIMD_INLINE SYCL_ESIMD_FUNCTION void operator()(sycl::nd_item<2> item) const {
        const uint32_t nx = item.get_global_id(1);   // 0..N/32-1 (SYCL dim 1 = Level Zero globalX)
        const uint32_t tile = item.get_global_id(0); // 0..total_16row_tiles-1 (SYCL dim 0 = Level Zero globalY)
        if (nx >= (n >> 5)) return;

        const uint32_t e = find_expert16(offset, tile);
        const uint32_t lo = offset[e];
        const uint32_t end = offset[e + 1];
        const uint32_t m_tile_idx = tile - e - (lo >> 4);
        const uint32_t start = lo + m_tile_idx * 16;
        if (start >= end) return;

        const uint32_t m_cnt = (end - start < 16) ? (end - start) : 16;
        const bool has_r1 = (m_cnt > 8);
        const uint32_t t8_0 = (lo >> 3) + e + m_tile_idx * 2;
        const uint32_t t8_1 = t8_0 + 1;

        const uint32_t k_tiles = k >> 5;
        const uint32_t n_tiles = n >> 4;
        const uint32_t nt0 = nx * 2;
        const uint32_t nt1 = nt0 + 1;

        const size_t a0_base = (size_t)t8_0 * k_tiles * 256;
        const size_t a1_base = (size_t)t8_1 * k_tiles * 256;
        const size_t asc0_base = (size_t)t8_0 * k_tiles * 16;
        const size_t asc1_base = (size_t)t8_1 * k_tiles * 16;

        const size_t b0_base = ((size_t)e * n_tiles + nt0) * k_tiles * 64;
        const size_t b1_base = ((size_t)e * n_tiles + nt1) * k_tiles * 64;
        const size_t bsc0_base = ((size_t)e * n_tiles + nt0) * k_tiles * 16;
        const size_t bsc1_base = ((size_t)e * n_tiles + nt1) * k_tiles * 16;

        simd<float, 128> c00(0.f), c01(0.f), c10(0.f), c11(0.f);

        // Neon-2: Software-pipelined Down K-loop (overlaps kt+1 weight+activation loads with kt DPAS+rescale).
        if (k_tiles > 0) {
            simd<int8_t, 256> a0 = block_load<int8_t, 256>(a_i8 + a0_base);
            simd<float, 16> sa0 = block_load<float, 16>(a_sc + asc0_base);
            simd<int8_t, 256> a1;
            simd<float, 16> sa1;
            if (has_r1) {
                a1 = block_load<int8_t, 256>(a_i8 + a1_base);
                sa1 = block_load<float, 16>(a_sc + asc1_base);
            }
            simd<uint32_t, 64> p0 = block_load<uint32_t, 64>(b_w4 + b0_base);
            simd<uint32_t, 64> p1 = block_load<uint32_t, 64>(b_w4 + b1_base);
            simd<float, 16> sb0 = block_load<sycl::half, 16>(b_sc + bsc0_base);
            simd<float, 16> sb1 = block_load<sycl::half, 16>(b_sc + bsc1_base);

            for (uint32_t kt = 0; kt < k_tiles; ++kt) {
                const bool has_next = (kt + 1 < k_tiles);
                simd<int8_t, 256> a0_n, a1_n;
                simd<float, 16> sa0_n, sa1_n;
                simd<uint32_t, 64> p0_n, p1_n;
                simd<float, 16> sb0_n, sb1_n;
                if (has_next) {
                    const size_t kn = (size_t)(kt + 1);
                    p0_n = block_load<uint32_t, 64>(b_w4 + b0_base + kn * 64);
                    p1_n = block_load<uint32_t, 64>(b_w4 + b1_base + kn * 64);
                    sb0_n = block_load<sycl::half, 16>(b_sc + bsc0_base + kn * 16);
                    sb1_n = block_load<sycl::half, 16>(b_sc + bsc1_base + kn * 16);
                    a0_n = block_load<int8_t, 256>(a_i8 + a0_base + kn * 256);
                    sa0_n = block_load<float, 16>(a_sc + asc0_base + kn * 16);
                    if (has_r1) {
                        a1_n = block_load<int8_t, 256>(a_i8 + a1_base + kn * 256);
                        sa1_n = block_load<float, 16>(a_sc + asc1_base + kn * 16);
                    }
                }

                simd<int32_t, 128> i00 = xmx::dpas<8, 8, int32_t, int32_t, uint32_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(simd<int32_t, 128>(0), p0, a0);
                simd<int32_t, 128> i01 = xmx::dpas<8, 8, int32_t, int32_t, uint32_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(simd<int32_t, 128>(0), p1, a0);
                rescale_u4_8x16<ODD4>(c00, i00, sa0, sb0);
                rescale_u4_8x16<ODD4>(c01, i01, sa0, sb1);

                if (has_r1) {
                    simd<int32_t, 128> i10 = xmx::dpas<8, 8, int32_t, int32_t, uint32_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(simd<int32_t, 128>(0), p0, a1);
                    simd<int32_t, 128> i11 = xmx::dpas<8, 8, int32_t, int32_t, uint32_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(simd<int32_t, 128>(0), p1, a1);
                    rescale_u4_8x16<ODD4>(c10, i10, sa1, sb0);
                    rescale_u4_8x16<ODD4>(c11, i11, sa1, sb1);
                }

                if (has_next) {
                    p0 = p0_n; p1 = p1_n; sb0 = sb0_n; sb1 = sb1_n;
                    a0 = a0_n; sa0 = sa0_n;
                    if (has_r1) { a1 = a1_n; sa1 = sa1_n; }
                }
            }
        }

        const uint32_t col = nx * 32;
        simd<uint32_t, 16> boff(0, 4); // 0, 4, 8, ..., 60 bytes
        simd_mask<16> mask(1);
        const uint32_t n0_rows = (m_cnt < 8) ? m_cnt : 8;
        for (uint32_t r = 0; r < n0_rows; ++r) {
            const uint32_t dst = perm[start + r];
            const uint32_t tok = dst >> 3;
            const float w = top_w[dst];
            float *yp = y_out + (size_t)tok * n + col;
            atomic_update<atomic_op::fadd, float, 16>(yp,      boff, c00.select<16, 1>(r * 16) * w, mask);
            atomic_update<atomic_op::fadd, float, 16>(yp + 16, boff, c01.select<16, 1>(r * 16) * w, mask);
        }
        if (has_r1) {
            const uint32_t n1_rows = m_cnt - 8;
            for (uint32_t r = 0; r < n1_rows; ++r) {
                const uint32_t dst = perm[start + 8 + r];
                const uint32_t tok = dst >> 3;
                const float w = top_w[dst];
                float *yp = y_out + (size_t)tok * n + col;
                atomic_update<atomic_op::fadd, float, 16>(yp,      boff, c10.select<16, 1>(r * 16) * w, mask);
                atomic_update<atomic_op::fadd, float, 16>(yp + 16, boff, c11.select<16, 1>(r * 16) * w, mask);
            }
        }
    }
};

#define DEF_DN_Y_KERNEL(NAME, ODD4) \
struct NAME { \
    const int8_t *a_i8; \
    const float *a_sc; \
    const uint32_t *b_w4; \
    const sycl::half *b_sc; \
    float *y_out; \
    const float *top_w; \
    const uint32_t *offset; \
    const uint32_t *perm; \
    uint32_t k; \
    uint32_t n; \
    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL { \
        esimd_exp_dn_w4a8_atomic_impl<ODD4>{a_i8, a_sc, b_w4, b_sc, y_out, top_w, offset, perm, k, n}(item); \
    } \
};

DEF_DN_Y_KERNEL(ik_esimd_exp_dn_odd4_y, true)
DEF_DN_Y_KERNEL(ik_esimd_exp_dn_s4_y, false)

// ============================================================================
// Neon /goal 7500: 32x32 W4A8 MoE Kernels (2x in-register weight reuse, 2x fewer WGs)
//   Prefix count of 32-row tiles before expert e is `e + (offset[e] >> 5)`.
//   t8_k = (lo >> 3) + e + m_tile_idx * 4 + k (exact 1:1 match with pack_expert_a_i8 & mid_i8!).
// ============================================================================
ESIMD_INLINE uint32_t find_expert32(const uint32_t *offset, uint32_t tile) {
    uint32_t lo = 0, hi = 256;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        uint32_t mid = (lo + hi) >> 1;
        uint32_t off = offset[mid];
        uint32_t pref = mid + (off >> 5);
        if (pref <= tile) lo = mid;
        else hi = mid;
    }
    return lo;
}

template <bool ODD4>
struct esimd_exp_gu_w4a8_m32_impl {
    const int8_t *a_i8;
    const float *a_sc;
    const uint32_t *bg_w4;
    const sycl::half *bg_sc;
    const uint32_t *bu_w4;
    const sycl::half *bu_sc;
    int8_t *mid_i8;
    float *mid_sc;
    const uint32_t *offset;
    uint32_t k;
    uint32_t n;

    ESIMD_INLINE SYCL_ESIMD_FUNCTION void operator()(sycl::nd_item<2> item) const {
        const uint32_t nx = item.get_global_id(1);
        const uint32_t tile = item.get_global_id(0);
        if (nx >= (n >> 5)) return;

        const uint32_t e = find_expert32(offset, tile);
        const uint32_t lo = offset[e];
        const uint32_t end = offset[e + 1];
        const uint32_t m_tile_idx = tile - e - (lo >> 5);
        const uint32_t start = lo + m_tile_idx * 32;
        if (start >= end) return;

        const uint32_t m_cnt = (end - start < 32) ? (end - start) : 32;
        const bool has_r1 = (m_cnt > 8);
        const bool has_r2 = (m_cnt > 16);
        const bool has_r3 = (m_cnt > 24);
        const uint32_t t8_0 = (lo >> 3) + e + m_tile_idx * 4;

        const uint32_t k_tiles = k >> 5;
        const uint32_t n_tiles = n >> 4;
        const uint32_t nt0 = nx * 2;
        const uint32_t nt1 = nt0 + 1;

        const size_t a_stride = (size_t)k_tiles * 256;
        const size_t asc_stride = (size_t)k_tiles * 16;
        const size_t a0_base = (size_t)t8_0 * a_stride;
        const size_t asc0_base = (size_t)t8_0 * asc_stride;

        const size_t bg0_base = ((size_t)e * n_tiles + nt0) * k_tiles * 64;
        const size_t bg1_base = ((size_t)e * n_tiles + nt1) * k_tiles * 64;
        const size_t bsc0_base = ((size_t)e * n_tiles + nt0) * k_tiles * 16;
        const size_t bsc1_base = ((size_t)e * n_tiles + nt1) * k_tiles * 16;

        simd<float, 128> c00(0.f), c01(0.f), c10(0.f), c11(0.f), c20(0.f), c21(0.f), c30(0.f), c31(0.f);
        simd<float, 128> u00(0.f), u01(0.f), u10(0.f), u11(0.f), u20(0.f), u21(0.f), u30(0.f), u31(0.f);

        for (uint32_t kt = 0; kt < k_tiles; ++kt) {
            simd<uint32_t, 64> pg0 = block_load<uint32_t, 64>(bg_w4 + bg0_base + (size_t)kt * 64);
            simd<uint32_t, 64> pg1 = block_load<uint32_t, 64>(bg_w4 + bg1_base + (size_t)kt * 64);
            simd<float, 16> sbg0 = block_load<sycl::half, 16>(bg_sc + bsc0_base + (size_t)kt * 16);
            simd<float, 16> sbg1 = block_load<sycl::half, 16>(bg_sc + bsc1_base + (size_t)kt * 16);

            simd<uint32_t, 64> pu0 = block_load<uint32_t, 64>(bu_w4 + bg0_base + (size_t)kt * 64);
            simd<uint32_t, 64> pu1 = block_load<uint32_t, 64>(bu_w4 + bg1_base + (size_t)kt * 64);
            simd<float, 16> sbu0 = block_load<sycl::half, 16>(bu_sc + bsc0_base + (size_t)kt * 16);
            simd<float, 16> sbu1 = block_load<sycl::half, 16>(bu_sc + bsc1_base + (size_t)kt * 16);

            #define IK_GU_M32_ROW(IDX, C0, C1, U0, U1) do { \
                simd<int8_t, 256> ax = block_load<int8_t, 256>(a_i8 + a0_base + (size_t)(IDX) * a_stride + (size_t)kt * 256); \
                simd<float, 16> sax = block_load<float, 16>(a_sc + asc0_base + (size_t)(IDX) * asc_stride + (size_t)kt * 16); \
                simd<int32_t, 128> ig0 = xmx::dpas<8, 8, int32_t, int32_t, uint32_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(simd<int32_t, 128>(0), pg0, ax); \
                simd<int32_t, 128> ig1 = xmx::dpas<8, 8, int32_t, int32_t, uint32_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(simd<int32_t, 128>(0), pg1, ax); \
                rescale_u4_8x16<ODD4>(C0, ig0, sax, sbg0); \
                rescale_u4_8x16<ODD4>(C1, ig1, sax, sbg1); \
                simd<int32_t, 128> iu0 = xmx::dpas<8, 8, int32_t, int32_t, uint32_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(simd<int32_t, 128>(0), pu0, ax); \
                simd<int32_t, 128> iu1 = xmx::dpas<8, 8, int32_t, int32_t, uint32_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(simd<int32_t, 128>(0), pu1, ax); \
                rescale_u4_8x16<ODD4>(U0, iu0, sax, sbu0); \
                rescale_u4_8x16<ODD4>(U1, iu1, sax, sbu1); \
            } while (0)

            IK_GU_M32_ROW(0, c00, c01, u00, u01);
            if (has_r1) IK_GU_M32_ROW(1, c10, c11, u10, u11);
            if (has_r2) IK_GU_M32_ROW(2, c20, c21, u20, u21);
            if (has_r3) IK_GU_M32_ROW(3, c30, c31, u30, u31);
            #undef IK_GU_M32_ROW
        }

        const uint32_t out_kt = n >> 5;
        auto store_sub = [&](uint32_t idx, uint32_t vr, simd<float, 128> g0, simd<float, 128> g1,
                             simd<float, 128> up0, simd<float, 128> up1) {
            g0 = g0 * (1.f / (1.f + exp(-g0))) * up0;
            g1 = g1 * (1.f / (1.f + exp(-g1))) * up1;
            quantize_store_mid_8x32(
                g0, g1, vr,
                mid_i8 + ((size_t)(t8_0 + idx) * out_kt + nx) * 256,
                mid_sc + ((size_t)(t8_0 + idx) * out_kt + nx) * 16
            );
        };
        store_sub(0, (m_cnt < 8) ? m_cnt : 8, c00, c01, u00, u01);
        if (has_r1) store_sub(1, (m_cnt < 16) ? (m_cnt - 8) : 8, c10, c11, u10, u11);
        if (has_r2) store_sub(2, (m_cnt < 24) ? (m_cnt - 16) : 8, c20, c21, u20, u21);
        if (has_r3) store_sub(3, m_cnt - 24, c30, c31, u30, u31);
    }
};

template <bool ODD4>
struct esimd_exp_dn_w4a8_f16_m32_impl {
    const int8_t *a_i8;
    const float *a_sc;
    const uint32_t *b_w4;
    const sycl::half *b_sc;
    void *out;
    const uint32_t *offset;
    const uint32_t *perm;
    uint32_t k;
    uint32_t n;

    ESIMD_INLINE SYCL_ESIMD_FUNCTION void operator()(sycl::nd_item<2> item) const {
        const uint32_t nx = item.get_global_id(1);
        const uint32_t tile = item.get_global_id(0);
        if (nx >= (n >> 5)) return;

        const uint32_t e = find_expert32(offset, tile);
        const uint32_t lo = offset[e];
        const uint32_t end = offset[e + 1];
        const uint32_t m_tile_idx = tile - e - (lo >> 5);
        const uint32_t start = lo + m_tile_idx * 32;
        if (start >= end) return;

        const uint32_t m_cnt = (end - start < 32) ? (end - start) : 32;
        const bool has_r1 = (m_cnt > 8);
        const bool has_r2 = (m_cnt > 16);
        const bool has_r3 = (m_cnt > 24);
        const uint32_t t8_0 = (lo >> 3) + e + m_tile_idx * 4;

        const uint32_t k_tiles = k >> 5;
        const uint32_t n_tiles = n >> 4;
        const uint32_t nt0 = nx * 2;
        const uint32_t nt1 = nt0 + 1;

        const size_t a_stride = (size_t)k_tiles * 256;
        const size_t asc_stride = (size_t)k_tiles * 16;
        const size_t a0_base = (size_t)t8_0 * a_stride;
        const size_t asc0_base = (size_t)t8_0 * asc_stride;

        const size_t b0_base = ((size_t)e * n_tiles + nt0) * k_tiles * 64;
        const size_t b1_base = ((size_t)e * n_tiles + nt1) * k_tiles * 64;
        const size_t bsc0_base = ((size_t)e * n_tiles + nt0) * k_tiles * 16;
        const size_t bsc1_base = ((size_t)e * n_tiles + nt1) * k_tiles * 16;

        simd<float, 128> c00(0.f), c01(0.f), c10(0.f), c11(0.f), c20(0.f), c21(0.f), c30(0.f), c31(0.f);

        for (uint32_t kt = 0; kt < k_tiles; ++kt) {
            simd<uint32_t, 64> p0 = block_load<uint32_t, 64>(b_w4 + b0_base + (size_t)kt * 64);
            simd<uint32_t, 64> p1 = block_load<uint32_t, 64>(b_w4 + b1_base + (size_t)kt * 64);
            simd<float, 16> sb0 = block_load<sycl::half, 16>(b_sc + bsc0_base + (size_t)kt * 16);
            simd<float, 16> sb1 = block_load<sycl::half, 16>(b_sc + bsc1_base + (size_t)kt * 16);

            #define IK_DN_M32_ROW(IDX, C0, C1) do { \
                simd<int8_t, 256> ax = block_load<int8_t, 256>(a_i8 + a0_base + (size_t)(IDX) * a_stride + (size_t)kt * 256); \
                simd<float, 16> sax = block_load<float, 16>(a_sc + asc0_base + (size_t)(IDX) * asc_stride + (size_t)kt * 16); \
                simd<int32_t, 128> i0 = xmx::dpas<8, 8, int32_t, int32_t, uint32_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(simd<int32_t, 128>(0), p0, ax); \
                simd<int32_t, 128> i1 = xmx::dpas<8, 8, int32_t, int32_t, uint32_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(simd<int32_t, 128>(0), p1, ax); \
                rescale_u4_8x16<ODD4>(C0, i0, sax, sb0); \
                rescale_u4_8x16<ODD4>(C1, i1, sax, sb1); \
            } while (0)

            IK_DN_M32_ROW(0, c00, c01);
            if (has_r1) IK_DN_M32_ROW(1, c10, c11);
            if (has_r2) IK_DN_M32_ROW(2, c20, c21);
            if (has_r3) IK_DN_M32_ROW(3, c30, c31);
            #undef IK_DN_M32_ROW
        }

        const uint32_t col = nx * 32;
        auto *op = reinterpret_cast<sycl::half *>(out);
        auto store_dn = [&](uint32_t r_off, uint32_t nr, simd<float, 128> &v0, simd<float, 128> &v1) {
            for (uint32_t r = 0; r < nr; ++r) {
                const uint32_t dst = perm[start + r_off + r];
                const size_t off = (size_t)dst * n + col;
                block_store<sycl::half, 16>(op + off,      v0.select<16, 1>(r * 16));
                block_store<sycl::half, 16>(op + off + 16, v1.select<16, 1>(r * 16));
            }
        };
        store_dn(0, (m_cnt < 8) ? m_cnt : 8, c00, c01);
        if (has_r1) store_dn(8, (m_cnt < 16) ? (m_cnt - 8) : 8, c10, c11);
        if (has_r2) store_dn(16, (m_cnt < 24) ? (m_cnt - 16) : 8, c20, c21);
        if (has_r3) store_dn(24, m_cnt - 24, c30, c31);
    }
};

#define DEF_GU_M32_KERNEL(NAME, ODD4) \
struct NAME { \
    const int8_t *a_i8; \
    const float *a_sc; \
    const uint32_t *bg_w4; \
    const sycl::half *bg_sc; \
    const uint32_t *bu_w4; \
    const sycl::half *bu_sc; \
    int8_t *mid_i8; \
    float *mid_sc; \
    const uint32_t *offset; \
    uint32_t k; \
    uint32_t n; \
    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL { \
        esimd_exp_gu_w4a8_m32_impl<ODD4>{a_i8, a_sc, bg_w4, bg_sc, bu_w4, bu_sc, mid_i8, mid_sc, offset, k, n}(item); \
    } \
};

#define DEF_DN_F16_M32_KERNEL(NAME, ODD4) \
struct NAME { \
    const int8_t *a_i8; \
    const float *a_sc; \
    const uint32_t *b_w4; \
    const sycl::half *b_sc; \
    void *out; \
    const uint32_t *offset; \
    const uint32_t *perm; \
    uint32_t k; \
    uint32_t n; \
    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL { \
        esimd_exp_dn_w4a8_f16_m32_impl<ODD4>{a_i8, a_sc, b_w4, b_sc, out, offset, perm, k, n}(item); \
    } \
};

DEF_GU_M32_KERNEL(ik_esimd_exp_gu_odd4_m32, true)
DEF_GU_M32_KERNEL(ik_esimd_exp_gu_s4_m32, false)
DEF_DN_F16_M32_KERNEL(ik_esimd_exp_dn_odd4_f16_m32, true)
DEF_DN_F16_M32_KERNEL(ik_esimd_exp_dn_s4_f16_m32, false)

// Instantiate all kernels into the device binary (never called on host).
void ikarus_instantiate_esimd_kernels(sycl::queue &q) {
    sycl::nd_range<2> r({1, 1}, {1, 1});
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_exp_gu_odd4>(r, ik_esimd_exp_gu_odd4{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_exp_gu_s4>(r, ik_esimd_exp_gu_s4{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_exp_dn_odd4_f16>(r, ik_esimd_exp_dn_odd4_f16{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_exp_dn_odd4_f32>(r, ik_esimd_exp_dn_odd4_f32{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_exp_dn_s4_f16>(r, ik_esimd_exp_dn_s4_f16{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_exp_dn_s4_f32>(r, ik_esimd_exp_dn_s4_f32{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_exp_dn_odd4_y>(r, ik_esimd_exp_dn_odd4_y{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_exp_dn_s4_y>(r, ik_esimd_exp_dn_s4_y{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_exp_gu_odd4_m32>(r, ik_esimd_exp_gu_odd4_m32{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_exp_gu_s4_m32>(r, ik_esimd_exp_gu_s4_m32{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_exp_dn_odd4_f16_m32>(r, ik_esimd_exp_dn_odd4_f16_m32{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_exp_dn_s4_f16_m32>(r, ik_esimd_exp_dn_s4_f16_m32{}); });
}
