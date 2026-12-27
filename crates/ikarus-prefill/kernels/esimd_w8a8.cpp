// Native Level Zero ESIMD W8A8 DPAS-B Dense GEMM v2 (32x32 tile, sc=128, GRF=256) for B70 (Xe2).
// Compiled AOT by `icpx -fsycl -O3 -fsycl-targets=spir64_gen -Xs "-device bmg -options -ze-opt-large-register-file"`
// into a standalone Level Zero zebin ELF loaded directly via `ikarus_l0::Device::module_native`.
//
// Key throughput upgrades over v1 (16x32, sc=32):
//   1. 32x32 output tile (4x8 M-rows x 2x16 N-cols): 2x higher B_w8 reuse in registers (8 DPAS per w0/w1 load).
//   2. Per-128 scale group (sc=128): 4 consecutive K=32 DPAS steps accumulated in int32 (= 32 back-to-back
//      XMX DPAS instructions!) before ONE single FP32 rescale -> cuts EU-FPU rescale overhead by 4x!
//   3. 2D L2 swizzle (group of 8 M-tiles per N-strip) to maximize L2 cache hit rate on B_w8 & A_i8.
//
// Weight layout B_w8[n_tiles, K/32, 512]  int8_t (exact DPAS-B VNNI, zero unpacking),
//               B_sc[n_tiles, K/128, 16]  half   (1 scale per N-col per 128 K-elements).
// Activation    A_i8[m_tiles, K/32, 256]  int8_t (8 M-rows x 32 K-elems row-major),
//               A_sc[m_tiles, K/128, 8]   float  (1 scale per M-row per 128 K-elements).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

// Cody-Waite 0-ULP sigmoid matching OpenCL `ik_sigmoid` (ocloc range reduction).
ESIMD_INLINE SYCL_ESIMD_FUNCTION simd<float, 16> sigmoid_ocl_exact(simd<float, 16> g) {
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LN2_HI = -0.693145751953125f;      // 0xBF317200
    constexpr float NEG_LN2_LO = -1.428606765330187e-6f;   // 0xB5BFBE8E
    simd<float, 16> k = trunc<float>(g * (-LOG2E));
    simd<float, 16> rem = k * NEG_LN2_HI + (-g);
    rem = k * NEG_LN2_LO + rem;
    simd<float, 16> e_hi = exp2(k);
    simd<float, 16> e_lo = exp2(rem * LOG2E);
    simd<float, 16> sg = inv(e_hi * e_lo + 1.0f);
    sg.merge(1.0f, g > 105.0f);
    sg.merge(0.0f, g < -105.0f);
    return sg;
}

template <bool OUT_F16>
ESIMD_INLINE SYCL_ESIMD_FUNCTION void store_tile_8x16(
    simd<float, 128> c,
    void *out,
    uint32_t row0,
    uint32_t rows,
    uint32_t col,
    uint32_t n
) {
    if (row0 >= rows || col >= n) return;
    const uint32_t r_cnt = (rows - row0 < 8) ? (rows - row0) : 8;
    const bool full_col = (col + 16 <= n);
    const uint32_t c_cnt = full_col ? 16 : (n - col);

    if (full_col) {
        for (uint32_t r = 0; r < r_cnt; ++r) {
            const size_t off = (size_t)(row0 + r) * n + col;
            if constexpr (OUT_F16) {
                block_store<sycl::half, 16>(reinterpret_cast<sycl::half *>(out) + off, c.select<16, 1>(r * 16));
            } else {
                block_store<float, 16>(reinterpret_cast<float *>(out) + off, c.select<16, 1>(r * 16));
            }
        }
    } else {
        for (uint32_t r = 0; r < r_cnt; ++r) {
            const size_t off = (size_t)(row0 + r) * n + col;
            simd<float, 16> row_v = c.select<16, 1>(r * 16);
            if constexpr (OUT_F16) {
                auto *p = reinterpret_cast<sycl::half *>(out) + off;
                for (uint32_t j = 0; j < c_cnt; ++j) p[j] = sycl::half(float(row_v[j]));
            } else {
                auto *p = reinterpret_cast<float *>(out) + off;
                for (uint32_t j = 0; j < c_cnt; ++j) p[j] = float(row_v[j]);
            }
        }
    }
}

// Rescale one 8x16 int32 accumulator into FP32 `c` using per-row `sa` and per-col `sb`.
ESIMD_INLINE SYCL_ESIMD_FUNCTION void rescale_8x16(
    simd<float, 128> &c,
    simd<int32_t, 128> acc_i,
    simd<float, 8> sa,
    simd<float, 16> sb
) {
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float sr = sa[r];
        c.select<16, 1>(r * 16) += simd<float, 16>(acc_i.select<16, 1>(r * 16)) * (sr * sb);
    }
}

// ============================================================================
// 32x32 Dense W8A8 GEMM (template SC_GROUP = 128 or 32, GRF=256):
//   Grid: [ceil(N/32), ceil(rows/32), 1], Local: [1, 1, 1]
//   SC_GROUP=32 keeps Q8_0 (hc_down_inject) 100% lossless with exact per-32 scales.
// ============================================================================
template <bool OUT_F16, uint32_t SC_GROUP, bool HC_PRE = false>
struct esimd_dense_w8a8_32x32_impl {
    const int8_t *a_i8;
    const float *a_sc;
    const int8_t *b_w8;
    const sycl::half *b_sc;
    void *out;
    float *inj_out;
    uint32_t rows;
    uint32_t n;
    uint32_t k;

    ESIMD_INLINE SYCL_ESIMD_FUNCTION void operator()(sycl::nd_item<2> item) const {
        const uint32_t wg_x = item.get_group(1); // Level Zero groupCountX
        const uint32_t wg_y = item.get_group(0); // Level Zero groupCountY
        const uint32_t wg_nx = item.get_group_range(1);
        const uint32_t wg_my = item.get_group_range(0);
        const uint32_t lx_sz = item.get_local_range(1);
        const uint32_t ly_sz = item.get_local_range(0);
        const uint32_t lx = item.get_local_id(1);
        const uint32_t ly = item.get_local_id(0);
        const uint32_t nx_tiles = (n + 31) >> 5;
        const uint32_t my_tiles = (rows + 31) >> 5;

        // 2D L2 swizzle at workgroup level so threads inside a WG share A & B in Xe-core L1
        // while concurrent Xe-cores share B & A in L2.
        const uint32_t swz = (ly_sz > 1) ? 4u : 8u;
        const uint32_t lin = wg_y * wg_nx + wg_x;
        const uint32_t grp_m = wg_my / swz;
        const uint32_t full_tiles = grp_m * swz * wg_nx;
        uint32_t swz_y, swz_x;
        if (lin < full_tiles) {
            const uint32_t band = lin / (swz * wg_nx);
            const uint32_t rem = lin - band * (swz * wg_nx);
            swz_x = rem / swz;
            swz_y = band * swz + (rem - swz_x * swz);
        } else {
            const uint32_t rem = lin - full_tiles;
            const uint32_t tail_m = wg_my - grp_m * swz;
            swz_x = rem / tail_m;
            swz_y = grp_m * swz + (rem - swz_x * tail_m);
        }
        const uint32_t nx = swz_x * lx_sz + lx;
        const uint32_t my = swz_y * ly_sz + ly;
        if (nx >= nx_tiles || my >= my_tiles) return;

        const uint32_t m_tiles8 = (rows + 7) >> 3;
        const uint32_t n_tiles16 = (n + 15) >> 4;
        const uint32_t mt0 = my * 4;
        const uint32_t mt1 = (mt0 + 1 < m_tiles8) ? (mt0 + 1) : mt0;
        const uint32_t mt2 = (mt0 + 2 < m_tiles8) ? (mt0 + 2) : mt0;
        const uint32_t mt3 = (mt0 + 3 < m_tiles8) ? (mt0 + 3) : mt0;
        const uint32_t nt0 = nx * 2;
        const uint32_t nt1 = (nt0 + 1 < n_tiles16) ? (nt0 + 1) : nt0;

        const uint32_t k_tiles = k >> 5;           // K / 32
        constexpr uint32_t K_PER_SC = SC_GROUP / 32;
        const uint32_t sc_k = k / SC_GROUP;

        const size_t a0_base = (size_t)mt0 * k_tiles * 256;
        const size_t a1_base = (size_t)mt1 * k_tiles * 256;
        const size_t a2_base = (size_t)mt2 * k_tiles * 256;
        const size_t a3_base = (size_t)mt3 * k_tiles * 256;

        const size_t asc0_base = (size_t)mt0 * sc_k * 8;
        const size_t asc1_base = (size_t)mt1 * sc_k * 8;
        const size_t asc2_base = (size_t)mt2 * sc_k * 8;
        const size_t asc3_base = (size_t)mt3 * sc_k * 8;

        const size_t b0_base = (size_t)nt0 * k_tiles * 512;
        const size_t b1_base = (size_t)nt1 * k_tiles * 512;
        const size_t bsc0_base = (size_t)nt0 * sc_k * 16;
        const size_t bsc1_base = (size_t)nt1 * sc_k * 16;

        simd<float, 128> c00(0.f), c01(0.f), c10(0.f), c11(0.f);
        simd<float, 128> c20(0.f), c21(0.f), c30(0.f), c31(0.f);

        if constexpr (K_PER_SC == 4) {
            if (sc_k > 0) {
                simd<int8_t, 512> w0_a = block_load<int8_t, 512>(b_w8 + b0_base);
                simd<int8_t, 512> w1_a = block_load<int8_t, 512>(b_w8 + b1_base);
                simd<int8_t, 256> a0_a = block_load<int8_t, 256>(a_i8 + a0_base);
                simd<int8_t, 256> a1_a = block_load<int8_t, 256>(a_i8 + a1_base);
                simd<int8_t, 256> a2_a = block_load<int8_t, 256>(a_i8 + a2_base);
                simd<int8_t, 256> a3_a = block_load<int8_t, 256>(a_i8 + a3_base);

                for (uint32_t sg = 0; sg < sc_k; ++sg) {
                    simd<int32_t, 128> i00(0), i01(0), i10(0), i11(0);
                    simd<int32_t, 128> i20(0), i21(0), i30(0), i31(0);
                    const size_t kt0 = (size_t)sg * 4;

                    #pragma unroll
                    for (uint32_t sub = 0; sub < 4; ++sub) {
                        const bool has_next = (sub < 3) || (sg + 1 < sc_k);
                        simd<int8_t, 512> w0_n, w1_n;
                        simd<int8_t, 256> a0_n, a1_n, a2_n, a3_n;
                        if (has_next) {
                            const size_t ktn = kt0 + sub + 1;
                            w0_n = block_load<int8_t, 512>(b_w8 + b0_base + ktn * 512);
                            w1_n = block_load<int8_t, 512>(b_w8 + b1_base + ktn * 512);
                            a0_n = block_load<int8_t, 256>(a_i8 + a0_base + ktn * 256);
                            a1_n = block_load<int8_t, 256>(a_i8 + a1_base + ktn * 256);
                            a2_n = block_load<int8_t, 256>(a_i8 + a2_base + ktn * 256);
                            a3_n = block_load<int8_t, 256>(a_i8 + a3_base + ktn * 256);
                        }
                        i00 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(i00, w0_a, a0_a);
                        i01 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(i01, w1_a, a0_a);
                        i10 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(i10, w0_a, a1_a);
                        i11 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(i11, w1_a, a1_a);
                        i20 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(i20, w0_a, a2_a);
                        i21 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(i21, w1_a, a2_a);
                        i30 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(i30, w0_a, a3_a);
                        i31 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(i31, w1_a, a3_a);
                        if (has_next) {
                            w0_a = w0_n; w1_a = w1_n;
                            a0_a = a0_n; a1_a = a1_n; a2_a = a2_n; a3_a = a3_n;
                        }
                    }

                    simd<float, 16> sb0 = block_load<sycl::half, 16>(b_sc + bsc0_base + (size_t)sg * 16);
                    simd<float, 16> sb1 = block_load<sycl::half, 16>(b_sc + bsc1_base + (size_t)sg * 16);

                    simd<float, 8> sa0 = block_load<float, 8>(a_sc + asc0_base + (size_t)sg * 8);
                    rescale_8x16(c00, i00, sa0, sb0);
                    rescale_8x16(c01, i01, sa0, sb1);

                    simd<float, 8> sa1 = block_load<float, 8>(a_sc + asc1_base + (size_t)sg * 8);
                    rescale_8x16(c10, i10, sa1, sb0);
                    rescale_8x16(c11, i11, sa1, sb1);

                    simd<float, 8> sa2 = block_load<float, 8>(a_sc + asc2_base + (size_t)sg * 8);
                    rescale_8x16(c20, i20, sa2, sb0);
                    rescale_8x16(c21, i21, sa2, sb1);

                    simd<float, 8> sa3 = block_load<float, 8>(a_sc + asc3_base + (size_t)sg * 8);
                    rescale_8x16(c30, i30, sa3, sb0);
                    rescale_8x16(c31, i31, sa3, sb1);
                }
            }
        } else {
            // SC_GROUP == 32 (K_PER_SC == 1): double-buffer across sg so loads for sg+1 overlap DPAS + rescale!
            if (sc_k > 0) {
                simd<int8_t, 512> w0_a = block_load<int8_t, 512>(b_w8 + b0_base);
                simd<int8_t, 512> w1_a = block_load<int8_t, 512>(b_w8 + b1_base);
                simd<int8_t, 256> a0_a = block_load<int8_t, 256>(a_i8 + a0_base);
                simd<int8_t, 256> a1_a = block_load<int8_t, 256>(a_i8 + a1_base);
                simd<int8_t, 256> a2_a = block_load<int8_t, 256>(a_i8 + a2_base);
                simd<int8_t, 256> a3_a = block_load<int8_t, 256>(a_i8 + a3_base);

                for (uint32_t sg = 0; sg < sc_k; ++sg) {
                    const bool has_next = (sg + 1 < sc_k);
                    simd<int8_t, 512> w0_n, w1_n;
                    simd<int8_t, 256> a0_n, a1_n, a2_n, a3_n;
                    if (has_next) {
                        const size_t ktn = (size_t)sg + 1;
                        w0_n = block_load<int8_t, 512>(b_w8 + b0_base + ktn * 512);
                        w1_n = block_load<int8_t, 512>(b_w8 + b1_base + ktn * 512);
                        a0_n = block_load<int8_t, 256>(a_i8 + a0_base + ktn * 256);
                        a1_n = block_load<int8_t, 256>(a_i8 + a1_base + ktn * 256);
                        a2_n = block_load<int8_t, 256>(a_i8 + a2_base + ktn * 256);
                        a3_n = block_load<int8_t, 256>(a_i8 + a3_base + ktn * 256);
                    }

                    simd<int32_t, 128> i00 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(0), w0_a, a0_a);
                    simd<int32_t, 128> i01 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(0), w1_a, a0_a);
                    simd<int32_t, 128> i10 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(0), w0_a, a1_a);
                    simd<int32_t, 128> i11 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(0), w1_a, a1_a);
                    simd<int32_t, 128> i20 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(0), w0_a, a2_a);
                    simd<int32_t, 128> i21 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(0), w1_a, a2_a);
                    simd<int32_t, 128> i30 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(0), w0_a, a3_a);
                    simd<int32_t, 128> i31 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(0), w1_a, a3_a);

                    simd<float, 16> sb0 = block_load<sycl::half, 16>(b_sc + bsc0_base + (size_t)sg * 16);
                    simd<float, 16> sb1 = block_load<sycl::half, 16>(b_sc + bsc1_base + (size_t)sg * 16);

                    simd<float, 8> sa0 = block_load<float, 8>(a_sc + asc0_base + (size_t)sg * 8);
                    rescale_8x16(c00, i00, sa0, sb0);
                    rescale_8x16(c01, i01, sa0, sb1);

                    simd<float, 8> sa1 = block_load<float, 8>(a_sc + asc1_base + (size_t)sg * 8);
                    rescale_8x16(c10, i10, sa1, sb0);
                    rescale_8x16(c11, i11, sa1, sb1);

                    simd<float, 8> sa2 = block_load<float, 8>(a_sc + asc2_base + (size_t)sg * 8);
                    rescale_8x16(c20, i20, sa2, sb0);
                    rescale_8x16(c21, i21, sa2, sb1);

                    simd<float, 8> sa3 = block_load<float, 8>(a_sc + asc3_base + (size_t)sg * 8);
                    rescale_8x16(c30, i30, sa3, sb0);
                    rescale_8x16(c31, i31, sa3, sb1);

                    if (has_next) {
                        w0_a = w0_n; w1_a = w1_n;
                        a0_a = a0_n; a1_a = a1_n; a2_a = a2_n; a3_a = a3_n;
                    }
                }
            }
        }

        const uint32_t r0 = mt0 * 8;
        const uint32_t col0 = nt0 * 16;
        const uint32_t col1 = col0 + 16;
        if constexpr (HC_PRE) {
            auto store_hc_pre = [&](simd<float, 128> &c, uint32_t row_b, uint32_t col) SYCL_ESIMD_FUNCTION {
                if (row_b >= rows || col >= 260) return;
                const uint32_t r_cnt = (rows - row_b < 8) ? (rows - row_b) : 8;
                if (col < 256) {
                    float *lo_p = reinterpret_cast<float *>(out);
                    for (uint32_t r = 0; r < r_cnt; ++r) {
                        simd<float, 16> v = c.select<16, 1>(r * 16);
                        simd<float, 16> u = v * 0.25f;
                        simd<float, 16> y = u * sigmoid_ocl_exact(u);
                        block_store<float, 16>(lo_p + (size_t)(row_b + r) * 256 + col, y);
                    }
                } else {
                    // col == 256: write inj[r][0..3]
                    for (uint32_t r = 0; r < r_cnt; ++r) {
                        simd<float, 4> iv = c.select<4, 1>(r * 16);
                        block_store<float, 4>(inj_out + (size_t)(row_b + r) * 4, iv);
                    }
                }
            };
            store_hc_pre(c00, r0,      col0);
            store_hc_pre(c01, r0,      col1);
            store_hc_pre(c10, r0 + 8,  col0);
            store_hc_pre(c11, r0 + 8,  col1);
            store_hc_pre(c20, r0 + 16, col0);
            store_hc_pre(c21, r0 + 16, col1);
            store_hc_pre(c30, r0 + 24, col0);
            store_hc_pre(c31, r0 + 24, col1);
        } else {
            store_tile_8x16<OUT_F16>(c00, out, r0,      rows, col0, n);
            store_tile_8x16<OUT_F16>(c01, out, r0,      rows, col1, n);
            store_tile_8x16<OUT_F16>(c10, out, r0 + 8,  rows, col0, n);
            store_tile_8x16<OUT_F16>(c11, out, r0 + 8,  rows, col1, n);
            store_tile_8x16<OUT_F16>(c20, out, r0 + 16, rows, col0, n);
            store_tile_8x16<OUT_F16>(c21, out, r0 + 16, rows, col1, n);
            store_tile_8x16<OUT_F16>(c30, out, r0 + 24, rows, col0, n);
            store_tile_8x16<OUT_F16>(c31, out, r0 + 24, rows, col1, n);
        }
    }
};

#define DEF_DENSE_KERNEL(NAME, OUT_F16, SC_GROUP) \
struct NAME { \
    const int8_t *a_i8; \
    const float *a_sc; \
    const int8_t *b_w8; \
    const sycl::half *b_sc; \
    void *out; \
    uint32_t rows; \
    uint32_t n; \
    uint32_t k; \
    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL { \
        esimd_dense_w8a8_32x32_impl<OUT_F16, SC_GROUP, false>{a_i8, a_sc, b_w8, b_sc, out, nullptr, rows, n, k}(item); \
    } \
};

DEF_DENSE_KERNEL(ik_esimd_dense_w8a8_f32, false, 128)
DEF_DENSE_KERNEL(ik_esimd_dense_w8a8_f16, true, 128)
DEF_DENSE_KERNEL(ik_esimd_dense_w8a8_sc32_f32, false, 32)
DEF_DENSE_KERNEL(ik_esimd_dense_w8a8_sc32_f16, true, 32)

// hc_down (N=260, K=8192, SC=32) in Kacheln von 32 Zeilen x 48 Spalten: 6 statt 9 Kacheln je Zeilenblock,
// bei 4096 Zeilen 768 statt 1152 Faeden und damit eine Welle auf 1024 Plaetzen (GRF=256).
// Gleiche Summenfolge wie ik_esimd_dense_w8a8_sc32_f32, Ausgabe bitgleich.
struct ik_esimd_hc_down48_f32 {
    const int8_t *a_i8;
    const float *a_sc;
    const int8_t *b_w8;
    const sycl::half *b_sc;
    void *out;
    uint32_t rows;
    uint32_t n;
    uint32_t k;
    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        const uint32_t nx = item.get_global_id(1);
        const uint32_t my = item.get_global_id(0);
        const uint32_t m8 = (rows + 7) >> 3, n16 = (n + 15) >> 4, ks = k >> 5;
        if (my * 4 >= m8 || nx * 3 >= n16) return;
        uint32_t mt[4], nt[3];
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) mt[i] = (my * 4 + i < m8) ? my * 4 + i : my * 4;
        #pragma unroll
        for (uint32_t i = 0; i < 3; ++i) nt[i] = (nx * 3 + i < n16) ? nx * 3 + i : nx * 3;
        simd<float, 128> c[4][3];
        simd<int8_t, 512> w[3], wn[3];
        simd<int8_t, 256> a[4], an[4];
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            a[i] = block_load<int8_t, 256>(a_i8 + (size_t)mt[i] * ks * 256);
            #pragma unroll
            for (uint32_t j = 0; j < 3; ++j) c[i][j] = 0.f;
        }
        #pragma unroll
        for (uint32_t j = 0; j < 3; ++j) w[j] = block_load<int8_t, 512>(b_w8 + (size_t)nt[j] * ks * 512);
        for (uint32_t sg = 0; sg < ks; ++sg) {
            const bool next = sg + 1 < ks;
            if (next) {
                #pragma unroll
                for (uint32_t j = 0; j < 3; ++j) wn[j] = block_load<int8_t, 512>(b_w8 + ((size_t)nt[j] * ks + sg + 1) * 512);
                #pragma unroll
                for (uint32_t i = 0; i < 4; ++i) an[i] = block_load<int8_t, 256>(a_i8 + ((size_t)mt[i] * ks + sg + 1) * 256);
            }
            simd<float, 16> sb[3];
            #pragma unroll
            for (uint32_t j = 0; j < 3; ++j) sb[j] = block_load<sycl::half, 16>(b_sc + ((size_t)nt[j] * ks + sg) * 16);
            #pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
                simd<float, 8> sa = block_load<float, 8>(a_sc + ((size_t)mt[i] * ks + sg) * 8);
                simd<int32_t, 128> v[3];
                #pragma unroll
                for (uint32_t j = 0; j < 3; ++j)
                    v[j] = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(0), w[j], a[i]);
                #pragma unroll
                for (uint32_t j = 0; j < 3; ++j) rescale_8x16(c[i][j], v[j], sa, sb[j]);
            }
            if (next) {
                #pragma unroll
                for (uint32_t j = 0; j < 3; ++j) w[j] = wn[j];
                #pragma unroll
                for (uint32_t i = 0; i < 4; ++i) a[i] = an[i];
            }
        }
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i)
            #pragma unroll
            for (uint32_t j = 0; j < 3; ++j) store_tile_8x16<false>(c[i][j], out, mt[i] * 8, rows, nt[j] * 16, n);
    }
};

// Neon /goal 7500: Fused hc_down (sc=32, N=260, K=8192) + ik_hc_pre (lo=0.25*v*sigmoid(0.25*v), inj=v[256..260]).
struct ik_esimd_hc_down_pre_sc32 {
    const int8_t *a_i8;
    const float *a_sc;
    const int8_t *b_w8;
    const sycl::half *b_sc;
    float *lo_out;
    float *inj_out;
    uint32_t rows;
    uint32_t n;
    uint32_t k;
    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        esimd_dense_w8a8_32x32_impl<false, 32, true>{a_i8, a_sc, b_w8, b_sc, lo_out, inj_out, rows, n, k}(item);
    }
};

// ============================================================================
// Pair HC-Down: one complete 8x16 output per workgroup. Keep the SC32
// scale order and FP32 accumulation of the 32x32 kernel (no split K).
struct ik_hc8 {
    const int8_t *a_i8;
    const float *a_sc;
    const int8_t *b_w8;
    const sycl::half *b_sc;
    void *out;
    uint32_t rows, n, k;

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        const uint32_t nt = item.get_group(1);
        const uint32_t mt = item.get_group(0);
        const uint32_t sc_k = k / 32;
        simd<float, 128> c(0.f);
        for (uint32_t sg = 0; sg < sc_k; ++sg) {
            const size_t b = (size_t)nt * sc_k + sg;
            const size_t a = (size_t)mt * sc_k + sg;
            simd<int8_t, 512> w = block_load<int8_t, 512>(b_w8 + b * 512);
            simd<int8_t, 256> x = block_load<int8_t, 256>(a_i8 + a * 256);
            simd<int32_t, 128> acc(0);
            acc = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(acc, w, x);
            simd<float, 16> sb = block_load<sycl::half, 16>(b_sc + b * 16);
            simd<float, 8> sa = block_load<float, 8>(a_sc + a * 8);
            rescale_8x16(c, acc, sa, sb);
        }
        store_tile_8x16<false>(c, out, mt * 8, rows, nt * 16, n);
    }
};

// Dedicated M <= 8 (B4/B8 Decode) 8x16 XMX-DPAS Kernel (4-thread WG K-split):
//   Grid: [ceil(N/16), 1, 1], Local: [1, 4, 1] (4 ESIMD threads/WG, 2 KB SLM).
//   Zero wasted M-tiles (1 DPAS tile = 8 rows), 1/4th GRF of 32x32 prefill,
//   4x higher Xe-core occupancy on narrow matrices (hc_down, shexp, qkv_gate).
// ============================================================================
template <uint32_t SC_GROUP>
struct esimd_dense_w8a8_m8_impl {
    const int8_t *a_i8;
    const float *a_sc;
    const int8_t *b_w8;
    const sycl::half *b_sc;
    void *out;
    uint32_t rows;
    uint32_t n;
    uint32_t k;

    ESIMD_INLINE SYCL_ESIMD_FUNCTION void operator()(sycl::nd_item<2> item) const {
        slm_init<2048>();
        const uint32_t nt = item.get_group(1);    // Level Zero groupCountX
        const uint32_t ks = item.get_local_id(0); // Level Zero localY (0..3)
        const uint32_t n_tiles16 = (n + 15) >> 4;
        if (nt >= n_tiles16) return;

        const uint32_t k_tiles = k >> 5;
        constexpr uint32_t K_PER_SC = SC_GROUP / 32;
        const uint32_t sc_k = k / SC_GROUP;
        const uint32_t sg_per = (sc_k + 3) >> 2;
        const uint32_t sg_start = ks * sg_per;
        const uint32_t sg_end = (sg_start + sg_per < sc_k) ? (sg_start + sg_per) : sc_k;

        const size_t b_base = (size_t)nt * k_tiles * 512;
        const size_t bsc_base = (size_t)nt * sc_k * 16;

        simd<float, 128> c(0.f);
        for (uint32_t sg = sg_start; sg < sg_end; ++sg) {
            simd<int32_t, 128> acc_i(0);
            #pragma unroll
            for (uint32_t sub = 0; sub < K_PER_SC; ++sub) {
                const size_t kt = (size_t)sg * K_PER_SC + sub;
                simd<int8_t, 512> w = block_load<int8_t, 512>(b_w8 + b_base + kt * 512);
                simd<int8_t, 256> a = block_load<int8_t, 256>(a_i8 + kt * 256);
                acc_i = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(acc_i, w, a);
            }
            simd<float, 16> sb = block_load<sycl::half, 16>(b_sc + bsc_base + (size_t)sg * 16);
            simd<float, 8> sa = block_load<float, 8>(a_sc + (size_t)sg * 8);
            rescale_8x16(c, acc_i, sa, sb);
        }

        slm_block_store<float, 128>(ks * 512, c);
        fence<memory_kind::local, fence_flush_op::none, fence_scope::group>();
        barrier();
        if (ks == 0) {
            simd<float, 128> c0 = slm_block_load<float, 128>(0);
            simd<float, 128> c1 = slm_block_load<float, 128>(512);
            simd<float, 128> c2 = slm_block_load<float, 128>(1024);
            simd<float, 128> c3 = slm_block_load<float, 128>(1536);
            store_tile_8x16<false>((c0 + c1) + (c2 + c3), out, 0, rows, nt * 16, n);
        }
    }
};

#define DEF_DENSE_M8_KERNEL(NAME, SC_GROUP) \
struct NAME { \
    const int8_t *a_i8; \
    const float *a_sc; \
    const int8_t *b_w8; \
    const sycl::half *b_sc; \
    void *out; \
    uint32_t rows; \
    uint32_t n; \
    uint32_t k; \
    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL { \
        esimd_dense_w8a8_m8_impl<SC_GROUP>{a_i8, a_sc, b_w8, b_sc, out, rows, n, k}(item); \
    } \
};

DEF_DENSE_M8_KERNEL(ik_esimd_dense_w8a8_m8_f32, 128)
DEF_DENSE_M8_KERNEL(ik_esimd_dense_w8a8_m8_sc32_f32, 32)

// ============================================================================
// Neon: 0.000%-Gewichtsfehler Exact-Integer W8A8 (sc=32, asym -b_min*sum_x)
//       32x32 Output-Tile, float b_sc & b_min, a_sc[0..7]=sa, [8..15]=sum_x.
//       Grid: [ceil(N/32), ceil(rows/32), 1], Local: [1, 1, 1].
// ============================================================================
ESIMD_INLINE SYCL_ESIMD_FUNCTION void rescale_exact_8x16(
    simd<float, 128> &c,
    simd<int32_t, 128> acc_i,
    simd<float, 16> sa_sx,
    simd<float, 16> sb,
    simd<float, 16> mb
) {
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float sr = sa_sx[r];
        float sx = sa_sx[r + 8];
        c.select<16, 1>(r * 16) += simd<float, 16>(acc_i.select<16, 1>(r * 16)) * (sr * sb) - sx * mb;
    }
}

struct ik_esimd_dense_w8a8_exact_f32 {
    const int8_t *a_i8;
    const float *a_sc;
    const int8_t *b_w8;
    const float *b_sc;
    const float *b_min;
    void *out;
    uint32_t rows;
    uint32_t n;
    uint32_t k;

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        const uint32_t gx = item.get_group(1);
        const uint32_t gy = item.get_group(0);
        const uint32_t nx_tiles = (n + 31) >> 5;
        const uint32_t my_tiles = (rows + 31) >> 5;

        const uint32_t swz = 8;
        const uint32_t lin = gy * nx_tiles + gx;
        const uint32_t grp_m = my_tiles / swz;
        const uint32_t full_tiles = grp_m * swz * nx_tiles;
        uint32_t my, nx;
        if (lin < full_tiles) {
            const uint32_t band = lin / (swz * nx_tiles);
            const uint32_t rem = lin - band * (swz * nx_tiles);
            nx = rem / swz;
            my = band * swz + (rem - nx * swz);
        } else {
            const uint32_t rem = lin - full_tiles;
            const uint32_t tail_m = my_tiles - grp_m * swz;
            nx = rem / tail_m;
            my = grp_m * swz + (rem - nx * tail_m);
        }

        const uint32_t m_tiles8 = (rows + 7) >> 3;
        const uint32_t n_tiles16 = (n + 15) >> 4;
        const uint32_t mt0 = my * 4;
        const uint32_t mt1 = (mt0 + 1 < m_tiles8) ? (mt0 + 1) : mt0;
        const uint32_t mt2 = (mt0 + 2 < m_tiles8) ? (mt0 + 2) : mt0;
        const uint32_t mt3 = (mt0 + 3 < m_tiles8) ? (mt0 + 3) : mt0;
        const uint32_t nt0 = nx * 2;
        const uint32_t nt1 = (nt0 + 1 < n_tiles16) ? (nt0 + 1) : nt0;

        const uint32_t k_tiles = k >> 5;
        const size_t a0_base = (size_t)mt0 * k_tiles * 256;
        const size_t a1_base = (size_t)mt1 * k_tiles * 256;
        const size_t a2_base = (size_t)mt2 * k_tiles * 256;
        const size_t a3_base = (size_t)mt3 * k_tiles * 256;

        const size_t asc0_base = (size_t)mt0 * k_tiles * 16;
        const size_t asc1_base = (size_t)mt1 * k_tiles * 16;
        const size_t asc2_base = (size_t)mt2 * k_tiles * 16;
        const size_t asc3_base = (size_t)mt3 * k_tiles * 16;

        const size_t b0_base = (size_t)nt0 * k_tiles * 512;
        const size_t b1_base = (size_t)nt1 * k_tiles * 512;
        const size_t bsc0_base = (size_t)nt0 * k_tiles * 16;
        const size_t bsc1_base = (size_t)nt1 * k_tiles * 16;

        simd<float, 128> c00(0.f), c01(0.f), c10(0.f), c11(0.f);
        simd<float, 128> c20(0.f), c21(0.f), c30(0.f), c31(0.f);

        for (uint32_t kt = 0; kt < k_tiles; ++kt) {
            simd<int8_t, 512> w0 = block_load<int8_t, 512>(b_w8 + b0_base + (size_t)kt * 512);
            simd<int8_t, 512> w1 = block_load<int8_t, 512>(b_w8 + b1_base + (size_t)kt * 512);

            simd<int8_t, 256> a0 = block_load<int8_t, 256>(a_i8 + a0_base + (size_t)kt * 256);
            simd<int32_t, 128> i00 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(0), w0, a0);
            simd<int32_t, 128> i01 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(0), w1, a0);

            simd<int8_t, 256> a1 = block_load<int8_t, 256>(a_i8 + a1_base + (size_t)kt * 256);
            simd<int32_t, 128> i10 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(0), w0, a1);
            simd<int32_t, 128> i11 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(0), w1, a1);

            simd<int8_t, 256> a2 = block_load<int8_t, 256>(a_i8 + a2_base + (size_t)kt * 256);
            simd<int32_t, 128> i20 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(0), w0, a2);
            simd<int32_t, 128> i21 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(0), w1, a2);

            simd<int8_t, 256> a3 = block_load<int8_t, 256>(a_i8 + a3_base + (size_t)kt * 256);
            simd<int32_t, 128> i30 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(0), w0, a3);
            simd<int32_t, 128> i31 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(0), w1, a3);

            simd<float, 16> sb0 = block_load<float, 16>(b_sc + bsc0_base + (size_t)kt * 16);
            simd<float, 16> sb1 = block_load<float, 16>(b_sc + bsc1_base + (size_t)kt * 16);
            simd<float, 16> mb0 = block_load<float, 16>(b_min + bsc0_base + (size_t)kt * 16);
            simd<float, 16> mb1 = block_load<float, 16>(b_min + bsc1_base + (size_t)kt * 16);

            simd<float, 16> sa0 = block_load<float, 16>(a_sc + asc0_base + (size_t)kt * 16);
            rescale_exact_8x16(c00, i00, sa0, sb0, mb0);
            rescale_exact_8x16(c01, i01, sa0, sb1, mb1);

            simd<float, 16> sa1 = block_load<float, 16>(a_sc + asc1_base + (size_t)kt * 16);
            rescale_exact_8x16(c10, i10, sa1, sb0, mb0);
            rescale_exact_8x16(c11, i11, sa1, sb1, mb1);

            simd<float, 16> sa2 = block_load<float, 16>(a_sc + asc2_base + (size_t)kt * 16);
            rescale_exact_8x16(c20, i20, sa2, sb0, mb0);
            rescale_exact_8x16(c21, i21, sa2, sb1, mb1);

            simd<float, 16> sa3 = block_load<float, 16>(a_sc + asc3_base + (size_t)kt * 16);
            rescale_exact_8x16(c30, i30, sa3, sb0, mb0);
            rescale_exact_8x16(c31, i31, sa3, sb1, mb1);
        }

        const uint32_t r0 = mt0 * 8;
        const uint32_t col0 = nt0 * 16;
        const uint32_t col1 = col0 + 16;
        store_tile_8x16<false>(c00, out, r0,      rows, col0, n);
        store_tile_8x16<false>(c01, out, r0,      rows, col1, n);
        store_tile_8x16<false>(c10, out, r0 + 8,  rows, col0, n);
        store_tile_8x16<false>(c11, out, r0 + 8,  rows, col1, n);
        store_tile_8x16<false>(c20, out, r0 + 16, rows, col0, n);
        store_tile_8x16<false>(c21, out, r0 + 16, rows, col1, n);
        store_tile_8x16<false>(c30, out, r0 + 24, rows, col0, n);
        store_tile_8x16<false>(c31, out, r0 + 24, rows, col1, n);
    }
};

// ============================================================================
// Neon: 0.000%-Gewichtsfehler Exact-Integer W8A16 (in-register int8 -> FP16
//       dequant + FP16 XMX-DPAS, ZERO per-32 accumulator rescales!).
//       Same b_w8 + float b_sc + float b_min; activations a_f16[mt, kt, 2][8][16].
//       Grid: [ceil(N/32), ceil(rows/32), 1], Local: [1, 1, 1].
// ============================================================================
ESIMD_INLINE SYCL_ESIMD_FUNCTION void unpack_w8_exact_to_f16_vnni(
    simd<int8_t, 512> w,
    simd<float, 16> sb,
    simd<float, 16> mb,
    simd<sycl::half, 256> &wf_lo,
    simd<sycl::half, 256> &wf_hi
) {
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int base = q * 64;
        const int kp0 = (2 * q) * 32;
        const int kp1 = (2 * q + 1) * 32;
        wf_lo.select<16, 2>(kp0 + 0) = simd<float, 16>(w.select<16, 4>(base + 0)) * sb - mb;
        wf_lo.select<16, 2>(kp0 + 1) = simd<float, 16>(w.select<16, 4>(base + 1)) * sb - mb;
        wf_lo.select<16, 2>(kp1 + 0) = simd<float, 16>(w.select<16, 4>(base + 2)) * sb - mb;
        wf_lo.select<16, 2>(kp1 + 1) = simd<float, 16>(w.select<16, 4>(base + 3)) * sb - mb;
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int base = (q + 4) * 64;
        const int kp0 = (2 * q) * 32;
        const int kp1 = (2 * q + 1) * 32;
        wf_hi.select<16, 2>(kp0 + 0) = simd<float, 16>(w.select<16, 4>(base + 0)) * sb - mb;
        wf_hi.select<16, 2>(kp0 + 1) = simd<float, 16>(w.select<16, 4>(base + 1)) * sb - mb;
        wf_hi.select<16, 2>(kp1 + 0) = simd<float, 16>(w.select<16, 4>(base + 2)) * sb - mb;
        wf_hi.select<16, 2>(kp1 + 1) = simd<float, 16>(w.select<16, 4>(base + 3)) * sb - mb;
    }
}

struct ik_esimd_dense_w8a16_exact_f32 {
    const sycl::half *a_f16;
    const int8_t *b_w8;
    const float *b_sc;
    const float *b_min;
    void *out;
    uint32_t rows;
    uint32_t n;
    uint32_t k;

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        const uint32_t gx = item.get_group(1);
        const uint32_t gy = item.get_group(0);
        const uint32_t nx_tiles = (n + 31) >> 5;
        const uint32_t my_tiles = (rows + 31) >> 5;

        const uint32_t swz = 8;
        const uint32_t lin = gy * nx_tiles + gx;
        const uint32_t grp_m = my_tiles / swz;
        const uint32_t full_tiles = grp_m * swz * nx_tiles;
        uint32_t my, nx;
        if (lin < full_tiles) {
            const uint32_t band = lin / (swz * nx_tiles);
            const uint32_t rem = lin - band * (swz * nx_tiles);
            nx = rem / swz;
            my = band * swz + (rem - nx * swz);
        } else {
            const uint32_t rem = lin - full_tiles;
            const uint32_t tail_m = my_tiles - grp_m * swz;
            nx = rem / tail_m;
            my = grp_m * swz + (rem - nx * tail_m);
        }

        const uint32_t m_tiles8 = (rows + 7) >> 3;
        const uint32_t n_tiles16 = (n + 15) >> 4;
        const uint32_t mt0 = my * 4;
        const uint32_t mt1 = (mt0 + 1 < m_tiles8) ? (mt0 + 1) : mt0;
        const uint32_t mt2 = (mt0 + 2 < m_tiles8) ? (mt0 + 2) : mt0;
        const uint32_t mt3 = (mt0 + 3 < m_tiles8) ? (mt0 + 3) : mt0;
        const uint32_t nt0 = nx * 2;
        const uint32_t nt1 = (nt0 + 1 < n_tiles16) ? (nt0 + 1) : nt0;

        const uint32_t k_tiles = k >> 5;
        const size_t a0_base = (size_t)mt0 * k_tiles * 256;
        const size_t a1_base = (size_t)mt1 * k_tiles * 256;
        const size_t a2_base = (size_t)mt2 * k_tiles * 256;
        const size_t a3_base = (size_t)mt3 * k_tiles * 256;

        const size_t b0_base = (size_t)nt0 * k_tiles * 512;
        const size_t b1_base = (size_t)nt1 * k_tiles * 512;
        const size_t bsc0_base = (size_t)nt0 * k_tiles * 16;
        const size_t bsc1_base = (size_t)nt1 * k_tiles * 16;

        simd<float, 128> c00(0.f), c01(0.f), c10(0.f), c11(0.f);
        simd<float, 128> c20(0.f), c21(0.f), c30(0.f), c31(0.f);

        for (uint32_t kt = 0; kt < k_tiles; ++kt) {
            simd<int8_t, 512> w0 = block_load<int8_t, 512>(b_w8 + b0_base + (size_t)kt * 512);
            simd<float, 16> sb0 = block_load<float, 16>(b_sc + bsc0_base + (size_t)kt * 16);
            simd<float, 16> mb0 = block_load<float, 16>(b_min + bsc0_base + (size_t)kt * 16);
            simd<sycl::half, 256> w0_lo, w0_hi;
            unpack_w8_exact_to_f16_vnni(w0, sb0, mb0, w0_lo, w0_hi);

            simd<int8_t, 512> w1 = block_load<int8_t, 512>(b_w8 + b1_base + (size_t)kt * 512);
            simd<float, 16> sb1 = block_load<float, 16>(b_sc + bsc1_base + (size_t)kt * 16);
            simd<float, 16> mb1 = block_load<float, 16>(b_min + bsc1_base + (size_t)kt * 16);
            simd<sycl::half, 256> w1_lo, w1_hi;
            unpack_w8_exact_to_f16_vnni(w1, sb1, mb1, w1_lo, w1_hi);

            const size_t ak = (size_t)kt * 256;
            simd<sycl::half, 128> a0_lo = block_load<sycl::half, 128>(a_f16 + a0_base + ak);
            simd<sycl::half, 128> a0_hi = block_load<sycl::half, 128>(a_f16 + a0_base + ak + 128);
            c00 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c00, w0_lo, a0_lo);
            c00 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c00, w0_hi, a0_hi);
            c01 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c01, w1_lo, a0_lo);
            c01 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c01, w1_hi, a0_hi);

            simd<sycl::half, 128> a1_lo = block_load<sycl::half, 128>(a_f16 + a1_base + ak);
            simd<sycl::half, 128> a1_hi = block_load<sycl::half, 128>(a_f16 + a1_base + ak + 128);
            c10 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c10, w0_lo, a1_lo);
            c10 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c10, w0_hi, a1_hi);
            c11 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c11, w1_lo, a1_lo);
            c11 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c11, w1_hi, a1_hi);

            simd<sycl::half, 128> a2_lo = block_load<sycl::half, 128>(a_f16 + a2_base + ak);
            simd<sycl::half, 128> a2_hi = block_load<sycl::half, 128>(a_f16 + a2_base + ak + 128);
            c20 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c20, w0_lo, a2_lo);
            c20 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c20, w0_hi, a2_hi);
            c21 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c21, w1_lo, a2_lo);
            c21 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c21, w1_hi, a2_hi);

            simd<sycl::half, 128> a3_lo = block_load<sycl::half, 128>(a_f16 + a3_base + ak);
            simd<sycl::half, 128> a3_hi = block_load<sycl::half, 128>(a_f16 + a3_base + ak + 128);
            c30 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c30, w0_lo, a3_lo);
            c30 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c30, w0_hi, a3_hi);
            c31 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c31, w1_lo, a3_lo);
            c31 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c31, w1_hi, a3_hi);
        }

        const uint32_t r0 = mt0 * 8;
        const uint32_t col0 = nt0 * 16;
        const uint32_t col1 = col0 + 16;
        store_tile_8x16<false>(c00, out, r0,      rows, col0, n);
        store_tile_8x16<false>(c01, out, r0,      rows, col1, n);
        store_tile_8x16<false>(c10, out, r0 + 8,  rows, col0, n);
        store_tile_8x16<false>(c11, out, r0 + 8,  rows, col1, n);
        store_tile_8x16<false>(c20, out, r0 + 16, rows, col0, n);
        store_tile_8x16<false>(c21, out, r0 + 16, rows, col1, n);
        store_tile_8x16<false>(c30, out, r0 + 24, rows, col0, n);
        store_tile_8x16<false>(c31, out, r0 + 24, rows, col1, n);
    }
};

// ============================================================================
// Neon Rang 1: Fused `hc_up (W8A8, K=256, N=8192) + ik_hc_mix_inv8` in 1 kernel!
//   Eliminates:
//     - `prefill_pack_dense_a_w8a8(lo)` (-320 launches @ 16K)
//     - `g [rows, 8192]` DRAM write+read (-39.5 GiB FP16 / -79 GiB FP32 @ 16K)
//     - `ik_hc_mix_inv8` (-320 launches @ 16K)
//   Keeps `hc` 100% FP32; outputs `x_out [rows, 2048]` FP32 + optional `x8_out`/`x8sc_out`
//   in exact DPAS-A layout `[ceil(rows/8), 64, 256]` / `[ceil(rows/8), 16, 8]`.
//   Grid: [16 (2048/128), ceil(rows/8), 1], Local: [1, 1, 1], GRF=256.
// ============================================================================
// HC_FMT: 0 = FP32, 1 = BF16, 2 = IEEE FP16 (10-bit mantissa), 3 = normierter Strom in INT8 (Kacheln von hc_down),
// 4 = normierter Strom in FP16, Kacheln 8 x 16 (xn16 von ik_hc_update).
template <int HC_FMT>
struct esimd_hc_up_mix_w8a8_impl {
    const float *lo;
    const int8_t *b_w8;
    const sycl::half *b_sc;
    const void *hc;
    const float *nw;
    const float *inv;
    float *x_out;
    int8_t *x8_out;
    float *x8sc_out;
    uint32_t rows;
    sycl::half *x16_out; // x zusätzlich als FP16 in Kacheln 8 x 16 (Format von prefill_pack_a_f16), oder null

    ESIMD_INLINE SYCL_ESIMD_FUNCTION void operator()(sycl::nd_item<2> item) const {
        const uint32_t wg_x = item.get_group(1); // Level Zero groupCountX: 0..15
        const uint32_t wg_y = item.get_group(0); // Level Zero groupCountY
        const uint32_t wg_my = item.get_group_range(0);
        const uint32_t ly_sz = item.get_local_range(0);
        const uint32_t ly = item.get_local_id(0);
        const uint32_t m_tiles8 = (rows + 7) >> 3;
        if (wg_x >= 16 || wg_y >= wg_my) return;

        uint32_t mt, grp;
        if (ly_sz > 1) {
            // Multi-thread Xe-core L1-locality WG: ly_sz consecutive M-tiles share b_w8 (128 KiB) + nw_v in L1!
            grp = wg_x;
            mt = wg_y * ly_sz + ly;
        } else {
            // 2D L2 swizzle: 8 M-tiles (64 rows) per grp-strip so concurrent Xe-cores reuse b_w8 (131 KB) in L1/L2.
            constexpr uint32_t swz = 8;
            const uint32_t lin = wg_y * 16 + wg_x;
            const uint32_t grp_m = m_tiles8 / swz;
            const uint32_t full_tiles = grp_m * swz * 16;
            if (lin < full_tiles) {
                const uint32_t band = lin / (swz * 16);
                const uint32_t rem = lin - band * (swz * 16);
                grp = rem / swz;
                mt = band * swz + (rem - grp * swz);
            } else {
                const uint32_t rem = lin - full_tiles;
                const uint32_t tail_m = m_tiles8 - grp_m * swz;
                grp = rem / tail_m;
                mt = grp_m * swz + (rem - grp * tail_m);
            }
        }
        const uint32_t row0 = mt * 8;
        if (grp >= 16 || row0 >= rows) return;
        const uint32_t r_cnt = (rows - row0 < 8) ? (rows - row0) : 8;

        // 1. Load & quantize lo[row0..row0+r_cnt, 0..255] once in registers (reused 32x!).
        simd<int8_t, 256> a0(0), a1(0), a2(0), a3(0);
        simd<int8_t, 256> a4(0), a5(0), a6(0), a7(0);
        simd<float, 8> sa0(0.f), sa1(0.f);
        for (uint32_t r = 0; r < r_cnt; ++r) {
            const float *lp = lo + (size_t)(row0 + r) * 256;
            // Scale group 0: k = 0..127
            simd<float, 32> v0 = block_load<float, 32>(lp + 0);
            simd<float, 32> v1 = block_load<float, 32>(lp + 32);
            simd<float, 32> v2 = block_load<float, 32>(lp + 64);
            simd<float, 32> v3 = block_load<float, 32>(lp + 96);
            simd<float, 32> am0 = max(max(abs(v0), abs(v1)), max(abs(v2), abs(v3)));
            float mx0 = hmax<float>(am0);
            sa0[r] = mx0 * (1.0f / 127.0f);
            float iv0 = (mx0 > 1e-12f) ? (127.0f / mx0) : 0.0f;
            a0.select<32, 1>(r * 32) = rnde<float>(v0 * iv0);
            a1.select<32, 1>(r * 32) = rnde<float>(v1 * iv0);
            a2.select<32, 1>(r * 32) = rnde<float>(v2 * iv0);
            a3.select<32, 1>(r * 32) = rnde<float>(v3 * iv0);

            // Scale group 1: k = 128..255
            simd<float, 32> v4 = block_load<float, 32>(lp + 128);
            simd<float, 32> v5 = block_load<float, 32>(lp + 160);
            simd<float, 32> v6 = block_load<float, 32>(lp + 192);
            simd<float, 32> v7 = block_load<float, 32>(lp + 224);
            simd<float, 32> am1 = max(max(abs(v4), abs(v5)), max(abs(v6), abs(v7)));
            float mx1 = hmax<float>(am1);
            sa1[r] = mx1 * (1.0f / 127.0f);
            float iv1 = (mx1 > 1e-12f) ? (127.0f / mx1) : 0.0f;
            a4.select<32, 1>(r * 32) = rnde<float>(v4 * iv1);
            a5.select<32, 1>(r * 32) = rnde<float>(v5 * iv1);
            a6.select<32, 1>(r * 32) = rnde<float>(v6 * iv1);
            a7.select<32, 1>(r * 32) = rnde<float>(v7 * iv1);
        }

        // Cache inv[row0..row0+r_cnt, 0..3] in registers.
        simd<float, 32> inv_reg(0.f);
        if constexpr (HC_FMT < 3) {
            for (uint32_t r = 0; r < r_cnt; ++r) {
                inv_reg.select<4, 1>(r * 4) = block_load<float, 4>(inv + (size_t)(row0 + r) * 4);
            }
        }
        // HC_FMT 3: der normierte Strom als INT8 (Eingabe von hc_down), je Strom eine Kachel 8 x 32 samt Scale je Zeile.
        simd<int8_t, 256> xq[4];
        simd<float, 8> xqs[4];

        // 2. Compute 8 column sub-tiles (8 x 16 = 128 cols) across all 4 HC streams.
        simd<float, 128> mix_buf[8];
        simd<float, 8> row_mx(0.f);

        for (uint32_t sub = 0; sub < 8; ++sub) {
            const uint32_t col = grp * 128 + sub * 16;
            simd<float, 128> mix(0.f);
            if constexpr (HC_FMT == 3) {
                if ((sub & 1) == 0) {
                    #pragma unroll
                    for (uint32_t s = 0; s < 4; ++s) {
                        const size_t kt = (size_t)mt * 256 + (s * 2048 + col) / 32;
                        xq[s] = block_load<int8_t, 256>(reinterpret_cast<const int8_t *>(hc) + kt * 256);
                        xqs[s] = block_load<float, 8>(inv + kt * 8);
                    }
                }
            }

            #pragma unroll
            for (uint32_t s = 0; s < 4; ++s) {
                const uint32_t nt = s * 128 + grp * 8 + sub;
                const size_t b_base = (size_t)nt * 8 * 512;
                const size_t bsc_base = (size_t)nt * 2 * 16;

                // Issue first-half weight loads + scale
                simd<int8_t, 512> w0 = block_load<int8_t, 512>(b_w8 + b_base + 0 * 512);
                simd<int8_t, 512> w1 = block_load<int8_t, 512>(b_w8 + b_base + 1 * 512);
                simd<int8_t, 512> w2 = block_load<int8_t, 512>(b_w8 + b_base + 2 * 512);
                simd<int8_t, 512> w3 = block_load<int8_t, 512>(b_w8 + b_base + 3 * 512);
                simd<float, 16> sb0 = block_load<sycl::half, 16>(b_sc + bsc_base);

                simd<int32_t, 128> acc0(0);
                acc0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(acc0, w0, a0);
                acc0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(acc0, w1, a1);
                acc0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(acc0, w2, a2);
                acc0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(acc0, w3, a3);

                // Overlap second-half weight loads + nw_v with acc0 rescale
                simd<int8_t, 512> w4 = block_load<int8_t, 512>(b_w8 + b_base + 4 * 512);
                simd<int8_t, 512> w5 = block_load<int8_t, 512>(b_w8 + b_base + 5 * 512);
                simd<int8_t, 512> w6 = block_load<int8_t, 512>(b_w8 + b_base + 6 * 512);
                simd<int8_t, 512> w7 = block_load<int8_t, 512>(b_w8 + b_base + 7 * 512);
                simd<float, 16> sb1 = block_load<sycl::half, 16>(b_sc + bsc_base + 16);
                simd<float, 16> nw_v;
                if constexpr (HC_FMT < 3) nw_v = block_load<float, 16>(nw + (size_t)s * 2048 + col);

                simd<float, 128> g_val(0.f);
                rescale_8x16(g_val, acc0, sa0, sb0);

                // Issue all 8 HC row DRAM loads BEFORE acc1 DPAS+rescale to hide DRAM latency!
                simd<float, 128> hc_tile(0.f);
                if constexpr (HC_FMT == 4) {
                    hc_tile = simd<float, 128>(block_load<sycl::half, 128>(reinterpret_cast<const sycl::half *>(hc) + ((size_t)mt * 512 + (s * 2048 + col) / 16) * 128));
                }
                #pragma unroll
                for (uint32_t r = 0; r < r_cnt; ++r) {
                    if constexpr (HC_FMT == 4) {
                    } else if constexpr (HC_FMT == 3) {
                        hc_tile.select<16, 1>(r * 16) = xq[s].select<16, 1>(r * 32 + (sub & 1) * 16);
                    } else if constexpr (HC_FMT == 2) {
                        simd<sycl::half, 16> h16 = block_load<sycl::half, 16>(reinterpret_cast<const sycl::half *>(hc) + (size_t)(row0 + r) * 8192 + (size_t)s * 2048 + col);
                        hc_tile.select<16, 1>(r * 16) = simd<float, 16>(h16);
                    } else if constexpr (HC_FMT == 1) {
                        simd<uint16_t, 16> h16 = block_load<uint16_t, 16>(reinterpret_cast<const uint16_t *>(hc) + (size_t)(row0 + r) * 8192 + (size_t)s * 2048 + col);
                        simd<uint32_t, 16> hu = simd<uint32_t, 16>(h16) << 16;
                        hc_tile.select<16, 1>(r * 16) = hu.bit_cast_view<float>();
                    } else {
                        hc_tile.select<16, 1>(r * 16) = block_load<float, 16>(reinterpret_cast<const float *>(hc) + (size_t)(row0 + r) * 8192 + (size_t)s * 2048 + col);
                    }
                }

                simd<int32_t, 128> acc1(0);
                acc1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(acc1, w4, a4);
                acc1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(acc1, w5, a5);
                acc1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(acc1, w6, a6);
                acc1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(acc1, w7, a7);
                rescale_8x16(g_val, acc1, sa1, sb1);

                #pragma unroll
                for (uint32_t r = 0; r < r_cnt; ++r) {
                    simd<float, 16> gv = g_val.select<16, 1>(r * 16);
                    // Preserve 0-ULP OpenCL parity on the FP32 HC path; use fast native exp2+inv on FP16/BF16.
                    simd<float, 16> sg = (HC_FMT != 0)
                        ? sycl::ext::intel::esimd::inv(1.0f + exp2(gv * -1.4426950408889634f))
                        : sigmoid_ocl_exact(gv);
                    simd<float, 16> hcv = hc_tile.select<16, 1>(r * 16);
                    simd<float, 16> t;
                    if constexpr (HC_FMT == 3) {
                        t = hcv * float(xqs[s][r]);
                    } else if constexpr (HC_FMT == 4) {
                        t = hcv;
                    } else {
                        float inv_rs = inv_reg[r * 4 + s];
                        t = hcv * inv_rs;
                        t = t * nw_v;
                    }
                    simd<float, 16> prev = mix.select<16, 1>(r * 16);
                    mix.select<16, 1>(r * 16) = t * sg + prev;
                }
            }

            mix *= 0.25f;
            for (uint32_t r = 0; r < r_cnt; ++r) {
                simd<float, 16> xv = mix.select<16, 1>(r * 16);
                if (x_out != nullptr) {
                    block_store<float, 16>(x_out + (size_t)(row0 + r) * 2048 + col, xv);
                }
                float lm = hmax<float>(abs(xv));
                if (lm > row_mx[r]) row_mx[r] = lm;
            }
            mix_buf[sub] = mix;
            if (x16_out != nullptr) {
                simd<sycl::half, 128> h = mix;
                for (uint32_t r = r_cnt; r < 8; ++r) h.select<16, 1>(r * 16) = sycl::half(0);
                block_store<sycl::half, 128>(x16_out + ((size_t)mt * 128 + col / 16) * 128, h);
            }
        }

        // 3. Optional inline per-128 INT8 DPAS-A pack into x8_out + x8sc_out.
        if (x8_out != nullptr) {
            simd<float, 8> sc_out(0.f);
            simd<float, 8> iv_out(0.f);
            for (uint32_t r = 0; r < r_cnt; ++r) {
                float mx = row_mx[r];
                sc_out[r] = mx * (1.0f / 127.0f);
                iv_out[r] = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
            }
            block_store<float, 8>(x8sc_out + ((size_t)mt * 16 + grp) * 8, sc_out);

            #pragma unroll
            for (uint32_t pair = 0; pair < 4; ++pair) {
                simd<int8_t, 256> q_tile(0);
                for (uint32_t r = 0; r < r_cnt; ++r) {
                    float iv = iv_out[r];
                    q_tile.select<16, 1>(r * 32)      = rnde<float>(mix_buf[pair * 2].select<16, 1>(r * 16) * iv);
                    q_tile.select<16, 1>(r * 32 + 16) = rnde<float>(mix_buf[pair * 2 + 1].select<16, 1>(r * 16) * iv);
                }
                block_store<int8_t, 256>(x8_out + ((size_t)mt * 64 + grp * 4 + pair) * 256, q_tile);
            }
        }
    }
};

struct ik_esimd_hc_up_mix_w8a8 {
    const float *lo;
    const int8_t *b_w8;
    const sycl::half *b_sc;
    const void *hc;
    const float *nw;
    const float *inv;
    float *x_out;
    int8_t *x8_out;
    float *x8sc_out;
    uint32_t rows;
    sycl::half *x16_out;
    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        esimd_hc_up_mix_w8a8_impl<0>{lo, b_w8, b_sc, hc, nw, inv, x_out, x8_out, x8sc_out, rows, x16_out}(item);
    }
};

struct ik_esimd_hc_up_mix_w8a8_bf16 {
    const float *lo;
    const int8_t *b_w8;
    const sycl::half *b_sc;
    const void *hc;
    const float *nw;
    const float *inv;
    float *x_out;
    int8_t *x8_out;
    float *x8sc_out;
    uint32_t rows;
    sycl::half *x16_out;
    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        esimd_hc_up_mix_w8a8_impl<1>{lo, b_w8, b_sc, hc, nw, inv, x_out, x8_out, x8sc_out, rows, x16_out}(item);
    }
};

struct ik_esimd_hc_up_mix_w8a8_f16 {
    const float *lo;
    const int8_t *b_w8;
    const sycl::half *b_sc;
    const void *hc;
    const float *nw;
    const float *inv;
    float *x_out;
    int8_t *x8_out;
    float *x8sc_out;
    uint32_t rows;
    sycl::half *x16_out;
    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        esimd_hc_up_mix_w8a8_impl<2>{lo, b_w8, b_sc, hc, nw, inv, x_out, x8_out, x8sc_out, rows, x16_out}(item);
    }
};

// Mix aus dem normierten Strom in INT8 (hc = xn8, inv = xsc), der Strom selbst bleibt FP32.
struct ik_esimd_hc_up_mix_w8a8_xn8 {
    const float *lo;
    const int8_t *b_w8;
    const sycl::half *b_sc;
    const void *hc;
    const float *nw;
    const float *inv;
    float *x_out;
    int8_t *x8_out;
    float *x8sc_out;
    uint32_t rows;
    sycl::half *x16_out;
    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        esimd_hc_up_mix_w8a8_impl<3>{lo, b_w8, b_sc, hc, nw, inv, x_out, x8_out, x8sc_out, rows, x16_out}(item);
    }
};

// Mix aus dem normierten Strom in FP16 (hc = xn16), der Strom selbst bleibt FP32.
struct ik_esimd_hc_up_mix_w8a8_xn16 {
    const float *lo;
    const int8_t *b_w8;
    const sycl::half *b_sc;
    const void *hc;
    const float *nw;
    const float *inv;
    float *x_out;
    int8_t *x8_out;
    float *x8sc_out;
    uint32_t rows;
    sycl::half *x16_out;
    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        esimd_hc_up_mix_w8a8_impl<4>{lo, b_w8, b_sc, hc, nw, inv, x_out, x8_out, x8sc_out, rows, x16_out}(item);
    }
};

// ============================================================================
// Neon /goal 7500: Fused Shared-Expert Gate+Up+SiLU + Inline W8A8-A-Pack
//   Eliminates per layer:
//     - separate `up_sh` GEMM (-320 launches @ 32K)
//     - `ik_swiglu` (-320 launches @ 32K)
//     - `prefill_pack_dense_a_w8a8` for `down_sh` (-320 launches @ 32K)
//     - `sg [rows, 512]` + `su [rows, 512]` DRAM roundtrips (-10.2 GiB @ 32K!)
//   Reads `s.x8` + `s.x8sc` (K=2048, sc=128) and writes `out_i8` [m_tiles8, 16, 256]
//   + `out_sc` [m_tiles8, 4, 8] directly into `dense_a_scratch` for `mm_w8a8_packed(down_sh)`.
//   Grid: [4 (512/128), ceil(rows/8), 1], Local: [1, 1, 1], 2D L2 swizzle (swz=8).
// ============================================================================
struct ik_esimd_shexp_gu_swiglu_i8 {
    const int8_t *x8_i8;
    const float *x8_sc;
    const int8_t *bg_w8;
    const sycl::half *bg_sc;
    const int8_t *bu_w8;
    const sycl::half *bu_sc;
    int8_t *out_i8;
    float *out_sc;
    uint32_t rows;

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        const uint32_t gx = item.get_group(1); // 0..3 (4 scale groups of 128 cols = 512)
        const uint32_t gy = item.get_group(0); // 0..m_tiles8-1
        const uint32_t m_tiles8 = (rows + 7) >> 3;
        if (gx >= 4 || gy >= m_tiles8) return;

        constexpr uint32_t swz = 8;
        const uint32_t lin = gy * 4 + gx;
        const uint32_t grp_m = m_tiles8 / swz;
        const uint32_t full_tiles = grp_m * swz * 4;
        uint32_t mt, grp;
        if (lin < full_tiles) {
            const uint32_t band = lin / (swz * 4);
            const uint32_t rem = lin - band * (swz * 4);
            grp = rem / swz;
            mt = band * swz + (rem - grp * swz);
        } else {
            const uint32_t rem = lin - full_tiles;
            const uint32_t tail_m = m_tiles8 - grp_m * swz;
            grp = rem / tail_m;
            mt = grp_m * swz + (rem - grp * tail_m);
        }
        const uint32_t row0 = mt * 8;
        if (grp >= 4 || row0 >= rows) return;
        const uint32_t r_cnt = (rows - row0 < 8) ? (rows - row0) : 8;

        const size_t a_base = (size_t)mt * 64 * 256;
        const size_t asc_base = (size_t)mt * 16 * 8;

        simd<float, 128> out_buf[8];
        simd<float, 8> row_mx(0.f);

        for (uint32_t pair = 0; pair < 4; ++pair) {
            const uint32_t nt0 = grp * 8 + pair * 2;
            const uint32_t nt1 = nt0 + 1;
            const size_t b0_base = (size_t)nt0 * 64 * 512;
            const size_t b1_base = (size_t)nt1 * 64 * 512;
            const size_t bsc0_base = (size_t)nt0 * 16 * 16;
            const size_t bsc1_base = (size_t)nt1 * 16 * 16;

            simd<float, 128> g0(0.f), g1(0.f), u0(0.f), u1(0.f);
            for (uint32_t sg = 0; sg < 16; ++sg) {
                simd<int32_t, 128> ig0(0), ig1(0), iu0(0), iu1(0);
                #pragma unroll
                for (uint32_t sub = 0; sub < 4; ++sub) {
                    const size_t kt = (size_t)sg * 4 + sub;
                    simd<int8_t, 256> a = block_load<int8_t, 256>(x8_i8 + a_base + kt * 256);
                    simd<int8_t, 512> wg0 = block_load<int8_t, 512>(bg_w8 + b0_base + kt * 512);
                    simd<int8_t, 512> wg1 = block_load<int8_t, 512>(bg_w8 + b1_base + kt * 512);
                    ig0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(ig0, wg0, a);
                    ig1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(ig1, wg1, a);
                    simd<int8_t, 512> wu0 = block_load<int8_t, 512>(bu_w8 + b0_base + kt * 512);
                    simd<int8_t, 512> wu1 = block_load<int8_t, 512>(bu_w8 + b1_base + kt * 512);
                    iu0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(iu0, wu0, a);
                    iu1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(iu1, wu1, a);
                }
                simd<float, 8> sa = block_load<float, 8>(x8_sc + asc_base + (size_t)sg * 8);
                simd<float, 16> sbg0 = block_load<sycl::half, 16>(bg_sc + bsc0_base + (size_t)sg * 16);
                simd<float, 16> sbg1 = block_load<sycl::half, 16>(bg_sc + bsc1_base + (size_t)sg * 16);
                simd<float, 16> sbu0 = block_load<sycl::half, 16>(bu_sc + bsc0_base + (size_t)sg * 16);
                simd<float, 16> sbu1 = block_load<sycl::half, 16>(bu_sc + bsc1_base + (size_t)sg * 16);
                rescale_8x16(g0, ig0, sa, sbg0);
                rescale_8x16(g1, ig1, sa, sbg1);
                rescale_8x16(u0, iu0, sa, sbu0);
                rescale_8x16(u1, iu1, sa, sbu1);
            }

            // SiLU(gate) * up
            g0 = g0 * (1.0f / (1.0f + exp(-g0))) * u0;
            g1 = g1 * (1.0f / (1.0f + exp(-g1))) * u1;
            out_buf[pair * 2] = g0;
            out_buf[pair * 2 + 1] = g1;
            for (uint32_t r = 0; r < r_cnt; ++r) {
                simd<float, 16> r0 = g0.select<16, 1>(r * 16);
                simd<float, 16> r1 = g1.select<16, 1>(r * 16);
                simd<float, 16> am = max(abs(r0), abs(r1));
                float lm = hmax<float>(am);
                if (lm > row_mx[r]) row_mx[r] = lm;
            }
        }

        // Quantize per-128 directly into DPAS-A layout [m_tiles8, 16, 256] / [m_tiles8, 4, 8]
        simd<float, 8> sc_out(0.f), iv_out(0.f);
        for (uint32_t r = 0; r < r_cnt; ++r) {
            float mx = row_mx[r];
            sc_out[r] = mx * (1.0f / 127.0f);
            iv_out[r] = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
        }
        block_store<float, 8>(out_sc + ((size_t)mt * 4 + grp) * 8, sc_out);

        #pragma unroll
        for (uint32_t pair = 0; pair < 4; ++pair) {
            simd<int8_t, 256> q_tile(0);
            for (uint32_t r = 0; r < r_cnt; ++r) {
                float iv = iv_out[r];
                q_tile.select<16, 1>(r * 32)      = rnde<float>(out_buf[pair * 2].select<16, 1>(r * 16) * iv);
                q_tile.select<16, 1>(r * 32 + 16) = rnde<float>(out_buf[pair * 2 + 1].select<16, 1>(r * 16) * iv);
            }
            block_store<int8_t, 256>(out_i8 + ((size_t)mt * 16 + grp * 4 + pair) * 256, q_tile);
        }
    }
};

// ============================================================================
// Neon /goal 7500: 16-Row HC-Up + Mix + Inline x8 Pack (`IKARUS_HC_UP_M16=1`)
//   Processes 2 consecutive 8-row tiles (mt0, mt1 = 16 M-rows) per thread:
//   - 2x in-register reuse of b_w8 (131 KiB) + b_sc + nw_v on the 539 ms `d:hc_up` block!
//   - Half the WGs (4,096 instead of 8,192 @ 4K), 0-ULP bit-exact to 8-row version!
//   Grid: [16 (2048/128), ceil(rows/16), 1], Local: [1, 1, 1], 2D L2 swizzle (swz=8).
// ============================================================================
struct ik_esimd_hc_up_mix_w8a8_m16 {
    const float *lo;
    const int8_t *b_w8;
    const sycl::half *b_sc;
    const float *hc;
    const float *nw;
    const float *inv;
    float *x_out;
    int8_t *x8_out;
    float *x8sc_out;
    uint32_t rows;

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        const uint32_t gx = item.get_group(1); // 0..15
        const uint32_t gy = item.get_group(0); // 0..m_tiles16-1
        const uint32_t m_tiles16 = (rows + 15) >> 4;
        if (gx >= 16 || gy >= m_tiles16) return;

        constexpr uint32_t swz = 8;
        const uint32_t lin = gy * 16 + gx;
        const uint32_t grp_m = m_tiles16 / swz;
        const uint32_t full_tiles = grp_m * swz * 16;
        uint32_t m16, grp;
        if (lin < full_tiles) {
            const uint32_t band = lin / (swz * 16);
            const uint32_t rem = lin - band * (swz * 16);
            grp = rem / swz;
            m16 = band * swz + (rem - grp * swz);
        } else {
            const uint32_t rem = lin - full_tiles;
            const uint32_t tail_m = m_tiles16 - grp_m * swz;
            grp = rem / tail_m;
            m16 = grp_m * swz + (rem - grp * tail_m);
        }
        const uint32_t mt0 = m16 * 2;
        const uint32_t mt1 = mt0 + 1;
        const uint32_t row0 = mt0 * 8;
        const uint32_t row1 = mt1 * 8;
        if (grp >= 16 || row0 >= rows) return;
        const uint32_t r_cnt0 = (rows - row0 < 8) ? (rows - row0) : 8;
        const bool has1 = (row1 < rows);
        const uint32_t r_cnt1 = has1 ? ((rows - row1 < 8) ? (rows - row1) : 8) : 0;

        // 1. Quantize lo for mt0 & mt1 once in registers (reused 32x each!).
        simd<int8_t, 256> a0[8], a1[8];
        simd<float, 8> sa0_0(0.f), sa0_1(0.f), sa1_0(0.f), sa1_1(0.f);
        #pragma unroll
        for (int i = 0; i < 8; ++i) { a0[i] = int8_t(0); a1[i] = int8_t(0); }

        auto quant_lo = [&](uint32_t rbase, uint32_t rcnt, simd<int8_t, 256> (&ax)[8],
                            simd<float, 8> &s0, simd<float, 8> &s1) SYCL_ESIMD_FUNCTION {
            for (uint32_t r = 0; r < rcnt; ++r) {
                const float *lp = lo + (size_t)(rbase + r) * 256;
                simd<float, 32> v0 = block_load<float, 32>(lp + 0);
                simd<float, 32> v1 = block_load<float, 32>(lp + 32);
                simd<float, 32> v2 = block_load<float, 32>(lp + 64);
                simd<float, 32> v3 = block_load<float, 32>(lp + 96);
                float mx0 = hmax<float>(max(max(abs(v0), abs(v1)), max(abs(v2), abs(v3))));
                s0[r] = mx0 * (1.0f / 127.0f);
                float iv0 = (mx0 > 1e-12f) ? (127.0f / mx0) : 0.0f;
                ax[0].select<32, 1>(r * 32) = rnde<float>(v0 * iv0);
                ax[1].select<32, 1>(r * 32) = rnde<float>(v1 * iv0);
                ax[2].select<32, 1>(r * 32) = rnde<float>(v2 * iv0);
                ax[3].select<32, 1>(r * 32) = rnde<float>(v3 * iv0);

                simd<float, 32> v4 = block_load<float, 32>(lp + 128);
                simd<float, 32> v5 = block_load<float, 32>(lp + 160);
                simd<float, 32> v6 = block_load<float, 32>(lp + 192);
                simd<float, 32> v7 = block_load<float, 32>(lp + 224);
                float mx1 = hmax<float>(max(max(abs(v4), abs(v5)), max(abs(v6), abs(v7))));
                s1[r] = mx1 * (1.0f / 127.0f);
                float iv1 = (mx1 > 1e-12f) ? (127.0f / mx1) : 0.0f;
                ax[4].select<32, 1>(r * 32) = rnde<float>(v4 * iv1);
                ax[5].select<32, 1>(r * 32) = rnde<float>(v5 * iv1);
                ax[6].select<32, 1>(r * 32) = rnde<float>(v6 * iv1);
                ax[7].select<32, 1>(r * 32) = rnde<float>(v7 * iv1);
            }
        };
        quant_lo(row0, r_cnt0, a0, sa0_0, sa0_1);
        if (has1) quant_lo(row1, r_cnt1, a1, sa1_0, sa1_1);

        simd<float, 32> inv0(0.f), inv1(0.f);
        for (uint32_t r = 0; r < r_cnt0; ++r) inv0.select<4, 1>(r * 4) = block_load<float, 4>(inv + (size_t)(row0 + r) * 4);
        if (has1) {
            for (uint32_t r = 0; r < r_cnt1; ++r) inv1.select<4, 1>(r * 4) = block_load<float, 4>(inv + (size_t)(row1 + r) * 4);
        }

        // 2. Compute 8 column sub-tiles (128 cols), reusing b_w8 + b_sc + nw_v across BOTH mt0 & mt1!
        simd<float, 128> mix0_buf[8], mix1_buf[8];
        simd<float, 8> row_mx0(0.f), row_mx1(0.f);

        for (uint32_t sub = 0; sub < 8; ++sub) {
            const uint32_t col = grp * 128 + sub * 16;
            simd<float, 128> m0(0.f), m1(0.f);

            #pragma unroll
            for (uint32_t s = 0; s < 4; ++s) {
                const uint32_t nt = s * 128 + grp * 8 + sub;
                const size_t b_base = (size_t)nt * 8 * 512;
                const size_t bsc_base = (size_t)nt * 2 * 16;

                simd<int32_t, 128> acc0_0(0), acc1_0(0);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    simd<int8_t, 512> w = block_load<int8_t, 512>(b_w8 + b_base + k * 512);
                    acc0_0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(acc0_0, w, a0[k]);
                    if (has1) acc1_0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(acc1_0, w, a1[k]);
                }
                simd<float, 16> sb0 = block_load<sycl::half, 16>(b_sc + bsc_base);
                simd<float, 128> g0(0.f), g1(0.f);
                rescale_8x16(g0, acc0_0, sa0_0, sb0);
                if (has1) rescale_8x16(g1, acc1_0, sa1_0, sb0);

                simd<int32_t, 128> acc0_1(0), acc1_1(0);
                #pragma unroll
                for (int k = 4; k < 8; ++k) {
                    simd<int8_t, 512> w = block_load<int8_t, 512>(b_w8 + b_base + k * 512);
                    acc0_1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(acc0_1, w, a0[k]);
                    if (has1) acc1_1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(acc1_1, w, a1[k]);
                }
                simd<float, 16> sb1 = block_load<sycl::half, 16>(b_sc + bsc_base + 16);
                rescale_8x16(g0, acc0_1, sa0_1, sb1);
                if (has1) rescale_8x16(g1, acc1_1, sa1_1, sb1);

                simd<float, 16> nw_v = block_load<float, 16>(nw + (size_t)s * 2048 + col);
                for (uint32_t r = 0; r < r_cnt0; ++r) {
                    simd<float, 16> gv = g0.select<16, 1>(r * 16);
                    simd<float, 16> sg = 1.0f / (1.0f + exp(-gv));
                    simd<float, 16> hcv = block_load<float, 16>(hc + (size_t)(row0 + r) * 8192 + (size_t)s * 2048 + col);
                    float irs = inv0[r * 4 + s];
                    m0.select<16, 1>(r * 16) += (hcv * irs * nw_v) * sg;
                }
                if (has1) {
                    for (uint32_t r = 0; r < r_cnt1; ++r) {
                        simd<float, 16> gv = g1.select<16, 1>(r * 16);
                        simd<float, 16> sg = 1.0f / (1.0f + exp(-gv));
                        simd<float, 16> hcv = block_load<float, 16>(hc + (size_t)(row1 + r) * 8192 + (size_t)s * 2048 + col);
                        float irs = inv1[r * 4 + s];
                        m1.select<16, 1>(r * 16) += (hcv * irs * nw_v) * sg;
                    }
                }
            }

            m0 *= 0.25f;
            for (uint32_t r = 0; r < r_cnt0; ++r) {
                simd<float, 16> xv = m0.select<16, 1>(r * 16);
                block_store<float, 16>(x_out + (size_t)(row0 + r) * 2048 + col, xv);
                float lm = hmax<float>(abs(xv));
                if (lm > row_mx0[r]) row_mx0[r] = lm;
            }
            mix0_buf[sub] = m0;

            if (has1) {
                m1 *= 0.25f;
                for (uint32_t r = 0; r < r_cnt1; ++r) {
                    simd<float, 16> xv = m1.select<16, 1>(r * 16);
                    block_store<float, 16>(x_out + (size_t)(row1 + r) * 2048 + col, xv);
                    float lm = hmax<float>(abs(xv));
                    if (lm > row_mx1[r]) row_mx1[r] = lm;
                }
                mix1_buf[sub] = m1;
            }
        }

        if (x8_out != nullptr) {
            auto pack_x8 = [&](uint32_t mt, uint32_t rcnt, simd<float, 8> &rmx, simd<float, 128> (&mbuf)[8]) {
                simd<float, 8> sc_out(0.f), iv_out(0.f);
                for (uint32_t r = 0; r < rcnt; ++r) {
                    float mx = rmx[r];
                    sc_out[r] = mx * (1.0f / 127.0f);
                    iv_out[r] = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
                }
                block_store<float, 8>(x8sc_out + ((size_t)mt * 16 + grp) * 8, sc_out);
                #pragma unroll
                for (uint32_t pair = 0; pair < 4; ++pair) {
                    simd<int8_t, 256> q_tile(0);
                    for (uint32_t r = 0; r < rcnt; ++r) {
                        float iv = iv_out[r];
                        q_tile.select<16, 1>(r * 32)      = rnde<float>(mbuf[pair * 2].select<16, 1>(r * 16) * iv);
                        q_tile.select<16, 1>(r * 32 + 16) = rnde<float>(mbuf[pair * 2 + 1].select<16, 1>(r * 16) * iv);
                    }
                    block_store<int8_t, 256>(x8_out + ((size_t)mt * 64 + grp * 4 + pair) * 256, q_tile);
                }
            };
            pack_x8(mt0, r_cnt0, row_mx0, mix0_buf);
            if (has1) pack_x8(mt1, r_cnt1, row_mx1, mix1_buf);
        }
    }
};

void ikarus_instantiate_esimd_dense_kernels(sycl::queue &q) {
    sycl::nd_range<2> r({1, 1}, {1, 1});
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_hc8>(r, ik_hc8{}); });
    sycl::nd_range<2> r4({4, 1}, {4, 1});
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_dense_w8a8_f32>(r, ik_esimd_dense_w8a8_f32{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_dense_w8a8_f16>(r, ik_esimd_dense_w8a8_f16{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_hc_down48_f32>(r, ik_esimd_hc_down48_f32{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_dense_w8a8_sc32_f32>(r, ik_esimd_dense_w8a8_sc32_f32{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_dense_w8a8_sc32_f16>(r, ik_esimd_dense_w8a8_sc32_f16{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_dense_w8a8_m8_f32>(r4, ik_esimd_dense_w8a8_m8_f32{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_dense_w8a8_m8_sc32_f32>(r4, ik_esimd_dense_w8a8_m8_sc32_f32{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_dense_w8a8_exact_f32>(r, ik_esimd_dense_w8a8_exact_f32{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_dense_w8a16_exact_f32>(r, ik_esimd_dense_w8a16_exact_f32{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_hc_up_mix_w8a8>(r, ik_esimd_hc_up_mix_w8a8{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_hc_up_mix_w8a8_bf16>(r, ik_esimd_hc_up_mix_w8a8_bf16{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_hc_up_mix_w8a8_f16>(r, ik_esimd_hc_up_mix_w8a8_f16{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_hc_up_mix_w8a8_xn8>(r, ik_esimd_hc_up_mix_w8a8_xn8{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_hc_up_mix_w8a8_xn16>(r, ik_esimd_hc_up_mix_w8a8_xn16{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_hc_up_mix_w8a8_m16>(r, ik_esimd_hc_up_mix_w8a8_m16{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_shexp_gu_swiglu_i8>(r, ik_esimd_shexp_gu_swiglu_i8{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_hc_down_pre_sc32>(r, ik_esimd_hc_down_pre_sc32{}); });
}
