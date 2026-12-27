// One SIMD16 subgroup scores a tile of 16 complete groups for four adjacent queries.
// key layout [tile][128][16], zero-pad final tile. q layout [row][4][128].
// out [rows][tiles*16]. first is the absolute position of row zero.
// Neon-2: FP16-DPAS (2x 8x16 DPAS/k16: 4 rows x 4 heads packed into c0/c1 -> 4x K-reuse, 16 DPAS total!).
#ifndef HOST_CHECK
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif
// Engine keys are rounded once after RoPE. Standalone prefill and host checks
// accept FP32 buffers and retain the original conversion at the DPAS input.
#ifdef IK_INDEX_F16
typedef half index_key_t;
inline int index_pair(half a, half b) { return as_int((half2)(a, b)); }
inline half index_to_half(half a) { return a; }
#else
typedef float index_key_t;
#ifndef HOST_CHECK
inline int index_pair(float a, float b) { return as_int(convert_half2_rte((float2)(a, b))); }
inline half index_to_half(float a) { return convert_half_rte(a); }
#endif
#endif
#ifndef HOST_CHECK
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16,1,1)))
#endif
__kernel void index_scores(__global const index_key_t *keys, __global const float *q,
                           __global float *out, uint first, uint rows) {
    const uint g = get_global_id(0);
    const uint g0 = get_group_id(0) * 16u;
    const uint lane = get_local_id(0);
    const uint row = 4u * get_global_id(1);
    const uint stride = get_global_size(0);
    const uint last = min(row + 4u, rows);
    const uint g_lim = (first + last) / 4u;
    const size_t kbase = (size_t)(g0 >> 4u) * 2048ul + lane;
    float score[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#ifdef HOST_CHECK
    if (g < g_lim) {
        for (uint h = 0; h < 4; ++h) {
            float dot[4] = {0};
            for (uint d = 0; d < 128; ++d) {
                const float k = keys[kbase + d * 16];
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    if (row + j < last)
                        dot[j] = fma(k, q[((row+j)*4+h)*128+d], dot[j]);
                }
            }
            #pragma unroll
            for (uint j = 0; j < 4; ++j)
                score[j] += isfinite(dot[j]) ? fmax(dot[j],0.0f) : NAN;
        }
    }
#else
    if (g0 < g_lim) {
        float8 c0 = (float8)0.0f; // [row+0..3 h=0, row+0..3 h=1]
        float8 c1 = (float8)0.0f; // [row+0..3 h=2, row+0..3 h=3]
        const bool g_ok = (g < g_lim);
        #pragma unroll
        for (uint d0 = 0u; d0 < 128u; d0 += 16u) {
            int8 b;
            #pragma unroll
            for (uint p = 0u; p < 8u; ++p) {
                const index_key_t k0 = g_ok ? keys[kbase + (size_t)(d0 + 2u * p) * 16ul] : (index_key_t)0;
                const index_key_t k1 = g_ok ? keys[kbase + (size_t)(d0 + 2u * p + 1u) * 16ul] : (index_key_t)0;
                b[p] = index_pair(k0, k1);
            }
            half8 a0, a1;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const bool ok = (row + j < last);
                const size_t qb = (size_t)(row + j) * 512ul + d0 + lane;
                a0[j]      = ok ? convert_half_rte(q[qb])          : (half)0.0f;
                a0[j + 4u] = ok ? convert_half_rte(q[qb + 128ul])  : (half)0.0f;
                a1[j]      = ok ? convert_half_rte(q[qb + 256ul])  : (half)0.0f;
                a1[j + 4u] = ok ? convert_half_rte(q[qb + 384ul])  : (half)0.0f;
            }
            c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a0), b, c0);
            c1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a1), b, c1);
        }
        if (g_ok) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const float d0 = c0[j], d1 = c0[j + 4u], d2 = c1[j], d3 = c1[j + 4u];
                score[j] = (isfinite(d0) ? fmax(d0, 0.0f) : NAN)
                         + (isfinite(d1) ? fmax(d1, 0.0f) : NAN)
                         + (isfinite(d2) ? fmax(d2, 0.0f) : NAN)
                         + (isfinite(d3) ? fmax(d3, 0.0f) : NAN);
            }
        }
    }
#endif
    for (uint r = row; r < last; ++r)
        out[(size_t)r * stride + g] = g < (first + r + 1u) / 4u ? score[r - row] : -INFINITY;
}

// Neon-2 (Stufe 3, #515/#517): Batched Multi-Slot Index-Scores.
// Rechnet `rows` unabhängige Slots (je 1 Token an Position `firsts[r]` mit eigener `keys_ptrs[r]`)
// in 1 Start je Schicht. 1x 8x16 FP16-DPAS (Zeilen 0..3 = Köpfe 0..3) → 0 ULP bitgleich zu
// `index_scores` (rows=1) bei halber DPAS-Anzahl!
// Grid: [out_stride / 16, rows, 1], Local: [16, 1, 1].
#ifndef HOST_CHECK
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16,1,1)))
__kernel void index_scores_batch(__global const ulong *keys_ptrs, __global const float *q,
                                 __global float *out, __global const uint *firsts,
                                 uint rows, uint out_stride) {
    const uint g = get_global_id(0);
    const uint g0 = get_group_id(0) * 16u;
    const uint lane = get_local_id(0);
    const uint r = get_global_id(1);
    if (r >= rows || g >= out_stride) return;
    const uint g_lim = (firsts[r] + 1u) / 4u;
    const ulong kptr = keys_ptrs[r];
    if (g0 >= g_lim || kptr == 0ul) {
        out[(size_t)r * out_stride + g] = -INFINITY;
        return;
    }
    __global const index_key_t *keys = (__global const index_key_t *)(uintptr_t)kptr;
    const size_t kbase = (size_t)(g0 >> 4u) * 2048ul + lane;
    const bool g_ok = (g < g_lim);
    float8 c0 = (float8)0.0f;
    #pragma unroll
    for (uint d0 = 0u; d0 < 128u; d0 += 16u) {
        int8 b;
        #pragma unroll
        for (uint p = 0u; p < 8u; ++p) {
            const index_key_t k0 = g_ok ? keys[kbase + (size_t)(d0 + 2u * p) * 16ul] : (index_key_t)0;
            const index_key_t k1 = g_ok ? keys[kbase + (size_t)(d0 + 2u * p + 1u) * 16ul] : (index_key_t)0;
            b[p] = index_pair(k0, k1);
        }
        const size_t qb = (size_t)r * 512ul + d0 + lane;
        half8 a0 = (half8)(
            convert_half_rte(q[qb]),
            convert_half_rte(q[qb + 128ul]),
            convert_half_rte(q[qb + 256ul]),
            convert_half_rte(q[qb + 384ul]),
            (half)0.0f, (half)0.0f, (half)0.0f, (half)0.0f
        );
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a0), b, c0);
    }
    if (g_ok) {
        const float d0 = c0[0], d1 = c0[1], d2 = c0[2], d3 = c0[3];
        out[(size_t)r * out_stride + g] =
              (isfinite(d0) ? fmax(d0, 0.0f) : NAN)
            + (isfinite(d1) ? fmax(d1, 0.0f) : NAN)
            + (isfinite(d2) ? fmax(d2, 0.0f) : NAN)
            + (isfinite(d3) ? fmax(d3, 0.0f) : NAN);
    } else {
        out[(size_t)r * out_stride + g] = -INFINITY;
    }
}

// ============================================================================
// Neon-3 (Wave 5, #1222): 0-ULP opt-in Index-Scores (IKARUS_W5_INDEX=1)
//   - `index_scores_b1_fast`: B1-Spezialisierung (8 statt 16 DPAS) + unter IK_INDEX_F16
//     8x 512-B LSC-Block-Loads (`intel_sub_group_block_read8`) + `intel_sub_group_shuffle`
//     statt 128x `load.ugm.d16u32` (16x weniger Key-Loads, 0 ULP bitgleich zu `index_scores`).
//   - `index_scores_batch_fast`: identischer 512-B Block-Load-Pfad für B8 Multi-Slot.
// ============================================================================
#ifndef HOST_CHECK
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16,1,1)))
__kernel void index_scores_b1_fast(__global const index_key_t *keys, __global const float *q,
                                   __global float *out, uint first) {
    const uint g = get_global_id(0);
    const uint g0 = get_group_id(0) * 16u;
    const uint lane = get_local_id(0);
    const uint g_lim = (first + 1u) / 4u;
    if (g0 >= g_lim) {
        out[g] = -INFINITY;
        return;
    }
    const bool g_ok = (g < g_lim);
#ifdef IK_INDEX_F16
    const __global uint *kt = (const __global uint *)(keys + (size_t)(g0 >> 4u) * 2048ul);
    const uint src0 = lane >> 1u;
    const uint src1 = 8u + src0;
    const uint odd = lane & 1u;
#else
    const size_t kbase = (size_t)(g0 >> 4u) * 2048ul + lane;
#endif
    float8 c0 = (float8)0.0f;
    #pragma unroll
    for (uint d0 = 0u; d0 < 128u; d0 += 16u) {
        int8 b;
#ifdef IK_INDEX_F16
        // Neon-3: 1x 512-B Block-Load (16x16 half) statt 16x d16u32; Shuffle-Transponierung ist 0 ULP.
        const uint8 v = intel_sub_group_block_read8(kt + (size_t)d0 * 8ul);
        #pragma unroll
        for (uint p = 0u; p < 8u; ++p) {
            const uint w0 = intel_sub_group_shuffle(v[p], src0);
            const uint w1 = intel_sub_group_shuffle(v[p], src1);
            const uint pk = odd ? ((w0 >> 16u) | (w1 & 0xFFFF0000u))
                                : ((w0 & 0xFFFFu) | (w1 << 16u));
            b[p] = g_ok ? as_int(pk) : 0;
        }
#else
        #pragma unroll
        for (uint p = 0u; p < 8u; ++p) {
            const index_key_t k0 = g_ok ? keys[kbase + (size_t)(d0 + 2u * p) * 16ul] : (index_key_t)0;
            const index_key_t k1 = g_ok ? keys[kbase + (size_t)(d0 + 2u * p + 1u) * 16ul] : (index_key_t)0;
            b[p] = index_pair(k0, k1);
        }
#endif
        const size_t qb = (size_t)(d0 + lane);
        half8 a0 = (half8)(
            convert_half_rte(q[qb]),
            convert_half_rte(q[qb + 128ul]),
            convert_half_rte(q[qb + 256ul]),
            convert_half_rte(q[qb + 384ul]),
            (half)0.0f, (half)0.0f, (half)0.0f, (half)0.0f
        );
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a0), b, c0);
    }
    if (g_ok) {
        const float d0 = c0[0], d1 = c0[1], d2 = c0[2], d3 = c0[3];
        out[g] = (isfinite(d0) ? fmax(d0, 0.0f) : NAN)
               + (isfinite(d1) ? fmax(d1, 0.0f) : NAN)
               + (isfinite(d2) ? fmax(d2, 0.0f) : NAN)
               + (isfinite(d3) ? fmax(d3, 0.0f) : NAN);
    } else {
        out[g] = -INFINITY;
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16,1,1)))
__kernel void index_scores_batch_fast(__global const ulong *keys_ptrs, __global const float *q,
                                      __global float *out, __global const uint *firsts,
                                      uint rows, uint out_stride) {
    const uint g = get_global_id(0);
    const uint g0 = get_group_id(0) * 16u;
    const uint lane = get_local_id(0);
    const uint r = get_global_id(1);
    if (r >= rows || g >= out_stride) return;
    const uint g_lim = (firsts[r] + 1u) / 4u;
    const ulong kptr = keys_ptrs[r];
    if (g0 >= g_lim || kptr == 0ul) {
        out[(size_t)r * out_stride + g] = -INFINITY;
        return;
    }
    __global const index_key_t *keys = (__global const index_key_t *)(uintptr_t)kptr;
    const bool g_ok = (g < g_lim);
#ifdef IK_INDEX_F16
    const __global uint *kt = (const __global uint *)(keys + (size_t)(g0 >> 4u) * 2048ul);
    const uint src0 = lane >> 1u;
    const uint src1 = 8u + src0;
    const uint odd = lane & 1u;
#else
    const size_t kbase = (size_t)(g0 >> 4u) * 2048ul + lane;
#endif
    float8 c0 = (float8)0.0f;
    #pragma unroll
    for (uint d0 = 0u; d0 < 128u; d0 += 16u) {
        int8 b;
#ifdef IK_INDEX_F16
        // Neon-3: 1x 512-B Block-Load statt 16x d16u32 für B8 Multi-Slot, 0 ULP.
        const uint8 v = intel_sub_group_block_read8(kt + (size_t)d0 * 8ul);
        #pragma unroll
        for (uint p = 0u; p < 8u; ++p) {
            const uint w0 = intel_sub_group_shuffle(v[p], src0);
            const uint w1 = intel_sub_group_shuffle(v[p], src1);
            const uint pk = odd ? ((w0 >> 16u) | (w1 & 0xFFFF0000u))
                                : ((w0 & 0xFFFFu) | (w1 << 16u));
            b[p] = g_ok ? as_int(pk) : 0;
        }
#else
        #pragma unroll
        for (uint p = 0u; p < 8u; ++p) {
            const index_key_t k0 = g_ok ? keys[kbase + (size_t)(d0 + 2u * p) * 16ul] : (index_key_t)0;
            const index_key_t k1 = g_ok ? keys[kbase + (size_t)(d0 + 2u * p + 1u) * 16ul] : (index_key_t)0;
            b[p] = index_pair(k0, k1);
        }
#endif
        const size_t qb = (size_t)r * 512ul + d0 + lane;
        half8 a0 = (half8)(
            convert_half_rte(q[qb]),
            convert_half_rte(q[qb + 128ul]),
            convert_half_rte(q[qb + 256ul]),
            convert_half_rte(q[qb + 384ul]),
            (half)0.0f, (half)0.0f, (half)0.0f, (half)0.0f
        );
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a0), b, c0);
    }
    if (g_ok) {
        const float d0 = c0[0], d1 = c0[1], d2 = c0[2], d3 = c0[3];
        out[(size_t)r * out_stride + g] =
              (isfinite(d0) ? fmax(d0, 0.0f) : NAN)
            + (isfinite(d1) ? fmax(d1, 0.0f) : NAN)
            + (isfinite(d2) ? fmax(d2, 0.0f) : NAN)
            + (isfinite(d3) ? fmax(d3, 0.0f) : NAN);
    } else {
        out[(size_t)r * out_stride + g] = -INFINITY;
    }
}
#endif

// Neon-2: Multi-Subgroup SLM-Tiled Index-Scores fuer Prefill (rows >= 16).
// 8 Subgroups (WG 128) = 4 Zeilen-SGs (16 Zeilen) x 2 Key-Tile-SGs (32 Gruppen):
// 4x Key-Wiederverwendung und 2x Q-Wiederverwendung ueber 3 KB SLM, 0 ULP bitgleich zu index_scores.
// Grid: [ceil(stride / 32), ceil(rows / 16), 1], Local: [128, 1, 1].
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128,1,1)))
__kernel void index_scores_tiled(__global const index_key_t *keys, __global const float *q,
                                 __global float *out, uint first, uint rows, uint stride) {
    const uint lid = get_local_id(0);
    const uint sg = lid >> 4u;
    const uint lane = lid & 15u;
    const uint sg_r = sg >> 1u;
    const uint sg_g = sg & 1u;
    const uint g_tile0 = get_group_id(0) * 2u;
    const uint row0 = get_group_id(1) * 16u;
    const uint my_g_tile = g_tile0 + sg_g;
    const uint my_g = my_g_tile * 16u + lane;
    const uint my_row = row0 + sg_r * 4u;
    const uint my_last = min(my_row + 4u, rows);
    const uint wg_last = min(row0 + 16u, rows);
    const uint wg_g_lim = (first + wg_last) / 4u;

    if (g_tile0 * 16u >= wg_g_lim) {
        if (my_g < stride) {
            for (uint r = my_row; r < my_last; ++r)
                out[(size_t)r * stride + my_g] = -INFINITY;
        }
        return;
    }

    __local half s_k[2][16][16];
    __local half s_q[16][4][16];
    float8 c0 = (float8)0.0f;
    float8 c1 = (float8)0.0f;

    const uint load_tk = sg & 1u;
    const uint load_d0 = (sg >> 1u) * 4u;
    const uint load_kt = g_tile0 + load_tk;
    const uint load_kg = load_kt * 16u + lane;
    const bool load_kg_ok = (load_kg < wg_g_lim) && (load_kg < stride);
    const size_t load_kbase = (size_t)load_kt * 2048ul + lane;

    #pragma unroll
    for (uint d0 = 0u; d0 < 128u; d0 += 16u) {
        #pragma unroll
        for (uint dd = 0u; dd < 4u; ++dd) {
            const uint d = d0 + load_d0 + dd;
            s_k[load_tk][load_d0 + dd][lane] = load_kg_ok
                ? index_to_half(keys[load_kbase + (size_t)d * 16ul])
                : (half)0.0f;
        }
        #pragma unroll
        for (uint jr = 0u; jr < 2u; ++jr) {
            const uint lr = sg * 2u + jr;
            const uint r_idx = row0 + lr;
            const bool r_ok = (r_idx < rows);
            const size_t qb = (size_t)r_idx * 512ul + d0 + lane;
            s_q[lr][0][lane] = r_ok ? convert_half_rte(q[qb])          : (half)0.0f;
            s_q[lr][1][lane] = r_ok ? convert_half_rte(q[qb + 128ul])  : (half)0.0f;
            s_q[lr][2][lane] = r_ok ? convert_half_rte(q[qb + 256ul])  : (half)0.0f;
            s_q[lr][3][lane] = r_ok ? convert_half_rte(q[qb + 384ul])  : (half)0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        int8 b;
        #pragma unroll
        for (uint p = 0u; p < 8u; ++p) {
            b[p] = as_int((half2)(s_k[sg_g][2u * p][lane], s_k[sg_g][2u * p + 1u][lane]));
        }
        half8 a0, a1;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint lr = sg_r * 4u + j;
            a0[j]      = s_q[lr][0][lane];
            a0[j + 4u] = s_q[lr][1][lane];
            a1[j]      = s_q[lr][2][lane];
            a1[j + 4u] = s_q[lr][3][lane];
        }
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a0), b, c0);
        c1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a1), b, c1);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (my_g < stride) {
        const bool g_ok = (my_g < wg_g_lim);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint r = my_row + j;
            if (r < my_last) {
                float sc = -INFINITY;
                if (g_ok && my_g < (first + r + 1u) / 4u) {
                    const float d0 = c0[j], d1 = c0[j + 4u], d2 = c1[j], d3 = c1[j + 4u];
                    sc = (isfinite(d0) ? fmax(d0, 0.0f) : NAN)
                       + (isfinite(d1) ? fmax(d1, 0.0f) : NAN)
                       + (isfinite(d2) ? fmax(d2, 0.0f) : NAN)
                       + (isfinite(d3) ? fmax(d3, 0.0f) : NAN);
                }
                out[(size_t)r * stride + my_g] = sc;
            }
        }
    }
}

// Neon Rang 2: 32x64 SLM-Tiled Index-Scores fuer Prefill (rows >= 32, 0-ULP bitgleich zu index_scores).
// 16 Subgroups (WG 256) = 4 Zeilen-SGs (je 8 Zeilen = 2 Quads) x 4 Key-Tile-SGs (je 16 Gruppen = 64 Gruppen).
// 8x Key-Wiederverwendung (2x mehr als 16x32) und 4x Q-Wiederverwendung (2x mehr als 16x32) ueber 6 KiB SLM,
// 128 GRF, 0 Spills, volle Occupancy!
// Grid: [ceil(stride / 64), ceil(rows / 32), 1], Local: [256, 1, 1].
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256,1,1)))
__kernel void index_scores_tiled_32x64(__global const index_key_t *keys, __global const float *q,
                                       __global float *out, uint first, uint rows, uint stride) {
    const uint lid = get_local_id(0);
    const uint sg = lid >> 4u;
    const uint lane = lid & 15u;
    const uint sg_r = sg >> 2u;       // 0..3 (8 rows each = 2 quads)
    const uint sg_g = sg & 3u;        // 0..3 (16 keys each)
    const uint g_tile0 = get_group_id(0) * 4u;
    const uint row0 = get_group_id(1) * 32u;
    const uint my_g_tile = g_tile0 + sg_g;
    const uint my_g = my_g_tile * 16u + lane;
    const uint my_row0 = row0 + sg_r * 8u;
    const uint my_last = min(my_row0 + 8u, rows);
    const uint wg_last = min(row0 + 32u, rows);
    const uint wg_g_lim = (first + wg_last) / 4u;

    if (g_tile0 * 16u >= wg_g_lim) {
        if (my_g < stride) {
            for (uint r = my_row0; r < my_last; ++r)
                out[(size_t)r * stride + my_g] = -INFINITY;
        }
        return;
    }

    __local half s_k[4][16][16];      // 2 KiB
    __local half s_q[32][4][16];      // 4 KiB
    float8 c0_0 = (float8)0.0f, c1_0 = (float8)0.0f;
    float8 c0_1 = (float8)0.0f, c1_1 = (float8)0.0f;

    const uint load_tk = sg & 3u;
    const uint load_d0 = (sg >> 2u) * 4u;
    const uint load_kt = g_tile0 + load_tk;
    const uint load_kg = load_kt * 16u + lane;
    const bool load_kg_ok = (load_kg < wg_g_lim) && (load_kg < stride);
    const size_t load_kbase = (size_t)load_kt * 2048ul + lane;

    #pragma unroll
    for (uint d0 = 0u; d0 < 128u; d0 += 16u) {
        #pragma unroll
        for (uint dd = 0u; dd < 4u; ++dd) {
            const uint d = d0 + load_d0 + dd;
            s_k[load_tk][load_d0 + dd][lane] = load_kg_ok
                ? index_to_half(keys[load_kbase + (size_t)d * 16ul])
                : (half)0.0f;
        }
        #pragma unroll
        for (uint jr = 0u; jr < 2u; ++jr) {
            const uint lr = sg * 2u + jr;
            const uint r_idx = row0 + lr;
            const bool r_ok = (r_idx < rows);
            const size_t qb = (size_t)r_idx * 512ul + d0 + lane;
            s_q[lr][0][lane] = r_ok ? convert_half_rte(q[qb])          : (half)0.0f;
            s_q[lr][1][lane] = r_ok ? convert_half_rte(q[qb + 128ul])  : (half)0.0f;
            s_q[lr][2][lane] = r_ok ? convert_half_rte(q[qb + 256ul])  : (half)0.0f;
            s_q[lr][3][lane] = r_ok ? convert_half_rte(q[qb + 384ul])  : (half)0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        int8 b;
        #pragma unroll
        for (uint p = 0u; p < 8u; ++p) {
            b[p] = as_int((half2)(s_k[sg_g][2u * p][lane], s_k[sg_g][2u * p + 1u][lane]));
        }

        {
            half8 a0, a1;
            const uint lrb = sg_r * 8u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint lr = lrb + j;
                a0[j]      = s_q[lr][0][lane];
                a0[j + 4u] = s_q[lr][1][lane];
                a1[j]      = s_q[lr][2][lane];
                a1[j + 4u] = s_q[lr][3][lane];
            }
            c0_0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a0), b, c0_0);
            c1_0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a1), b, c1_0);
        }
        {
            half8 a0, a1;
            const uint lrb = sg_r * 8u + 4u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint lr = lrb + j;
                a0[j]      = s_q[lr][0][lane];
                a0[j + 4u] = s_q[lr][1][lane];
                a1[j]      = s_q[lr][2][lane];
                a1[j + 4u] = s_q[lr][3][lane];
            }
            c0_1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a0), b, c0_1);
            c1_1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a1), b, c1_1);
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (my_g < stride) {
        const bool g_ok = (my_g < wg_g_lim);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint r = my_row0 + j;
            if (r < my_last) {
                float sc = -INFINITY;
                if (g_ok && my_g < (first + r + 1u) / 4u) {
                    const float d0 = c0_0[j], d1 = c0_0[j + 4u], d2 = c1_0[j], d3 = c1_0[j + 4u];
                    sc = (isfinite(d0) ? fmax(d0, 0.0f) : NAN)
                       + (isfinite(d1) ? fmax(d1, 0.0f) : NAN)
                       + (isfinite(d2) ? fmax(d2, 0.0f) : NAN)
                       + (isfinite(d3) ? fmax(d3, 0.0f) : NAN);
                }
                out[(size_t)r * stride + my_g] = sc;
            }
        }
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint r = my_row0 + 4u + j;
            if (r < my_last) {
                float sc = -INFINITY;
                if (g_ok && my_g < (first + r + 1u) / 4u) {
                    const float d0 = c0_1[j], d1 = c0_1[j + 4u], d2 = c1_1[j], d3 = c1_1[j + 4u];
                    sc = (isfinite(d0) ? fmax(d0, 0.0f) : NAN)
                       + (isfinite(d1) ? fmax(d1, 0.0f) : NAN)
                       + (isfinite(d2) ? fmax(d2, 0.0f) : NAN)
                       + (isfinite(d3) ? fmax(d3, 0.0f) : NAN);
                }
                out[(size_t)r * stride + my_g] = sc;
            }
        }
    }
}
#endif
