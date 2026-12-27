// Clean-Room OpenCL C 3.0 Routed-MoE-IQ-Experten-Kernel für Ikarus Decode auf Intel Arc Pro B70 (Xe2 / bmg-g31).
// Alle 6 Routed-MoE-Quantisierungstypen der Qwen4-35B-A3B IQ3_XXS GGUF-Quelle:
//   1. decode_moe_iq3_xxs_gemv (98 B / 256 Gewichte)
//   2. decode_moe_iq3_s_gemv   (110 B / 256 Gewichte)
//   3. decode_moe_iq2_xxs_gemv (66 B / 256 Gewichte)
//   4. decode_moe_iq2_xs_gemv  (74 B / 256 Gewichte)
//   5. decode_moe_iq2_s_gemv   (82 B / 256 Gewichte)
//   6. decode_moe_iq1_m_gemv   (56 B / 256 Gewichte)
//
// Alle Kernel:
// - lesen bitexakte GGUF-Blöcke direkt aus dem 1:1-VRAM-Spiegel (`ikarus-loader`),
// - lesen aktive Experten-IDs indirekt aus dem festen Gerätepuffer `top_ids[rows, 8]`
//   (100 % kompatibel mit geschlossenen Level-Zero-Replay-Command-Lists),
// - sind streng auf intel_reqd_sub_group_size(16), <= 128 GRF, 0 Spill, 0 SLM ausgelegt.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// Geroutete Experten je Zeile. Bei Flash-Next stehen in top_ids Plätze im VRAM-Pool, Einheit expert_stride_bytes.
#ifdef FLASH_NEXT
#define MOE_TOP 10u
#else
#define MOE_TOP 8u
#endif

#define OFF_KSIGNS_IQ2XS  0ul
#define OFF_IQ2XXS_GRID   128ul
#define OFF_IQ2XS_GRID    2176ul
#define OFF_IQ2S_GRID     6272ul
#define OFF_IQ3XXS_GRID   14464ul
#define OFF_IQ3S_GRID     15488ul
#define OFF_IQ1S_GRID     17536ul

// Hardware-FP16-Konvertierung statt Software-Schleife (Neon-2, #80).
inline float iq_f16_to_f32(ushort h) {
    return vload_half(0, (const __private half *)&h);
}

// Alle 6 IQ-Blockgrößen (56/66/74/82/98/110 B) sind 2-B-ausgerichtet -> 1 aligned ushort-Load.
inline ushort ld_u16_le(__global const uchar *p) {
    return *((__global const ushort *)p);
}

inline uint ld_u32_le(__global const uchar *p) {
    __global const ushort *p16 = (__global const ushort *)p;
    return (uint)p16[0] | ((uint)p16[1] << 16u);
}

// Hilfsfunktion: 8 unsigned grid-Bytes (ulong) * Vorzeichenmaske · float4[2] ohne extra Multiplikation (Neon-2).
inline float iq_dot8_u8(ulong g64, uchar signs, float4 a0, float4 a1) {
    const float v0 = (float)(g64 & 0xFFul);
    const float v1 = (float)((g64 >> 8u) & 0xFFul);
    const float v2 = (float)((g64 >> 16u) & 0xFFul);
    const float v3 = (float)((g64 >> 24u) & 0xFFul);
    const float v4 = (float)((g64 >> 32u) & 0xFFul);
    const float v5 = (float)((g64 >> 40u) & 0xFFul);
    const float v6 = (float)((g64 >> 48u) & 0xFFul);
    const float v7 = (float)(g64 >> 56u);

    float d = mad((signs & 0x01u) ? -v0 : v0, a0.s0,
              mad((signs & 0x02u) ? -v1 : v1, a0.s1,
              mad((signs & 0x04u) ? -v2 : v2, a0.s2,
                  ((signs & 0x08u) ? -v3 : v3) * a0.s3)));
    d = mad((signs & 0x10u) ? -v4 : v4, a1.s0,
        mad((signs & 0x20u) ? -v5 : v5, a1.s1,
        mad((signs & 0x40u) ? -v6 : v6, a1.s2,
        mad((signs & 0x80u) ? -v7 : v7, a1.s3, d))));
    return d;
}

// Hilfsfunktion für IQ3_XXS / IQ3_S: zwei uint-Grid-Wörter (je 4 Bytes) * Vorzeichenmaske · float4[2] (Neon-2).
inline float iq_dot8_u32x2(uint g1, uint g2, uchar signs, float4 a0, float4 a1) {
    const float v0 = (float)(g1 & 0xFFu);
    const float v1 = (float)((g1 >> 8u) & 0xFFu);
    const float v2 = (float)((g1 >> 16u) & 0xFFu);
    const float v3 = (float)(g1 >> 24u);
    const float v4 = (float)(g2 & 0xFFu);
    const float v5 = (float)((g2 >> 8u) & 0xFFu);
    const float v6 = (float)((g2 >> 16u) & 0xFFu);
    const float v7 = (float)(g2 >> 24u);

    float d = mad((signs & 0x01u) ? -v0 : v0, a0.s0,
              mad((signs & 0x02u) ? -v1 : v1, a0.s1,
              mad((signs & 0x04u) ? -v2 : v2, a0.s2,
                  ((signs & 0x08u) ? -v3 : v3) * a0.s3)));
    d = mad((signs & 0x10u) ? -v4 : v4, a1.s0,
        mad((signs & 0x20u) ? -v5 : v5, a1.s1,
        mad((signs & 0x40u) ? -v6 : v6, a1.s2,
        mad((signs & 0x80u) ? -v7 : v7, a1.s3, d))));
    return d;
}

// -----------------------------------------------------------------------------
// 1. IQ2_XXS Routed-MoE GEMV (66 B / 256 Gewichte)
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_moe_iq2_xxs_gemv(
    __global const uchar *weights,
    __global const float *act,
    __global const uint  *top_ids,
    __global const uchar *iq_tables,
    __global float       *out,
    const ulong expert_stride_bytes,
    const uint n_out,
    const uint k,
    const uint rows,
    const uint split_k,
    const uint act_per_expert
) {
    const uint n = get_group_id(0) * get_local_size(1) + get_local_id(1);
    const uint slot = get_group_id(1);
    const uint sp = get_group_id(2);
    const uint lane = get_sub_group_local_id();
    if (n >= n_out || slot >= MOE_TOP || sp >= split_k) return;

    __global const uchar *ksigns = iq_tables + OFF_KSIGNS_IQ2XS;
    __global const ulong *grid_tbl = (__global const ulong *)(iq_tables + OFF_IQ2XXS_GRID);

    const uint n_blocks = k >> 8u;
    const uint blk_per_sp = (n_blocks + split_k - 1u) / split_k;
    const uint b_start = sp * blk_per_sp;
    const uint b_end = min(b_start + blk_per_sp, n_blocks);
    const ulong row_bytes = (ulong)n_blocks * 66ul;

    for (uint r = 0u; r < rows; ++r) {
        const uint eid = top_ids[(ulong)r * MOE_TOP + slot];
        __global const uchar *w_row = weights + (ulong)eid * expert_stride_bytes + (ulong)n * row_bytes;
        __global const float *a_row = act + (act_per_expert ? ((ulong)r * MOE_TOP + slot) * (ulong)k : (ulong)r * (ulong)k);

        float acc = 0.0f;
        for (uint blk = b_start; blk < b_end; ++blk) {
            __global const uchar *bp = w_row + (ulong)blk * 66ul;
            const float d = iq_f16_to_f32(ld_u16_le(bp));
            const uint k_base = blk << 8u;

            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint g = lane + pass * 16u;
                const uint ib32 = g >> 2u;
                const uint l = g & 3u;
                const uint grid_idx = (uint)bp[2u + ib32 * 8u + l];
                const uint aux1 = ld_u32_le(bp + 2u + ib32 * 8u + 4u);
                const float db = d * (0.5f + (float)(aux1 >> 28u)) * 0.25f;
                const uchar signs = ksigns[(aux1 >> (7u * l)) & 127u];
                const ulong g64 = grid_tbl[grid_idx];
                const uint k0 = k_base + g * 8u;
                // 2x koaleszierte float4-Loads statt 8 Skalar-Loads (Neon-2).
                const float4 a0 = vload4(0, a_row + k0);
                const float4 a1 = vload4(1, a_row + k0);
                acc = mad(db, iq_dot8_u8(g64, signs, a0, a1), acc);
            }
        }
        const float sum = sub_group_reduce_add(acc);
        if (lane == 0u) {
            const ulong idx = (((ulong)sp * (ulong)rows + (ulong)r) * MOE_TOP + (ulong)slot) * (ulong)n_out + (ulong)n;
            out[idx] = sum;
        }
    }
}

// -----------------------------------------------------------------------------
// 2. IQ2_XS Routed-MoE GEMV (74 B / 256 Gewichte)
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_moe_iq2_xs_gemv(
    __global const uchar *weights,
    __global const float *act,
    __global const uint  *top_ids,
    __global const uchar *iq_tables,
    __global float       *out,
    const ulong expert_stride_bytes,
    const uint n_out,
    const uint k,
    const uint rows,
    const uint split_k,
    const uint act_per_expert
) {
    const uint n = get_group_id(0) * get_local_size(1) + get_local_id(1);
    const uint slot = get_group_id(1);
    const uint sp = get_group_id(2);
    const uint lane = get_sub_group_local_id();
    if (n >= n_out || slot >= MOE_TOP || sp >= split_k) return;

    __global const uchar *ksigns = iq_tables + OFF_KSIGNS_IQ2XS;
    __global const ulong *grid_tbl = (__global const ulong *)(iq_tables + OFF_IQ2XS_GRID);

    const uint n_blocks = k >> 8u;
    const uint blk_per_sp = (n_blocks + split_k - 1u) / split_k;
    const uint b_start = sp * blk_per_sp;
    const uint b_end = min(b_start + blk_per_sp, n_blocks);
    const ulong row_bytes = (ulong)n_blocks * 74ul;

    for (uint r = 0u; r < rows; ++r) {
        const uint eid = top_ids[(ulong)r * MOE_TOP + slot];
        __global const uchar *w_row = weights + (ulong)eid * expert_stride_bytes + (ulong)n * row_bytes;
        __global const float *a_row = act + (act_per_expert ? ((ulong)r * MOE_TOP + slot) * (ulong)k : (ulong)r * (ulong)k);

        float acc = 0.0f;
        for (uint blk = b_start; blk < b_end; ++blk) {
            __global const uchar *bp = w_row + (ulong)blk * 74ul;
            const float d = iq_f16_to_f32(ld_u16_le(bp));
            const uint k_base = blk << 8u;

            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint g = lane + pass * 16u;
                const uint ib32 = g >> 2u;
                const uint l = g & 3u;
                const ushort q16 = ld_u16_le(bp + 2u + g * 2u);
                const uchar sc_b = bp[66u + ib32];
                const uint sc_nib = (l < 2u) ? (uint)(sc_b & 0x0Fu) : (uint)(sc_b >> 4u);
                const float db = d * (0.5f + (float)sc_nib) * 0.25f;
                const ulong g64 = grid_tbl[q16 & 511u];
                const uchar signs = ksigns[q16 >> 9u];
                const uint k0 = k_base + g * 8u;
                // 2x koaleszierte float4-Loads statt 8 Skalar-Loads (Neon-2).
                const float4 a0 = vload4(0, a_row + k0);
                const float4 a1 = vload4(1, a_row + k0);
                acc = mad(db, iq_dot8_u8(g64, signs, a0, a1), acc);
            }
        }
        const float sum = sub_group_reduce_add(acc);
        if (lane == 0u) {
            const ulong idx = (((ulong)sp * (ulong)rows + (ulong)r) * MOE_TOP + (ulong)slot) * (ulong)n_out + (ulong)n;
            out[idx] = sum;
        }
    }
}

// -----------------------------------------------------------------------------
// 3. IQ2_S Routed-MoE GEMV (82 B / 256 Gewichte)
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_moe_iq2_s_gemv(
    __global const uchar *weights,
    __global const float *act,
    __global const uint  *top_ids,
    __global const uchar *iq_tables,
    __global float       *out,
    const ulong expert_stride_bytes,
    const uint n_out,
    const uint k,
    const uint rows,
    const uint split_k,
    const uint act_per_expert
) {
    const uint n = get_group_id(0) * get_local_size(1) + get_local_id(1);
    const uint slot = get_group_id(1);
    const uint sp = get_group_id(2);
    const uint lane = get_sub_group_local_id();
    if (n >= n_out || slot >= MOE_TOP || sp >= split_k) return;

    __global const ulong *grid_tbl = (__global const ulong *)(iq_tables + OFF_IQ2S_GRID);

    const uint n_blocks = k >> 8u;
    const uint blk_per_sp = (n_blocks + split_k - 1u) / split_k;
    const uint b_start = sp * blk_per_sp;
    const uint b_end = min(b_start + blk_per_sp, n_blocks);
    const ulong row_bytes = (ulong)n_blocks * 82ul;

    for (uint r = 0u; r < rows; ++r) {
        const uint eid = top_ids[(ulong)r * MOE_TOP + slot];
        __global const uchar *w_row = weights + (ulong)eid * expert_stride_bytes + (ulong)n * row_bytes;
        __global const float *a_row = act + (act_per_expert ? ((ulong)r * MOE_TOP + slot) * (ulong)k : (ulong)r * (ulong)k);

        float acc = 0.0f;
        for (uint blk = b_start; blk < b_end; ++blk) {
            __global const uchar *bp = w_row + (ulong)blk * 82ul;
            const float d = iq_f16_to_f32(ld_u16_le(bp));
            const uint k_base = blk << 8u;

            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint g = lane + pass * 16u;
                const uint ib32 = g >> 2u;
                const uint l = g & 3u;
                const uchar sc_b = bp[74u + ib32];
                const uint sc_nib = (l < 2u) ? (uint)(sc_b & 0x0Fu) : (uint)(sc_b >> 4u);
                const float dl = d * (0.5f + (float)sc_nib) * 0.25f;
                const uint grid_idx = (uint)bp[2u + g] | (((uint)bp[66u + ib32] << (8u - 2u * l)) & 0x300u);
                const uchar signs = bp[34u + g];
                const ulong g64 = grid_tbl[grid_idx];
                const uint k0 = k_base + g * 8u;
                // 2x koaleszierte float4-Loads statt 8 Skalar-Loads (Neon-2).
                const float4 a0 = vload4(0, a_row + k0);
                const float4 a1 = vload4(1, a_row + k0);
                acc = mad(dl, iq_dot8_u8(g64, signs, a0, a1), acc);
            }
        }
        const float sum = sub_group_reduce_add(acc);
        if (lane == 0u) {
            const ulong idx = (((ulong)sp * (ulong)rows + (ulong)r) * MOE_TOP + (ulong)slot) * (ulong)n_out + (ulong)n;
            out[idx] = sum;
        }
    }
}

// -----------------------------------------------------------------------------
// 4. IQ3_XXS Routed-MoE GEMV (98 B / 256 Gewichte)
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_moe_iq3_xxs_gemv(
    __global const uchar *weights,
    __global const float *act,
    __global const uint  *top_ids,
    __global const uchar *iq_tables,
    __global float       *out,
    const ulong expert_stride_bytes,
    const uint n_out,
    const uint k,
    const uint rows,
    const uint split_k,
    const uint act_per_expert
) {
    const uint n = get_group_id(0) * get_local_size(1) + get_local_id(1);
    const uint slot = get_group_id(1);
    const uint sp = get_group_id(2);
    const uint lane = get_sub_group_local_id();
    if (n >= n_out || slot >= MOE_TOP || sp >= split_k) return;

    __global const uchar *ksigns = iq_tables + OFF_KSIGNS_IQ2XS;
    __global const uint  *grid_tbl = (__global const uint *)(iq_tables + OFF_IQ3XXS_GRID);

    const uint n_blocks = k >> 8u;
    const uint blk_per_sp = (n_blocks + split_k - 1u) / split_k;
    const uint b_start = sp * blk_per_sp;
    const uint b_end = min(b_start + blk_per_sp, n_blocks);
    const ulong row_bytes = (ulong)n_blocks * 98ul;

    for (uint r = 0u; r < rows; ++r) {
        const uint eid = top_ids[(ulong)r * MOE_TOP + slot];
        __global const uchar *w_row = weights + (ulong)eid * expert_stride_bytes + (ulong)n * row_bytes;
        __global const float *a_row = act + (act_per_expert ? ((ulong)r * MOE_TOP + slot) * (ulong)k : (ulong)r * (ulong)k);

        float acc = 0.0f;
        for (uint blk = b_start; blk < b_end; ++blk) {
            __global const uchar *bp = w_row + (ulong)blk * 98ul;
            const float d = iq_f16_to_f32(ld_u16_le(bp));
            const uint k_base = blk << 8u;

            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint g = lane + pass * 16u;
                const uint ib32 = g >> 2u;
                const uint l = g & 3u;
                const uint aux32 = ld_u32_le(bp + 66u + ib32 * 4u);
                const float db = d * (0.5f + (float)(aux32 >> 28u)) * 0.5f;
                const uchar signs = ksigns[(aux32 >> (7u * l)) & 127u];
                const ushort qpair = ((__global const ushort *)(bp + 2u))[g];
                const uint g1 = grid_tbl[qpair & 0xFFu];
                const uint g2 = grid_tbl[qpair >> 8u];
                const uint k0 = k_base + g * 8u;
                // 2x koaleszierte float4-Loads statt 8 Skalar-Loads (Neon-2).
                const float4 a0 = vload4(0, a_row + k0);
                const float4 a1 = vload4(1, a_row + k0);
                acc = mad(db, iq_dot8_u32x2(g1, g2, signs, a0, a1), acc);
            }
        }
        const float sum = sub_group_reduce_add(acc);
        if (lane == 0u) {
            const ulong idx = (((ulong)sp * (ulong)rows + (ulong)r) * MOE_TOP + (ulong)slot) * (ulong)n_out + (ulong)n;
            out[idx] = sum;
        }
    }
}

// -----------------------------------------------------------------------------
// 5. IQ3_S Routed-MoE GEMV (110 B / 256 Gewichte)
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_moe_iq3_s_gemv(
    __global const uchar *weights,
    __global const float *act,
    __global const uint  *top_ids,
    __global const uchar *iq_tables,
    __global float       *out,
    const ulong expert_stride_bytes,
    const uint n_out,
    const uint k,
    const uint rows,
    const uint split_k,
    const uint act_per_expert
) {
    const uint n = get_group_id(0) * get_local_size(1) + get_local_id(1);
    const uint slot = get_group_id(1);
    const uint sp = get_group_id(2);
    const uint lane = get_sub_group_local_id();
    if (n >= n_out || slot >= MOE_TOP || sp >= split_k) return;

    __global const uint *grid_tbl = (__global const uint *)(iq_tables + OFF_IQ3S_GRID);

    const uint n_blocks = k >> 8u;
    const uint blk_per_sp = (n_blocks + split_k - 1u) / split_k;
    const uint b_start = sp * blk_per_sp;
    const uint b_end = min(b_start + blk_per_sp, n_blocks);
    const ulong row_bytes = (ulong)n_blocks * 110ul;

    for (uint r = 0u; r < rows; ++r) {
        const uint eid = top_ids[(ulong)r * MOE_TOP + slot];
        __global const uchar *w_row = weights + (ulong)eid * expert_stride_bytes + (ulong)n * row_bytes;
        __global const float *a_row = act + (act_per_expert ? ((ulong)r * MOE_TOP + slot) * (ulong)k : (ulong)r * (ulong)k);

        float acc = 0.0f;
        for (uint blk = b_start; blk < b_end; ++blk) {
            __global const uchar *bp = w_row + (ulong)blk * 110ul;
            const float d = iq_f16_to_f32(ld_u16_le(bp));
            const uint k_base = blk << 8u;

            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint g = lane + pass * 16u;
                const uint ib32 = g >> 2u;
                const uint l = g & 3u;
                const uchar sc_b = bp[106u + (ib32 >> 1u)];
                const uint sc_nib = ((ib32 & 1u) == 0u) ? (uint)(sc_b & 0x0Fu) : (uint)(sc_b >> 4u);
                const float db = d * (float)(1u + 2u * sc_nib);
                const uint qh_b = (uint)bp[66u + ib32];
                const ushort qpair = ((__global const ushort *)(bp + 2u))[g];
                const uint idx1 = (uint)(qpair & 0xFFu) | ((qh_b << (8u - 2u * l)) & 256u);
                const uint idx2 = (uint)(qpair >> 8u)   | ((qh_b << (7u - 2u * l)) & 256u);
                const uchar signs = bp[74u + g];
                const uint g1 = grid_tbl[idx1];
                const uint g2 = grid_tbl[idx2];
                const uint k0 = k_base + g * 8u;
                // 2x koaleszierte float4-Loads statt 8 Skalar-Loads (Neon-2).
                const float4 a0 = vload4(0, a_row + k0);
                const float4 a1 = vload4(1, a_row + k0);
                acc = mad(db, iq_dot8_u32x2(g1, g2, signs, a0, a1), acc);
            }
        }
        const float sum = sub_group_reduce_add(acc);
        if (lane == 0u) {
            const ulong idx = (((ulong)sp * (ulong)rows + (ulong)r) * MOE_TOP + (ulong)slot) * (ulong)n_out + (ulong)n;
            out[idx] = sum;
        }
    }
}

// -----------------------------------------------------------------------------
// 6. IQ1_M Routed-MoE GEMV (56 B / 256 Gewichte)
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_moe_iq1_m_gemv(
    __global const uchar *weights,
    __global const float *act,
    __global const uint  *top_ids,
    __global const uchar *iq_tables,
    __global float       *out,
    const ulong expert_stride_bytes,
    const uint n_out,
    const uint k,
    const uint rows,
    const uint split_k,
    const uint act_per_expert
) {
    const uint n = get_group_id(0) * get_local_size(1) + get_local_id(1);
    const uint slot = get_group_id(1);
    const uint sp = get_group_id(2);
    const uint lane = get_sub_group_local_id();
    if (n >= n_out || slot >= MOE_TOP || sp >= split_k) return;

    __global const ulong *grid_tbl = (__global const ulong *)(iq_tables + OFF_IQ1S_GRID);

    const uint n_blocks = k >> 8u;
    const uint blk_per_sp = (n_blocks + split_k - 1u) / split_k;
    const uint b_start = sp * blk_per_sp;
    const uint b_end = min(b_start + blk_per_sp, n_blocks);
    const ulong row_bytes = (ulong)n_blocks * 56ul;

    for (uint r = 0u; r < rows; ++r) {
        const uint eid = top_ids[(ulong)r * MOE_TOP + slot];
        __global const uchar *w_row = weights + (ulong)eid * expert_stride_bytes + (ulong)n * row_bytes;
        __global const float *a_row = act + (act_per_expert ? ((ulong)r * MOE_TOP + slot) * (ulong)k : (ulong)r * (ulong)k);

        float acc = 0.0f;
        for (uint blk = b_start; blk < b_end; ++blk) {
            __global const uchar *bp = w_row + (ulong)blk * 56ul;
            const ulong sc64 = *((__global const ulong *)(bp + 48u));
            const ushort sc0 = (ushort)(sc64 & 0xFFFFul);
            const ushort sc1 = (ushort)((sc64 >> 16u) & 0xFFFFul);
            const ushort sc2 = (ushort)((sc64 >> 32u) & 0xFFFFul);
            const ushort sc3 = (ushort)(sc64 >> 48u);
            const ushort d_bits = (ushort)((sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u) | ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u));
            const float d = iq_f16_to_f32(d_bits);
            const uint k_base = blk << 8u;

            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint g = lane + pass * 16u;
                const uint ib32 = g >> 2u;
                const uint l = g & 3u;
                const ushort sc_w = (ushort)((sc64 >> ((ib32 >> 1u) * 16u)) & 0xFFFFul);
                const uint shift = 6u * (ib32 & 1u) + ((l >= 2u) ? 3u : 0u);
                const float dl = d * (float)(2u * ((sc_w >> shift) & 0x7u) + 1u);
                const uint qh_b = (uint)bp[32u + ib32 * 2u + (l >> 1u)];
                const uint idx = (uint)bp[g] | ((((l & 1u) == 0u) ? (qh_b << 8u) : (qh_b << 4u)) & 0x700u);
                const float delta = ((qh_b & (((l & 1u) == 0u) ? 0x08u : 0x80u)) != 0u) ? -0.125f : 0.125f;
                const ulong g64 = grid_tbl[idx];
                const uint k0 = k_base + g * 8u;
                // 2x koaleszierte float4-Loads statt 8 Skalar-Loads + gemeinsamer delta-Summenterm (Neon-2).
                const float4 a0 = vload4(0, a_row + k0);
                const float4 a1 = vload4(1, a_row + k0);
                float dot = mad((float)(char)(g64 & 0xFFul), a0.s0,
                            mad((float)(char)((g64 >> 8u) & 0xFFul), a0.s1,
                            mad((float)(char)((g64 >> 16u) & 0xFFul), a0.s2,
                                (float)(char)((g64 >> 24u) & 0xFFul) * a0.s3)));
                dot = mad((float)(char)((g64 >> 32u) & 0xFFul), a1.s0,
                      mad((float)(char)((g64 >> 40u) & 0xFFul), a1.s1,
                      mad((float)(char)((g64 >> 48u) & 0xFFul), a1.s2,
                      mad((float)(char)(g64 >> 56u), a1.s3, dot))));
                const float a_sum = (a0.s0 + a0.s1) + (a0.s2 + a0.s3) + (a1.s0 + a1.s1) + (a1.s2 + a1.s3);
                acc = mad(dl, mad(delta, a_sum, dot), acc);
            }
        }
        const float sum = sub_group_reduce_add(acc);
        if (lane == 0u) {
            const ulong idx = (((ulong)sp * (ulong)rows + (ulong)r) * MOE_TOP + (ulong)slot) * (ulong)n_out + (ulong)n;
            out[idx] = sum;
        }
    }
}

// -----------------------------------------------------------------------------
// 7. Q4_K Routed-MoE GEMV (144 B / 256 Gewichte) — MTP Block 40 (M3, 100 % GGUF-exakt)
//    Exakt dieselbe 11-Argument-Signatur wie decode_moe_iq*_gemv (`Proj::experts`).
//    `iq_tables` wird nicht genutzt (darf null sein).
// -----------------------------------------------------------------------------
inline void moe_q4_k_scale_min(const uchar sc_bytes[12], uint j, uchar *sc, uchar *m) {
    if (j < 4u) {
        *sc = sc_bytes[j] & 63u;
        *m  = sc_bytes[j + 4u] & 63u;
    } else {
        *sc = (sc_bytes[j + 4u] & 0x0Fu) | ((sc_bytes[j - 4u] >> 6u) << 4u);
        *m  = (sc_bytes[j + 4u] >> 4u)   | ((sc_bytes[j]      >> 6u) << 4u);
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_moe_q4_k_gemv(
    __global const uchar *weights,
    __global const float *act,
    __global const uint  *top_ids,
    __global const uchar *iq_tables,
    __global float       *out,
    const ulong expert_stride_bytes,
    const uint n_out,
    const uint k,
    const uint rows,
    const uint split_k,
    const uint act_per_expert
) {
    (void)iq_tables;
    const uint n = get_group_id(0) * get_local_size(1) + get_local_id(1);
    const uint slot = get_group_id(1);
    const uint sp = get_group_id(2);
    const uint lane = get_sub_group_local_id();
    if (n >= n_out || slot >= MOE_TOP || sp >= split_k) return;

    const uint n_blocks = k >> 8u;
    const uint blk_per_sp = (n_blocks + split_k - 1u) / split_k;
    const uint b_start = sp * blk_per_sp;
    const uint b_end = min(b_start + blk_per_sp, n_blocks);
    const ulong row_bytes = (ulong)n_blocks * 144ul;
    const uint l4 = (lane & 7u) * 4u;

    for (uint r = 0u; r < rows; ++r) {
        const uint e_id = top_ids[r * MOE_TOP + slot];
        __global const uchar *w_row = weights + (ulong)e_id * expert_stride_bytes + (ulong)n * row_bytes;
        __global const float *a_row = act + (ulong)(act_per_expert ? (r * MOE_TOP + slot) : r) * k;
        float acc = 0.0f;

        for (uint blk = b_start; blk < b_end; ++blk) {
            __global const uchar *bp = w_row + (ulong)blk * 144ul;
            const uint4 hdr = *((__global const uint4 *)bp);
            const float d = iq_f16_to_f32((ushort)(hdr.s0 & 0xFFFFu));
            const float dmin = iq_f16_to_f32((ushort)(hdr.s0 >> 16u));
            const uchar sc_bytes[12] = {
                (uchar)(hdr.s1 & 0xFFu), (uchar)((hdr.s1 >> 8u) & 0xFFu),
                (uchar)((hdr.s1 >> 16u) & 0xFFu), (uchar)(hdr.s1 >> 24u),
                (uchar)(hdr.s2 & 0xFFu), (uchar)((hdr.s2 >> 8u) & 0xFFu),
                (uchar)((hdr.s2 >> 16u) & 0xFFu), (uchar)(hdr.s2 >> 24u),
                (uchar)(hdr.s3 & 0xFFu), (uchar)((hdr.s3 >> 8u) & 0xFFu),
                (uchar)((hdr.s3 >> 16u) & 0xFFu), (uchar)(hdr.s3 >> 24u)
            };
            __global const uint *qs_u32 = (__global const uint *)(bp + 16u);
            const uint q32_0 = qs_u32[lane];
            const uint q32_1 = qs_u32[16u + lane];
            const uint k_base = blk << 8u;

            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint q32 = (pass == 0u) ? q32_0 : q32_1;
                const uint ig = pass * 2u + (lane >> 3u);
                uchar sc0, m0, sc1, m1;
                moe_q4_k_scale_min(sc_bytes, ig * 2u, &sc0, &m0);
                moe_q4_k_scale_min(sc_bytes, ig * 2u + 1u, &sc1, &m1);
                const float d0 = d * (float)sc0, mn0 = dmin * (float)m0;
                const float d1 = d * (float)sc1, mn1 = dmin * (float)m1;
                const uint k0 = k_base + ig * 64u + l4;
                const float4 a0 = vload4(0, a_row + k0);
                const float4 a1 = vload4(0, a_row + k0 + 32u);
                const uchar qb0 = (uchar)(q32 & 0xFFu);
                const uchar qb1 = (uchar)((q32 >> 8u) & 0xFFu);
                const uchar qb2 = (uchar)((q32 >> 16u) & 0xFFu);
                const uchar qb3 = (uchar)(q32 >> 24u);

                acc = mad(d0 * (float)(qb0 & 0x0Fu) - mn0, a0.s0, mad(d1 * (float)(qb0 >> 4u) - mn1, a1.s0, acc));
                acc = mad(d0 * (float)(qb1 & 0x0Fu) - mn0, a0.s1, mad(d1 * (float)(qb1 >> 4u) - mn1, a1.s1, acc));
                acc = mad(d0 * (float)(qb2 & 0x0Fu) - mn0, a0.s2, mad(d1 * (float)(qb2 >> 4u) - mn1, a1.s2, acc));
                acc = mad(d0 * (float)(qb3 & 0x0Fu) - mn0, a0.s3, mad(d1 * (float)(qb3 >> 4u) - mn1, a1.s3, acc));
            }
        }
        const float sum = sub_group_reduce_add(acc);
        if (lane == 0u) {
            const ulong idx = (((ulong)sp * (ulong)rows + (ulong)r) * MOE_TOP + (ulong)slot) * (ulong)n_out + (ulong)n;
            out[idx] = sum;
        }
    }
}

// -----------------------------------------------------------------------------
// 8. Q8_0 Routed-MoE GEMV (34 B / 32 Gewichte) — MTP Block 40 Q8_0-Gegenprobe
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_moe_q8_0_gemv(
    __global const uchar *weights,
    __global const float *act,
    __global const uint  *top_ids,
    __global const uchar *iq_tables,
    __global float       *out,
    const ulong expert_stride_bytes,
    const uint n_out,
    const uint k,
    const uint rows,
    const uint split_k,
    const uint act_per_expert
) {
    (void)iq_tables;
    const uint n = get_group_id(0) * get_local_size(1) + get_local_id(1);
    const uint slot = get_group_id(1);
    const uint sp = get_group_id(2);
    const uint lane = get_sub_group_local_id();
    if (n >= n_out || slot >= MOE_TOP || sp >= split_k) return;

    const uint n_blocks = k >> 5u;
    const uint blk_per_sp = (n_blocks + split_k - 1u) / split_k;
    const uint b_start = sp * blk_per_sp;
    const uint b_end = min(b_start + blk_per_sp, n_blocks);
    const ulong row_bytes = (ulong)n_blocks * 34ul;
    const uint l2 = lane * 2u;

    for (uint r = 0u; r < rows; ++r) {
        const uint e_id = top_ids[r * MOE_TOP + slot];
        __global const uchar *w_row = weights + (ulong)e_id * expert_stride_bytes + (ulong)n * row_bytes;
        __global const float *a_row = act + (ulong)(act_per_expert ? (r * MOE_TOP + slot) : r) * k;
        float acc = 0.0f;

        uint blk = b_start;
        for (; blk + 3u < b_end; blk += 4u) {
            __global const uchar *bp0 = w_row + (ulong)blk * 34ul;
            __global const uchar *bp1 = bp0 + 34u;
            __global const uchar *bp2 = bp0 + 68u;
            __global const uchar *bp3 = bp0 + 102u;
            const ushort d0b = *((__global const ushort *)bp0);
            const ushort d1b = *((__global const ushort *)bp1);
            const ushort d2b = *((__global const ushort *)bp2);
            const ushort d3b = *((__global const ushort *)bp3);
            const ushort q0p = ((__global const ushort *)(bp0 + 2u))[lane];
            const ushort q1p = ((__global const ushort *)(bp1 + 2u))[lane];
            const ushort q2p = ((__global const ushort *)(bp2 + 2u))[lane];
            const ushort q3p = ((__global const ushort *)(bp3 + 2u))[lane];
            const uint k0 = (blk << 5u) + l2;
            const float2 a0 = vload2(0, a_row + k0);
            const float2 a1 = vload2(0, a_row + k0 + 32u);
            const float2 a2 = vload2(0, a_row + k0 + 64u);
            const float2 a3 = vload2(0, a_row + k0 + 96u);
            acc = mad(iq_f16_to_f32(d0b), mad((float)(char)(q0p & 0xFFu), a0.s0, (float)(char)(q0p >> 8u) * a0.s1), acc);
            acc = mad(iq_f16_to_f32(d1b), mad((float)(char)(q1p & 0xFFu), a1.s0, (float)(char)(q1p >> 8u) * a1.s1), acc);
            acc = mad(iq_f16_to_f32(d2b), mad((float)(char)(q2p & 0xFFu), a2.s0, (float)(char)(q2p >> 8u) * a2.s1), acc);
            acc = mad(iq_f16_to_f32(d3b), mad((float)(char)(q3p & 0xFFu), a3.s0, (float)(char)(q3p >> 8u) * a3.s1), acc);
        }
        for (; blk < b_end; ++blk) {
            __global const uchar *bp = w_row + (ulong)blk * 34ul;
            const float d = iq_f16_to_f32(*((__global const ushort *)bp));
            const ushort q16 = ((__global const ushort *)(bp + 2u))[lane];
            const float2 a = vload2(0, a_row + (blk << 5u) + l2);
            acc = mad(d, mad((float)(char)(q16 & 0xFFu), a.s0, (float)(char)(q16 >> 8u) * a.s1), acc);
        }
        const float sum = sub_group_reduce_add(acc);
        if (lane == 0u) {
            const ulong idx = (((ulong)sp * (ulong)rows + (ulong)r) * MOE_TOP + (ulong)slot) * (ulong)n_out + (ulong)n;
            out[idx] = sum;
        }
    }
}

#ifdef FLASH_NEXT
// -----------------------------------------------------------------------------
// Flash-Next: IQ4_NL (18 B / 32) und Q2_0 (18 B / 64) für die Down-Experten (k = 640, nicht durch 256 teilbar),
// dazu dichte Projektionen für IQ3_S, IQ4_NL und Q2_0. Entpacken wie ikarus_decode::reference (bitgleich zu ggml).
// -----------------------------------------------------------------------------
__constant float IQ4NL_F[16] = {-127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f, 1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f};

// Ein Lane-Anteil einer Zeile: 16 Bytes je Block, ein Byte je Lane (niedriges Halbbyte = Wert l, hohes = l + 16).
inline float row_iq4_nl(__global const uchar *w, __global const float *a, __global const uchar *lut, uint k, uint lane) {
    (void)lut;
    float acc = 0.0f;
    const uint blocks = k >> 5u;
    for (uint b = 0u; b < blocks; ++b) {
        __global const uchar *bp = w + (ulong)b * 18ul;
        const uchar q = bp[2u + lane];
        const float d = iq_f16_to_f32(ld_u16_le(bp));
        __global const float *x = a + (b << 5u) + lane;
        acc = mad(d, mad(IQ4NL_F[q & 15u], x[0], IQ4NL_F[q >> 4u] * x[16]), acc);
    }
    return acc;
}

// 16 Bytes je Block, ein Byte je Lane = vier aufeinanderfolgende Werte (q - 1) * d.
inline float row_q2_0(__global const uchar *w, __global const float *a, __global const uchar *lut, uint k, uint lane) {
    (void)lut;
    float acc = 0.0f;
    const uint blocks = k >> 6u;
    for (uint b = 0u; b < blocks; ++b) {
        __global const uchar *bp = w + (ulong)b * 18ul;
        const uint q = bp[2u + lane];
        const float d = iq_f16_to_f32(ld_u16_le(bp));
        const float4 x = vload4(lane, a + (b << 6u));
        const float4 v = convert_float4((int4)(q & 3u, (q >> 2u) & 3u, (q >> 4u) & 3u, q >> 6u) - 1);
        acc = mad(d, dot(v, x), acc);
    }
    return acc;
}

inline float row_iq3_s(__global const uchar *w, __global const float *a_row, __global const uchar *lut, uint k, uint lane) {
    __global const uint *grid_tbl = (__global const uint *)(lut + OFF_IQ3S_GRID);
    float acc = 0.0f;
    const uint blocks = k >> 8u;
    for (uint blk = 0u; blk < blocks; ++blk) {
        __global const uchar *bp = w + (ulong)blk * 110ul;
            const float d = iq_f16_to_f32(ld_u16_le(bp));
            const uint k_base = blk << 8u;

            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint g = lane + pass * 16u;
                const uint ib32 = g >> 2u;
                const uint l = g & 3u;
                const uchar sc_b = bp[106u + (ib32 >> 1u)];
                const uint sc_nib = ((ib32 & 1u) == 0u) ? (uint)(sc_b & 0x0Fu) : (uint)(sc_b >> 4u);
                const float db = d * (float)(1u + 2u * sc_nib);
                const uint qh_b = (uint)bp[66u + ib32];
                const ushort qpair = ((__global const ushort *)(bp + 2u))[g];
                const uint idx1 = (uint)(qpair & 0xFFu) | ((qh_b << (8u - 2u * l)) & 256u);
                const uint idx2 = (uint)(qpair >> 8u)   | ((qh_b << (7u - 2u * l)) & 256u);
                const uchar signs = bp[74u + g];
                const uint g1 = grid_tbl[idx1];
                const uint g2 = grid_tbl[idx2];
                const uint k0 = k_base + g * 8u;
                // 2x koaleszierte float4-Loads statt 8 Skalar-Loads (Neon-2).
                const float4 a0 = vload4(0, a_row + k0);
                const float4 a1 = vload4(1, a_row + k0);
                acc = mad(db, iq_dot8_u32x2(g1, g2, signs, a0, a1), acc);
            }
        }
    return acc;
}

#define MOE_ROW_GEMV(NAME, ROW, ROW_BYTES)                                                                      \
__attribute__((intel_reqd_sub_group_size(16)))                                                                 \
__kernel void NAME(__global const uchar *weights, __global const float *act, __global const uint *top_ids,     \
                   __global const uchar *iq_tables, __global float *out, const ulong expert_stride_bytes,       \
                   const uint n_out, const uint k, const uint rows, const uint split_k, const uint act_per_expert) { \
    const uint n = get_group_id(0) * get_local_size(1) + get_local_id(1);                                       \
    const uint slot = get_group_id(1), lane = get_sub_group_local_id();                                        \
    if (n >= n_out || slot >= MOE_TOP || split_k != 1u) return;                                                \
    for (uint r = 0u; r < rows; ++r) {                                                                          \
        const ulong i = (ulong)r * MOE_TOP + slot;                                                              \
        const float sum = sub_group_reduce_add(ROW(weights + (ulong)top_ids[i] * expert_stride_bytes            \
            + (ulong)n * (ROW_BYTES), act + (act_per_expert ? i : (ulong)r) * k, iq_tables, k, lane));          \
        if (lane == 0u) out[i * n_out + n] = sum;                                                               \
    }                                                                                                           \
}
MOE_ROW_GEMV(decode_moe_iq4_nl_gemv, row_iq4_nl, (k >> 5u) * 18ul)
MOE_ROW_GEMV(decode_moe_q2_0_gemv, row_q2_0, (k >> 6u) * 18ul)

#define DENSE_ROW_GEMV(NAME, ROW, ROW_BYTES)                                                                    \
__attribute__((intel_reqd_sub_group_size(16)))                                                                 \
__kernel void NAME(__global const uchar *weights, __global const float *act, __global float *out,              \
                   const uint n_out, const uint k, const uint rows, __global const uchar *iq_tables) {          \
    const uint n = get_group_id(0) * get_local_size(1) + get_local_id(1), lane = get_sub_group_local_id();     \
    if (n >= n_out) return;                                                                                     \
    for (uint r = 0u; r < rows; ++r) {                                                                          \
        const float sum = sub_group_reduce_add(ROW(weights + (ulong)n * (ROW_BYTES), act + (ulong)r * k, iq_tables, k, lane)); \
        if (lane == 0u) out[(ulong)r * n_out + n] = sum;                                                        \
    }                                                                                                           \
}
DENSE_ROW_GEMV(decode_iq3_s_gemv, row_iq3_s, (k >> 8u) * 110ul)
DENSE_ROW_GEMV(decode_iq4_nl_gemv, row_iq4_nl, (k >> 5u) * 18ul)
DENSE_ROW_GEMV(decode_q2_0_gemv, row_q2_0, (k >> 6u) * 18ul)
#endif
