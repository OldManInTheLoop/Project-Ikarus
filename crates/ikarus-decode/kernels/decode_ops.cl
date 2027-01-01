// Clean-room OpenCL C 3.0 Decode-Kernel für Intel Arc Pro B70 (bmg-g31, SIMD16, 0 Spill).
// DECODE-001: Alle Gewichts-Kernel lesen bitgleiche GGUF-Blöcke ohne gespeicherte Umquantisierung.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

inline float f16_bits_to_f32(ushort h) {
    return vload_half(0, (const __private half *)&h);
}

// -----------------------------------------------------------------------------
// 1. RMSNorm (SG16, 1 Workgroup = 1 Zeile, keine SLM-Nutzung)
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_rmsnorm_f32(
    __global const float *x,
    __global const float *w,
    __global float *y,
    const uint dim,
    const float eps
) {
    const uint row = get_group_id(0);
    const uint lane = get_sub_group_local_id();
    __global const float *xr = x + (ulong)row * dim;
    __global float *yr = y + (ulong)row * dim;

    float sum_sq = 0.0f;
    for (uint i = lane; i < dim; i += 16u) {
        float v = xr[i];
        sum_sq = mad(v, v, sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    const float inv_rms = rsqrt(sum_sq / (float)dim + eps);

    for (uint i = lane; i < dim; i += 16u) {
        yr[i] = xr[i] * inv_rms * w[i];
    }
}

// -----------------------------------------------------------------------------
// 2. Fused SwiGLU: out[i] = silu(gate[i]) * up[i]
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_swiglu_f32(
    __global const float *gate,
    __global const float *up,
    __global float *out,
    const uint total_elems
) {
    const uint idx = get_global_id(0);
    if (idx < total_elems) {
        float g = gate[idx];
        float silu = g / (1.0f + native_exp(-g));
        out[idx] = silu * up[idx];
    }
}

// -----------------------------------------------------------------------------
// 3. GDN-Einzelschritt mit striktem FP32-Zustand S[head][d_k][d_v]
//    Global: (d_v, n_heads, batch), Local: (16, 8, 1) -> 1 Head je Xe2-Core.
//    Korrektur #71/#80 (Neon-2): 16 k-Köpfe auf 32 v-Köpfe (k_head = h % n_k_heads)
//    und Q-Skalierung 1/sqrt(d_k) exakt wie ikarus-prefill/src/forward.rs::recurrent_cpu.
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_gdn_step_fp32(
    __global float *state,          // [batch, n_heads, d_k, d_v]
    __global const float *q,        // [batch, n_k_heads, d_k]
    __global const float *k,        // [batch, n_k_heads, d_k]
    __global const float *v,        // [batch, n_heads, d_v]
    __global const float *decay,    // [batch, n_heads]
    __global const float *beta,     // [batch, n_heads]
    __global float *out,            // [batch, n_heads, d_v]
    const uint d_k,
    const uint d_v,
    const uint n_heads,
    const uint n_k_heads
) {
    const uint j = (get_group_id(0) * get_local_size(1) + get_local_id(1)) * 16u + get_sub_group_local_id();
    const uint h = get_group_id(1);
    const uint b = get_group_id(2);
    if (j >= d_v || h >= n_heads || n_k_heads == 0u) return;

    const ulong bh = (ulong)b * n_heads + h;
    // Qwen4 GDN: 32 v-Köpfe teilen sich 16 q/k-Köpfe per Modulo (h % n_k_heads).
    const ulong bkh = (ulong)b * n_k_heads + (h % n_k_heads);
    __global float *S = state + bh * (ulong)d_k * (ulong)d_v;
    __global const float *qh = q + bkh * (ulong)d_k;
    __global const float *kh = k + bkh * (ulong)d_k;
    __global const float *vh = v + bh * (ulong)d_v;
    __global float *oh = out + bh * (ulong)d_v;

    const float dec = decay[bh];
    const float bet = beta[bh];
    const float q_scale = 1.0f / sqrt((float)d_k);

    // Pass 1: nur lesen (S bleibt im 256-KB-L1 des Xe2-Cores, 64 KB je Head!), v_pred = (dec * S)^T · k
    float v_pred = 0.0f;
    for (uint i = 0u; i < d_k; ++i) {
        const ulong idx = (ulong)i * d_v + j;
        v_pred = mad(S[idx] * dec, kh[i], v_pred);
    }

    // Pass 2: genau EIN Write auf S (S = dec*S + k*delta) + Ausgabe o = (S^T · q) / sqrt(d_k)
    const float delta = bet * (vh[j] - v_pred);
    float oj = 0.0f;
    for (uint i = 0u; i < d_k; ++i) {
        const ulong idx = (ulong)i * d_v + j;
        float s_new = mad(kh[i], delta, S[idx] * dec);
        S[idx] = s_new;
        oj = mad(s_new, qh[i], oj);
    }
    oh[j] = oj * q_scale;
}

// -----------------------------------------------------------------------------
// 4. Native GGUF Q5_K GEMV (B1..B4 in Registern, Split-K, SG16, 0 SLM)
//    GGUF block_q5_K: 256 Gewichte = 176 Bytes:
//      [0..2) d (f16), [2..4) dmin (f16), [4..16) scales[12], [16..48) qh[32], [48..176) qs[128]
//    Global: (16 * n_out, split_k, 1), Local: (16, 1, 1)
// -----------------------------------------------------------------------------
inline void decode_q5_k_scale_min(const uchar sc_bytes[12], uint j, uchar *sc, uchar *m) {
    if (j < 4u) {
        *sc = sc_bytes[j] & 63u;
        *m  = sc_bytes[j + 4u] & 63u;
    } else {
        *sc = (sc_bytes[j + 4u] & 0x0Fu) | ((sc_bytes[j - 4u] >> 6u) << 4u);
        *m  = (sc_bytes[j + 4u] >> 4u)   | ((sc_bytes[j]      >> 6u) << 4u);
    }
}

// The same per-block arithmetic is shared by B1 and independent decode rows.
static inline float independent_q5_k(__global const uchar *w_row, __global const float *act,
                                   uint lane, uint blk, float acc) {
    __global const uchar *bp = w_row + (ulong)blk * 176ul;
    // 176 B/Block ist 16-B-ausgerichtet: d, dmin und alle 12 Scale-Bytes in einem uint4-Load.
    const uint4 hdr = *((__global const uint4 *)bp);
    const float d = f16_bits_to_f32((ushort)(hdr.s0 & 0xFFFFu));
    const float dmin = f16_bits_to_f32((ushort)(hdr.s0 >> 16u));

    const uchar sc_bytes[12] = {
        (uchar)(hdr.s1 & 0xFFu), (uchar)((hdr.s1 >> 8u) & 0xFFu),
        (uchar)((hdr.s1 >> 16u) & 0xFFu), (uchar)(hdr.s1 >> 24u),
        (uchar)(hdr.s2 & 0xFFu), (uchar)((hdr.s2 >> 8u) & 0xFFu),
        (uchar)((hdr.s2 >> 16u) & 0xFFu), (uchar)(hdr.s2 >> 24u),
        (uchar)(hdr.s3 & 0xFFu), (uchar)((hdr.s3 >> 8u) & 0xFFu),
        (uchar)((hdr.s3 >> 16u) & 0xFFu), (uchar)(hdr.s3 >> 24u)
    };

    __global const uint *qh_u32 = (__global const uint *)(bp + 16u);
    __global const uint *qs_u32 = (__global const uint *)(bp + 48u);
    const uint h32 = qh_u32[lane & 7u];
    const uint q32_0 = qs_u32[lane];
    const uint q32_1 = qs_u32[16u + lane];
    const uint k_base = blk << 8u;
    const uint l4 = (lane & 7u) * 4u;

    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint q32 = (pass == 0u) ? q32_0 : q32_1;
        const uint ig = pass * 2u + (lane >> 3u);
        uchar sc0, m0, sc1, m1;
        decode_q5_k_scale_min(sc_bytes, ig * 2u, &sc0, &m0);
        decode_q5_k_scale_min(sc_bytes, ig * 2u + 1u, &sc1, &m1);
        const float d0 = d * (float)sc0;
        const float mn0 = dmin * (float)m0;
        const float d1 = d * (float)sc1;
        const float mn1 = dmin * (float)m1;
        const uint u1 = 1u << (ig * 2u);
        const uint u2 = 1u << (ig * 2u + 1u);
        const uint k0 = k_base + ig * 64u + l4;
        const float4 a0 = vload4(0, act + k0);
        const float4 a1 = vload4(0, act + k0 + 32u);

        const uchar qb0 = (uchar)(q32 & 0xFFu), hb0 = (uchar)(h32 & 0xFFu);
        const uchar qb1 = (uchar)((q32 >> 8u) & 0xFFu), hb1 = (uchar)((h32 >> 8u) & 0xFFu);
        const uchar qb2 = (uchar)((q32 >> 16u) & 0xFFu), hb2 = (uchar)((h32 >> 16u) & 0xFFu);
        const uchar qb3 = (uchar)(q32 >> 24u), hb3 = (uchar)(h32 >> 24u);

        acc = mad(d0 * (float)((qb0 & 0x0Fu) | ((hb0 & u1) ? 16u : 0u)) - mn0, a0.s0,
              mad(d1 * (float)((qb0 >> 4u)   | ((hb0 & u2) ? 16u : 0u)) - mn1, a1.s0, acc));
        acc = mad(d0 * (float)((qb1 & 0x0Fu) | ((hb1 & u1) ? 16u : 0u)) - mn0, a0.s1,
              mad(d1 * (float)((qb1 >> 4u)   | ((hb1 & u2) ? 16u : 0u)) - mn1, a1.s1, acc));
        acc = mad(d0 * (float)((qb2 & 0x0Fu) | ((hb2 & u1) ? 16u : 0u)) - mn0, a0.s2,
              mad(d1 * (float)((qb2 >> 4u)   | ((hb2 & u2) ? 16u : 0u)) - mn1, a1.s2, acc));
        acc = mad(d0 * (float)((qb3 & 0x0Fu) | ((hb3 & u1) ? 16u : 0u)) - mn0, a0.s3,
              mad(d1 * (float)((qb3 >> 4u)   | ((hb3 & u2) ? 16u : 0u)) - mn1, a1.s3, acc));
    }
    return acc;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_q5_k_gemv(
    __global const uchar *weights,  // [n_out, (k / 256) * 176]
    __global const float *act,      // [rows, k]
    __global float *out,            // [split_k, rows, n_out]
    const uint n_out,
    const uint k,
    const uint rows,
    const uint split_k
) {
    const uint n = (get_num_groups(2) > 1 ? get_group_id(2) : get_group_id(0)) * get_local_size(1) + get_local_id(1);
    const uint sp = get_group_id(1);
    const uint lane = get_sub_group_local_id();
    if (n >= n_out || sp >= split_k) return;

    const uint n_blocks = k >> 8u;
    const uint blk_per_sp = (n_blocks + split_k - 1u) / split_k;
    const uint b_start = sp * blk_per_sp;
    const uint b_end = min(b_start + blk_per_sp, n_blocks);
    const ulong row_bytes = (ulong)n_blocks * 176ul;
    __global const uchar *w_row = weights + (ulong)n * row_bytes;

    // Schneller B1-Pfad: 1x 16-B uint4-Header-Load + 2x 64-B uint-Loads für qs[128] + float4 für act (Neon-2)
    if (rows == 1u) {
        float acc = 0.0f;
        uint blk = b_start;
        for (; blk + 1u < b_end; blk += 2u) {
            if (blk + 2u < b_end) prefetch((__global const uchar *)(w_row + (ulong)(blk + 2u) * 176ul), 176);
            acc = independent_q5_k(w_row, act, lane, blk, acc);
            acc = independent_q5_k(w_row, act, lane, blk + 1u, acc);
        }
        if (blk < b_end) acc = independent_q5_k(w_row, act, lane, blk, acc);
        const float sum = sub_group_reduce_add(acc);
        if (lane == 0u) out[(ulong)sp * n_out + n] = sum;
        return;
    }
    if (get_num_groups(2) > 1 || rows <= 8u) {
        const uint rb = (rows <= 4u) ? 4u : 8u;
        const uint first = (get_num_groups(2) > 1) ? (get_group_id(0) * rb) : 0u;
        const uint r_rem = (rows > first) ? min(rb, rows - first) : 0u;
        if (r_rem == 0u) return;
        if (r_rem == 1u) {
            float acc = 0.0f;
            __global const float *ar = act + (ulong)first * k;
            uint blk = b_start;
            for (; blk + 1u < b_end; blk += 2u) {
                acc = independent_q5_k(w_row, ar, lane, blk, acc);
                acc = independent_q5_k(w_row, ar, lane, blk + 1u, acc);
            }
            if (blk < b_end) acc = independent_q5_k(w_row, ar, lane, blk, acc);
            const float sum = sub_group_reduce_add(acc);
            if (lane == 0u) out[((ulong)sp * rows + first) * n_out + n] = sum;
            return;
        }
        const uint l4 = (lane & 7u) * 4u;
        #define RUN_Q5K_BATCH(N) do { \
            float acc[N] = {0}; \
            const __global float *act0 = act + (ulong)first * k + l4; \
            for (uint blk = b_start; blk < b_end; ++blk) { \
                __global const uchar *bp = w_row + (ulong)blk * 176ul; \
                const uint4 hdr = *((__global const uint4 *)bp); \
                const float d = f16_bits_to_f32((ushort)(hdr.s0 & 0xFFFFu)); \
                const float dmin = f16_bits_to_f32((ushort)(hdr.s0 >> 16u)); \
                const uchar sc_bytes[12] = { \
                    (uchar)(hdr.s1 & 0xFFu), (uchar)((hdr.s1 >> 8u) & 0xFFu), \
                    (uchar)((hdr.s1 >> 16u) & 0xFFu), (uchar)(hdr.s1 >> 24u), \
                    (uchar)(hdr.s2 & 0xFFu), (uchar)((hdr.s2 >> 8u) & 0xFFu), \
                    (uchar)((hdr.s2 >> 16u) & 0xFFu), (uchar)(hdr.s2 >> 24u), \
                    (uchar)(hdr.s3 & 0xFFu), (uchar)((hdr.s3 >> 8u) & 0xFFu), \
                    (uchar)((hdr.s3 >> 16u) & 0xFFu), (uchar)(hdr.s3 >> 24u) \
                }; \
                __global const uint *qh_u32 = (__global const uint *)(bp + 16u); \
                __global const uint *qs_u32 = (__global const uint *)(bp + 48u); \
                const uint h32 = qh_u32[lane & 7u]; \
                const uint q32_0 = qs_u32[lane]; \
                const uint q32_1 = qs_u32[16u + lane]; \
                const uchar hb0 = (uchar)(h32 & 0xFFu), hb1 = (uchar)((h32 >> 8u) & 0xFFu); \
                const uchar hb2 = (uchar)((h32 >> 16u) & 0xFFu), hb3 = (uchar)(h32 >> 24u); \
                const uint k_base = blk << 8u; \
                _Pragma("unroll") \
                for (uint pass = 0u; pass < 2u; ++pass) { \
                    const uint q32 = (pass == 0u) ? q32_0 : q32_1; \
                    const uint ig = pass * 2u + (lane >> 3u); \
                    uchar sc0, m0, sc1, m1; \
                    decode_q5_k_scale_min(sc_bytes, ig * 2u, &sc0, &m0); \
                    decode_q5_k_scale_min(sc_bytes, ig * 2u + 1u, &sc1, &m1); \
                    const float d0 = d * (float)sc0, mn0 = dmin * (float)m0; \
                    const float d1 = d * (float)sc1, mn1 = dmin * (float)m1; \
                    const uint u1 = 1u << (ig * 2u), u2 = 1u << (ig * 2u + 1u); \
                    const uchar qb0 = (uchar)(q32 & 0xFFu), qb1 = (uchar)((q32 >> 8u) & 0xFFu); \
                    const uchar qb2 = (uchar)((q32 >> 16u) & 0xFFu), qb3 = (uchar)(q32 >> 24u); \
                    const float w00 = d0 * (float)((qb0 & 0x0Fu) | ((hb0 & u1) ? 16u : 0u)) - mn0; \
                    const float w10 = d1 * (float)((qb0 >> 4u)   | ((hb0 & u2) ? 16u : 0u)) - mn1; \
                    const float w01 = d0 * (float)((qb1 & 0x0Fu) | ((hb1 & u1) ? 16u : 0u)) - mn0; \
                    const float w11 = d1 * (float)((qb1 >> 4u)   | ((hb1 & u2) ? 16u : 0u)) - mn1; \
                    const float w02 = d0 * (float)((qb2 & 0x0Fu) | ((hb2 & u1) ? 16u : 0u)) - mn0; \
                    const float w12 = d1 * (float)((qb2 >> 4u)   | ((hb2 & u2) ? 16u : 0u)) - mn1; \
                    const float w03 = d0 * (float)((qb3 & 0x0Fu) | ((hb3 & u1) ? 16u : 0u)) - mn0; \
                    const float w13 = d1 * (float)((qb3 >> 4u)   | ((hb3 & u2) ? 16u : 0u)) - mn1; \
                    const uint k0 = k_base + ig * 64u; \
                    _Pragma("unroll") \
                    for (uint j = 0u; j < N; ++j) { \
                        const uint rj = (first + j < rows) ? j : (rows - 1u - first); \
                        __global const float *ar = act0 + (ulong)rj * k + k0; \
                        const float4 a0 = vload4(0, ar); \
                        const float4 a1 = vload4(0, ar + 32u); \
                        acc[j] = mad(w00, a0.s0, mad(w10, a1.s0, acc[j])); \
                        acc[j] = mad(w01, a0.s1, mad(w11, a1.s1, acc[j])); \
                        acc[j] = mad(w02, a0.s2, mad(w12, a1.s2, acc[j])); \
                        acc[j] = mad(w03, a0.s3, mad(w13, a1.s3, acc[j])); \
                    } \
                } \
            } \
            _Pragma("unroll") \
            for (uint j = 0u; j < N; ++j) { \
                const float sum = sub_group_reduce_add(acc[j]); \
                if (lane == 0u && j < r_rem) out[((ulong)sp * rows + first + j) * n_out + n] = sum; \
            } \
        } while (0)
        if (r_rem == 2u) { RUN_Q5K_BATCH(2u); }
        else if (r_rem == 3u) { RUN_Q5K_BATCH(3u); }
        else if (r_rem <= 4u) { RUN_Q5K_BATCH(4u); }
        else { RUN_Q5K_BATCH(8u); }
        #undef RUN_Q5K_BATCH
        return;
    }

    // Bis zu 4 Zeilen gleichzeitig über Register wiederverwenden (B2..B4 Decode/Verify).
    for (uint r0 = 0u; r0 < rows; r0 += 4u) {
        const uint r_cnt = min(4u, rows - r0);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (uint blk = b_start; blk < b_end; ++blk) {
            __global const uchar *bp = w_row + (ulong)blk * 176ul;
            const ushort d_bits = (ushort)bp[0] | ((ushort)bp[1] << 8u);
            const ushort dm_bits = (ushort)bp[2] | ((ushort)bp[3] << 8u);
            const float d = f16_bits_to_f32(d_bits);
            const float dmin = f16_bits_to_f32(dm_bits);

            uchar sc_bytes[12];
            #pragma unroll
            for (uint s = 0u; s < 12u; ++s) sc_bytes[s] = bp[4u + s];

            __global const uchar *qh = bp + 16u;
            __global const uchar *qs = bp + 48u;
            const uint k_base = blk << 8u;

            // 4 Supergruppen à 64 Gewichte; jede der 16 Lanes verarbeitet 2 Paare (l und l+16)
            for (uint ig = 0u; ig < 4u; ++ig) {
                uchar sc0, m0, sc1, m1;
                decode_q5_k_scale_min(sc_bytes, ig * 2u, &sc0, &m0);
                decode_q5_k_scale_min(sc_bytes, ig * 2u + 1u, &sc1, &m1);
                const float d0 = d * (float)sc0;
                const float mn0 = dmin * (float)m0;
                const float d1 = d * (float)sc1;
                const float mn1 = dmin * (float)m1;

                const uint u1 = 1u << (ig * 2u);
                const uint u2 = 1u << (ig * 2u + 1u);
                const uint q_off = ig * 32u;
                const uint k_off = k_base + ig * 64u;

                #pragma unroll
                for (uint half_i = 0u; half_i < 2u; ++half_i) {
                    const uint l = lane + half_i * 16u;
                    const uchar q_byte = qs[q_off + l];
                    const uchar h_byte = qh[l];
                    const float w0 = d0 * (float)((q_byte & 0x0Fu) | ((h_byte & u1) ? 16u : 0u)) - mn0;
                    const float w1 = d1 * (float)((q_byte >> 4u)   | ((h_byte & u2) ? 16u : 0u)) - mn1;

                    const uint k0 = k_off + l;
                    const uint k1 = k_off + 32u + l;
                    acc0 = mad(w0, act[(ulong)(r0 + 0u) * k + k0], mad(w1, act[(ulong)(r0 + 0u) * k + k1], acc0));
                    if (r_cnt > 1u) acc1 = mad(w0, act[(ulong)(r0 + 1u) * k + k0], mad(w1, act[(ulong)(r0 + 1u) * k + k1], acc1));
                    if (r_cnt > 2u) acc2 = mad(w0, act[(ulong)(r0 + 2u) * k + k0], mad(w1, act[(ulong)(r0 + 2u) * k + k1], acc2));
                    if (r_cnt > 3u) acc3 = mad(w0, act[(ulong)(r0 + 3u) * k + k0], mad(w1, act[(ulong)(r0 + 3u) * k + k1], acc3));
                }
            }
        }

        const float t0 = sub_group_reduce_add(acc0);
        const float t1 = sub_group_reduce_add(acc1);
        const float t2 = sub_group_reduce_add(acc2);
        const float t3 = sub_group_reduce_add(acc3);
        if (lane == 0u) {
            const ulong sp_off = (ulong)sp * (ulong)rows * (ulong)n_out;
            out[sp_off + (ulong)(r0 + 0u) * n_out + n] = t0;
            if (r_cnt > 1u) out[sp_off + (ulong)(r0 + 1u) * n_out + n] = t1;
            if (r_cnt > 2u) out[sp_off + (ulong)(r0 + 2u) * n_out + n] = t2;
            if (r_cnt > 3u) out[sp_off + (ulong)(r0 + 3u) * n_out + n] = t3;
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Native GGUF Q6_K GEMV (LM-Head 417 MB, B1..B4 in Registern, Split-K, SG16)
//    GGUF block_q6_K: 256 Gewichte = 210 Bytes:
//      [0..128) ql[128], [128..192) qh[64], [192..208) scales[16] (i8), [208..210) d (f16)
// -----------------------------------------------------------------------------
// The same per-block arithmetic is shared by B1 and independent decode rows.
static inline float independent_q6_k(__global const uchar *w_row, __global const float *act,
                                   uint lane, uint blk, float acc) {
    const uint l2 = lane * 2u;
    const uint is = lane >> 3u; // 0 (lane<8) oder 1 (lane>=8)
        __global const uchar *bp = w_row + (ulong)blk * 210ul;
        __global const uchar *ql = bp;
        __global const uchar *qh = bp + 128u;
        __global const char *sc = (__global const char *)(bp + 192u);
        const float d = f16_bits_to_f32(*((__global const ushort *)(bp + 208u)));
        const uint k_base = blk << 8u;
        float blk_acc = 0.0f;
        const ushort ql0_a = ((__global const ushort *)(ql))[lane];
        const ushort ql1_a = ((__global const ushort *)(ql + 32u))[lane];
        const ushort qh_a  = ((__global const ushort *)(qh))[lane];
        const ushort ql0_b = ((__global const ushort *)(ql + 64u))[lane];
        const ushort ql1_b = ((__global const ushort *)(ql + 96u))[lane];
        const ushort qh_b  = ((__global const ushort *)(qh + 32u))[lane];

        #pragma unroll
        for (uint n128 = 0u; n128 < 2u; ++n128) {
            const uint sc_off = n128 * 8u;
            const uint k_off = k_base + n128 * 128u;

            const ushort ql0_p = (n128 == 0u) ? ql0_a : ql0_b;
            const ushort ql1_p = (n128 == 0u) ? ql1_a : ql1_b;
            const ushort qh_p  = (n128 == 0u) ? qh_a  : qh_b;

            const float s0 = (float)sc[sc_off + is + 0u];
            const float s2 = (float)sc[sc_off + is + 2u];
            const float s4 = (float)sc[sc_off + is + 4u];
            const float s6 = (float)sc[sc_off + is + 6u];

            const float2 a1 = vload2(0, act + k_off + l2);
            const float2 a2 = vload2(0, act + k_off + 32u + l2);
            const float2 a3 = vload2(0, act + k_off + 64u + l2);
            const float2 a4 = vload2(0, act + k_off + 96u + l2);

            const uchar ql0_0 = (uchar)(ql0_p & 0xFFu), ql0_1 = (uchar)(ql0_p >> 8u);
            const uchar ql1_0 = (uchar)(ql1_p & 0xFFu), ql1_1 = (uchar)(ql1_p >> 8u);
            const uchar qh_0  = (uchar)(qh_p  & 0xFFu), qh_1  = (uchar)(qh_p  >> 8u);

            float p0 = (float)((int)((ql0_0 & 0x0Fu) | (((qh_0 >> 0u) & 3u) << 4u)) - 32) * a1.s0
                     + (float)((int)((ql0_1 & 0x0Fu) | (((qh_1 >> 0u) & 3u) << 4u)) - 32) * a1.s1;
            float p2 = (float)((int)((ql1_0 & 0x0Fu) | (((qh_0 >> 2u) & 3u) << 4u)) - 32) * a2.s0
                     + (float)((int)((ql1_1 & 0x0Fu) | (((qh_1 >> 2u) & 3u) << 4u)) - 32) * a2.s1;
            float p4 = (float)((int)((ql0_0 >> 4u)   | (((qh_0 >> 4u) & 3u) << 4u)) - 32) * a3.s0
                     + (float)((int)((ql0_1 >> 4u)   | (((qh_1 >> 4u) & 3u) << 4u)) - 32) * a3.s1;
            float p6 = (float)((int)((ql1_0 >> 4u)   | (((qh_0 >> 6u) & 3u) << 4u)) - 32) * a4.s0
                     + (float)((int)((ql1_1 >> 4u)   | (((qh_1 >> 6u) & 3u) << 4u)) - 32) * a4.s1;

            blk_acc = mad(s0, p0, mad(s2, p2, mad(s4, p4, mad(s6, p6, blk_acc))));
        }
        acc = mad(d, blk_acc, acc);
    return acc;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_q6_k_gemv(
    __global const uchar *weights,  // [n_out, (k / 256) * 210]
    __global const float *act,      // [rows, k]
    __global float *out,            // [split_k, rows, n_out]
    const uint n_out,
    const uint k,
    const uint rows,
    const uint split_k
) {
    const uint n = (get_num_groups(2) > 1 ? get_group_id(2) : get_group_id(0)) * get_local_size(1) + get_local_id(1);
    const uint sp = get_group_id(1);
    const uint lane = get_sub_group_local_id();
    if (n >= n_out || sp >= split_k) return;

    const uint n_blocks = k >> 8u;
    const uint blk_per_sp = (n_blocks + split_k - 1u) / split_k;
    const uint b_start = sp * blk_per_sp;
    const uint b_end = min(b_start + blk_per_sp, n_blocks);
    const ulong row_bytes = (ulong)n_blocks * 210ul;
    __global const uchar *w_row = weights + (ulong)n * row_bytes;

    // Schneller B1-Pfad (LM-Head 417 MB): 2-B-ausgerichtete ushort-Loads + koaleszierte float2-act-Loads (Neon-2)
    if (rows == 1u) {
        float acc = 0.0f;
        for (uint blk = b_start; blk < b_end; ++blk)
            acc = independent_q6_k(w_row, act, lane, blk, acc);
        const float sum = sub_group_reduce_add(acc);
        if (lane == 0u) out[(ulong)sp * n_out + n] = sum;
        return;
    }
    if (get_num_groups(2) > 1 || rows <= 8u) {
        const uint rb = (rows <= 4u) ? 4u : 8u;
        const uint first = (get_num_groups(2) > 1) ? (get_group_id(0) * rb) : 0u;
        const uint r_rem = (rows > first) ? min(rb, rows - first) : 0u;
        if (r_rem == 0u) return;
        if (r_rem == 1u) {
            float acc = 0.0f;
            __global const float *ar = act + (ulong)first * k;
            for (uint blk = b_start; blk < b_end; ++blk)
                acc = independent_q6_k(w_row, ar, lane, blk, acc);
            const float sum = sub_group_reduce_add(acc);
            if (lane == 0u) out[((ulong)sp * rows + first) * n_out + n] = sum;
            return;
        }
        const uint l2 = lane * 2u;
        const uint is = lane >> 3u;
        // Neon: 0-SLM, 0-Barrier, 6x-Hoisted Batch-Pfad (bitgleich 0 ULP zu B1).
        // N=2 nutzt schlanke Skalar-Akkus (0.99 ms / 421 GB/s); N=4/N=8 nutzen 4 Mikro-Phasen
        // (s6->s4->s2->s0) für minimalen Registerdruck ohne Spills und ohne L1-Überlastung.
        if (r_rem == 2u) {
            float acc0 = 0.0f, acc1 = 0.0f;
            __global const float *ar0_base = act + (ulong)first * k + l2;
            __global const float *ar1_base = act + (ulong)min(first + 1u, rows - 1u) * k + l2;
            for (uint blk = b_start; blk < b_end; ++blk) {
                __global const uchar *bp = w_row + (ulong)blk * 210ul;
                __global const uchar *ql = bp;
                __global const uchar *qh = bp + 128u;
                __global const char *sc = (__global const char *)(bp + 192u);
                const float d = f16_bits_to_f32(*((__global const ushort *)(bp + 208u)));
                const ushort ql0_a = ((__global const ushort *)(ql))[lane];
                const ushort ql1_a = ((__global const ushort *)(ql + 32u))[lane];
                const ushort qh_a  = ((__global const ushort *)(qh))[lane];
                const ushort ql0_b = ((__global const ushort *)(ql + 64u))[lane];
                const ushort ql1_b = ((__global const ushort *)(ql + 96u))[lane];
                const ushort qh_b  = ((__global const ushort *)(qh + 32u))[lane];
                const uint k_base = blk << 8u;
                float b0 = 0.0f, b1 = 0.0f;
                #pragma unroll
                for (uint n128 = 0u; n128 < 2u; ++n128) {
                    const uint sc_off = n128 * 8u;
                    const uint k_off = k_base + n128 * 128u;
                    const ushort ql0_p = (n128 == 0u) ? ql0_a : ql0_b;
                    const ushort ql1_p = (n128 == 0u) ? ql1_a : ql1_b;
                    const ushort qh_p  = (n128 == 0u) ? qh_a  : qh_b;
                    const float s0 = (float)sc[sc_off + is + 0u];
                    const float s2 = (float)sc[sc_off + is + 2u];
                    const float s4 = (float)sc[sc_off + is + 4u];
                    const float s6 = (float)sc[sc_off + is + 6u];
                    const uchar ql0_0 = (uchar)(ql0_p & 0xFFu), ql0_1 = (uchar)(ql0_p >> 8u);
                    const uchar ql1_0 = (uchar)(ql1_p & 0xFFu), ql1_1 = (uchar)(ql1_p >> 8u);
                    const uchar qh_0  = (uchar)(qh_p  & 0xFFu), qh_1  = (uchar)(qh_p  >> 8u);
                    const float w00 = (float)((int)((ql0_0 & 0x0Fu) | (((qh_0 >> 0u) & 3u) << 4u)) - 32);
                    const float w01 = (float)((int)((ql0_1 & 0x0Fu) | (((qh_1 >> 0u) & 3u) << 4u)) - 32);
                    const float w20 = (float)((int)((ql1_0 & 0x0Fu) | (((qh_0 >> 2u) & 3u) << 4u)) - 32);
                    const float w21 = (float)((int)((ql1_1 & 0x0Fu) | (((qh_1 >> 2u) & 3u) << 4u)) - 32);
                    const float w40 = (float)((int)((ql0_0 >> 4u)   | (((qh_0 >> 4u) & 3u) << 4u)) - 32);
                    const float w41 = (float)((int)((ql0_1 >> 4u)   | (((qh_1 >> 4u) & 3u) << 4u)) - 32);
                    const float w60 = (float)((int)((ql1_0 >> 4u)   | (((qh_0 >> 6u) & 3u) << 4u)) - 32);
                    const float w61 = (float)((int)((ql1_1 >> 4u)   | (((qh_1 >> 6u) & 3u) << 4u)) - 32);
                    {
                        __global const float *ar = ar0_base + k_off;
                        const float2 a1 = vload2(0, ar);
                        const float2 a2 = vload2(0, ar + 32u);
                        const float2 a3 = vload2(0, ar + 64u);
                        const float2 a4 = vload2(0, ar + 96u);
                        b0 = mad(s0, w00 * a1.s0 + w01 * a1.s1, mad(s2, w20 * a2.s0 + w21 * a2.s1,
                             mad(s4, w40 * a3.s0 + w41 * a3.s1, mad(s6, w60 * a4.s0 + w61 * a4.s1, b0))));
                    }
                    {
                        __global const float *ar = ar1_base + k_off;
                        const float2 a1 = vload2(0, ar);
                        const float2 a2 = vload2(0, ar + 32u);
                        const float2 a3 = vload2(0, ar + 64u);
                        const float2 a4 = vload2(0, ar + 96u);
                        b1 = mad(s0, w00 * a1.s0 + w01 * a1.s1, mad(s2, w20 * a2.s0 + w21 * a2.s1,
                             mad(s4, w40 * a3.s0 + w41 * a3.s1, mad(s6, w60 * a4.s0 + w61 * a4.s1, b1))));
                    }
                }
                acc0 = mad(d, b0, acc0);
                acc1 = mad(d, b1, acc1);
            }
            const float sum0 = sub_group_reduce_add(acc0);
            const float sum1 = sub_group_reduce_add(acc1);
            if (lane == 0u) {
                if (first < rows) out[((ulong)sp * rows + first) * n_out + n] = sum0;
                if (first + 1u < rows) out[((ulong)sp * rows + first + 1u) * n_out + n] = sum1;
            }
            return;
        }
        // N = 3..8: Ein einziger Basiszeiger act0 + 6x-Hoisting + 4 Mikro-Phasen (s6->s4->s2->s0, 0 ULP!)
        #define RUN_Q6K_MICRO(N) do { \
            float acc[N] = {0}; \
            const __global float *act0 = act + (ulong)first * k + l2; \
            for (uint blk = b_start; blk < b_end; ++blk) { \
                __global const uchar *bp = w_row + (ulong)blk * 210ul; \
                __global const uchar *ql = bp; \
                __global const uchar *qh = bp + 128u; \
                __global const char *sc = (__global const char *)(bp + 192u); \
                const float d = f16_bits_to_f32(*((__global const ushort *)(bp + 208u))); \
                const ushort ql0_a = ((__global const ushort *)(ql))[lane]; \
                const ushort ql1_a = ((__global const ushort *)(ql + 32u))[lane]; \
                const ushort qh_a  = ((__global const ushort *)(qh))[lane]; \
                const ushort ql0_b = ((__global const ushort *)(ql + 64u))[lane]; \
                const ushort ql1_b = ((__global const ushort *)(ql + 96u))[lane]; \
                const ushort qh_b  = ((__global const ushort *)(qh + 32u))[lane]; \
                const uint k_base = blk << 8u; \
                float blk_acc[N] = {0}; \
                _Pragma("unroll") \
                for (uint n128 = 0u; n128 < 2u; ++n128) { \
                    const uint sc_off = n128 * 8u; \
                    const uint k_off = k_base + n128 * 128u; \
                    const ushort ql0_p = (n128 == 0u) ? ql0_a : ql0_b; \
                    const ushort ql1_p = (n128 == 0u) ? ql1_a : ql1_b; \
                    const ushort qh_p  = (n128 == 0u) ? qh_a  : qh_b; \
                    const uchar ql0_0 = (uchar)(ql0_p & 0xFFu), ql0_1 = (uchar)(ql0_p >> 8u); \
                    const uchar ql1_0 = (uchar)(ql1_p & 0xFFu), ql1_1 = (uchar)(ql1_p >> 8u); \
                    const uchar qh_0  = (uchar)(qh_p  & 0xFFu), qh_1  = (uchar)(qh_p  >> 8u); \
                    { \
                        const float s6 = (float)sc[sc_off + is + 6u]; \
                        const float w60 = (float)((int)((ql1_0 >> 4u) | (((qh_0 >> 6u) & 3u) << 4u)) - 32); \
                        const float w61 = (float)((int)((ql1_1 >> 4u) | (((qh_1 >> 6u) & 3u) << 4u)) - 32); \
                        _Pragma("unroll") \
                        for (uint j = 0u; j < N; ++j) { \
                            const uint rj = (first + j < rows) ? j : (rows - 1u - first); \
                            const float2 a4 = vload2(0, act0 + (ulong)rj * k + k_off + 96u); \
                            blk_acc[j] = mad(s6, w60 * a4.s0 + w61 * a4.s1, blk_acc[j]); \
                        } \
                    } \
                    { \
                        const float s4 = (float)sc[sc_off + is + 4u]; \
                        const float w40 = (float)((int)((ql0_0 >> 4u) | (((qh_0 >> 4u) & 3u) << 4u)) - 32); \
                        const float w41 = (float)((int)((ql0_1 >> 4u) | (((qh_1 >> 4u) & 3u) << 4u)) - 32); \
                        _Pragma("unroll") \
                        for (uint j = 0u; j < N; ++j) { \
                            const uint rj = (first + j < rows) ? j : (rows - 1u - first); \
                            const float2 a3 = vload2(0, act0 + (ulong)rj * k + k_off + 64u); \
                            blk_acc[j] = mad(s4, w40 * a3.s0 + w41 * a3.s1, blk_acc[j]); \
                        } \
                    } \
                    { \
                        const float s2 = (float)sc[sc_off + is + 2u]; \
                        const float w20 = (float)((int)((ql1_0 & 0x0Fu) | (((qh_0 >> 2u) & 3u) << 4u)) - 32); \
                        const float w21 = (float)((int)((ql1_1 & 0x0Fu) | (((qh_1 >> 2u) & 3u) << 4u)) - 32); \
                        _Pragma("unroll") \
                        for (uint j = 0u; j < N; ++j) { \
                            const uint rj = (first + j < rows) ? j : (rows - 1u - first); \
                            const float2 a2 = vload2(0, act0 + (ulong)rj * k + k_off + 32u); \
                            blk_acc[j] = mad(s2, w20 * a2.s0 + w21 * a2.s1, blk_acc[j]); \
                        } \
                    } \
                    { \
                        const float s0 = (float)sc[sc_off + is + 0u]; \
                        const float w00 = (float)((int)((ql0_0 & 0x0Fu) | (((qh_0 >> 0u) & 3u) << 4u)) - 32); \
                        const float w01 = (float)((int)((ql0_1 & 0x0Fu) | (((qh_1 >> 0u) & 3u) << 4u)) - 32); \
                        _Pragma("unroll") \
                        for (uint j = 0u; j < N; ++j) { \
                            const uint rj = (first + j < rows) ? j : (rows - 1u - first); \
                            const float2 a1 = vload2(0, act0 + (ulong)rj * k + k_off); \
                            blk_acc[j] = mad(s0, w00 * a1.s0 + w01 * a1.s1, blk_acc[j]); \
                        } \
                    } \
                } \
                _Pragma("unroll") \
                for (uint j = 0u; j < N; ++j) acc[j] = mad(d, blk_acc[j], acc[j]); \
            } \
            _Pragma("unroll") \
            for (uint j = 0u; j < N; ++j) { \
                const float sum = sub_group_reduce_add(acc[j]); \
                if (lane == 0u && j < r_rem) out[((ulong)sp * rows + first + j) * n_out + n] = sum; \
            } \
        } while (0)
        if (r_rem == 3u) { RUN_Q6K_MICRO(3u); }
        else { RUN_Q6K_MICRO(8u); }
        #undef RUN_Q6K_MICRO
        return;
    }

    for (uint r0 = 0u; r0 < rows; r0 += 4u) {
        const uint r_cnt = min(4u, rows - r0);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (uint blk = b_start; blk < b_end; ++blk) {
            __global const uchar *bp = w_row + (ulong)blk * 210ul;
            __global const uchar *ql = bp;
            __global const uchar *qh = bp + 128u;
            __global const char *sc = (__global const char *)(bp + 192u);
            const ushort d_bits = (ushort)bp[208] | ((ushort)bp[209] << 8u);
            const float d = f16_bits_to_f32(d_bits);
            const uint k_base = blk << 8u;

            // 2 Hälften à 128 Gewichte; 16 Lanes lesen koaleszierte ushort-Paare (32 B/Load)
            #pragma unroll
            for (uint n128 = 0u; n128 < 2u; ++n128) {
                const uint ql_off = n128 * 64u;
                const uint qh_off = n128 * 32u;
                const uint sc_off = n128 * 8u;
                const uint k_off = k_base + n128 * 128u;

                const uint l2 = lane * 2u;
                const uint is = lane >> 3u; // 0 (lane<8) oder 1 (lane>=8)
                const ushort ql0_p = ((__global const ushort *)(ql + ql_off))[lane];
                const ushort ql1_p = ((__global const ushort *)(ql + ql_off + 32u))[lane];
                const ushort qh_p  = ((__global const ushort *)(qh + qh_off))[lane];

                const float ds0 = d * (float)sc[sc_off + is + 0u];
                const float ds2 = d * (float)sc[sc_off + is + 2u];
                const float ds4 = d * (float)sc[sc_off + is + 4u];
                const float ds6 = d * (float)sc[sc_off + is + 6u];

                #pragma unroll
                for (uint b = 0u; b < 2u; ++b) {
                    const uchar ql0 = (b == 0u) ? (uchar)(ql0_p & 0xFFu) : (uchar)(ql0_p >> 8u);
                    const uchar ql1 = (b == 0u) ? (uchar)(ql1_p & 0xFFu) : (uchar)(ql1_p >> 8u);
                    const uchar qhb = (b == 0u) ? (uchar)(qh_p  & 0xFFu) : (uchar)(qh_p  >> 8u);
                    const uint l = l2 + b;

                    const float w1 = ds0 * (float)((int)((ql0 & 0x0Fu) | (((qhb >> 0u) & 3u) << 4u)) - 32);
                    const float w2 = ds2 * (float)((int)((ql1 & 0x0Fu) | (((qhb >> 2u) & 3u) << 4u)) - 32);
                    const float w3 = ds4 * (float)((int)((ql0 >> 4u)   | (((qhb >> 4u) & 3u) << 4u)) - 32);
                    const float w4 = ds6 * (float)((int)((ql1 >> 4u)   | (((qhb >> 6u) & 3u) << 4u)) - 32);

                    const uint k1 = k_off + l;
                    const uint k2 = k_off + 32u + l;
                    const uint k3 = k_off + 64u + l;
                    const uint k4 = k_off + 96u + l;

                    acc0 = mad(w1, act[(ulong)(r0 + 0u) * k + k1],
                           mad(w2, act[(ulong)(r0 + 0u) * k + k2],
                           mad(w3, act[(ulong)(r0 + 0u) * k + k3],
                           mad(w4, act[(ulong)(r0 + 0u) * k + k4], acc0))));
                    if (r_cnt > 1u)
                        acc1 = mad(w1, act[(ulong)(r0 + 1u) * k + k1],
                               mad(w2, act[(ulong)(r0 + 1u) * k + k2],
                               mad(w3, act[(ulong)(r0 + 1u) * k + k3],
                               mad(w4, act[(ulong)(r0 + 1u) * k + k4], acc1))));
                    if (r_cnt > 2u)
                        acc2 = mad(w1, act[(ulong)(r0 + 2u) * k + k1],
                               mad(w2, act[(ulong)(r0 + 2u) * k + k2],
                               mad(w3, act[(ulong)(r0 + 2u) * k + k3],
                               mad(w4, act[(ulong)(r0 + 2u) * k + k4], acc2))));
                    if (r_cnt > 3u)
                        acc3 = mad(w1, act[(ulong)(r0 + 3u) * k + k1],
                               mad(w2, act[(ulong)(r0 + 3u) * k + k2],
                               mad(w3, act[(ulong)(r0 + 3u) * k + k3],
                               mad(w4, act[(ulong)(r0 + 3u) * k + k4], acc3))));
                }
            }
        }

        const float t0 = sub_group_reduce_add(acc0);
        const float t1 = sub_group_reduce_add(acc1);
        const float t2 = sub_group_reduce_add(acc2);
        const float t3 = sub_group_reduce_add(acc3);
        if (lane == 0u) {
            const ulong sp_off = (ulong)sp * (ulong)rows * (ulong)n_out;
            out[sp_off + (ulong)(r0 + 0u) * n_out + n] = t0;
            if (r_cnt > 1u) out[sp_off + (ulong)(r0 + 1u) * n_out + n] = t1;
            if (r_cnt > 2u) out[sp_off + (ulong)(r0 + 2u) * n_out + n] = t2;
            if (r_cnt > 3u) out[sp_off + (ulong)(r0 + 3u) * n_out + n] = t3;
        }
    }
}

// -----------------------------------------------------------------------------
// 6. Native GGUF Q8_0 GEMV (Shared Experts 133,7 MB, B1..B4, Split-K, SG16)
//    GGUF block_q8_0: 32 Gewichte = 34 Bytes: [0..2) d (f16), [2..34) qs[32] (i8)
// -----------------------------------------------------------------------------
// The same per-block arithmetic is shared by B1 and independent decode rows.
static inline float independent_q8_0(__global const uchar *w_row, __global const float *act,
                                   uint lane, uint blk, float acc) {
    const uint l2 = lane * 2u;
        __global const uchar *bp = w_row + (ulong)blk * 34ul;
        const float d = f16_bits_to_f32(*((__global const ushort *)bp));
        const ushort q16 = ((__global const ushort *)(bp + 2u))[lane];
        const float2 a = vload2(0, act + (blk << 5u) + l2);
        const char q0 = (char)(q16 & 0xFFu);
        const char q1 = (char)(q16 >> 8u);
        acc = mad(d, mad((float)q0, a.s0, (float)q1 * a.s1), acc);
    return acc;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_q8_0_gemv(
    __global const uchar *weights,  // [n_out, (k / 32) * 34]
    __global const float *act,      // [rows, k]
    __global float *out,            // [split_k, rows, n_out]
    const uint n_out,
    const uint k,
    const uint rows,
    const uint split_k
) {
    const uint n = (get_num_groups(2) > 1 ? get_group_id(2) : get_group_id(0)) * get_local_size(1) + get_local_id(1);
    const uint sp = get_group_id(1);
    const uint lane = get_sub_group_local_id();
    if (n >= n_out || sp >= split_k) return;

    const uint n_blocks = k >> 5u;
    const uint blk_per_sp = (n_blocks + split_k - 1u) / split_k;
    const uint b_start = sp * blk_per_sp;
    const uint b_end = min(b_start + blk_per_sp, n_blocks);
    const ulong row_bytes = (ulong)n_blocks * 34ul;
    __global const uchar *w_row = weights + (ulong)n * row_bytes;

    // Schneller B1-Pfad (Shared Experts + HC = ~504 MB/Tok): 4-Block-MLP-Unroll (136 B in-flight/SG, bit-exakt!)
    if (rows == 1u) {
        float acc = 0.0f;
        const uint l2 = lane * 2u;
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
            const float2 a0 = vload2(0, act + k0);
            const float2 a1 = vload2(0, act + k0 + 32u);
            const float2 a2 = vload2(0, act + k0 + 64u);
            const float2 a3 = vload2(0, act + k0 + 96u);
            acc = mad(f16_bits_to_f32(d0b), mad((float)(char)(q0p & 0xFFu), a0.s0, (float)(char)(q0p >> 8u) * a0.s1), acc);
            acc = mad(f16_bits_to_f32(d1b), mad((float)(char)(q1p & 0xFFu), a1.s0, (float)(char)(q1p >> 8u) * a1.s1), acc);
            acc = mad(f16_bits_to_f32(d2b), mad((float)(char)(q2p & 0xFFu), a2.s0, (float)(char)(q2p >> 8u) * a2.s1), acc);
            acc = mad(f16_bits_to_f32(d3b), mad((float)(char)(q3p & 0xFFu), a3.s0, (float)(char)(q3p >> 8u) * a3.s1), acc);
        }
        for (; blk < b_end; ++blk)
            acc = independent_q8_0(w_row, act, lane, blk, acc);
        const float sum = sub_group_reduce_add(acc);
        if (lane == 0u) out[(ulong)sp * n_out + n] = sum;
        return;
    }
    if (get_num_groups(2) > 1 || rows <= 8u) {
        const uint rb = (rows <= 4u) ? 4u : 8u;
        const uint first = (get_num_groups(2) > 1) ? (get_group_id(0) * rb) : 0u;
        const uint r_rem = (rows > first) ? min(rb, rows - first) : 0u;
        if (r_rem == 0u) return;
        if (r_rem == 1u) {
            float acc = 0.0f;
            __global const float *ar = act + (ulong)first * k;
            for (uint blk = b_start; blk < b_end; ++blk)
                acc = independent_q8_0(w_row, ar, lane, blk, acc);
            const float sum = sub_group_reduce_add(acc);
            if (lane == 0u) out[((ulong)sp * rows + first) * n_out + n] = sum;
            return;
        }
        const uint l2 = lane * 2u;
        // Neon (Paket 3B): 4-Block-MLP-Unroll (136 B in-flight wie B1!) + 1 Basiszeiger act0, 0 ULP!
        #define RUN_Q8_0_BATCH(N) do { \
            float acc[N] = {0}; \
            const __global float *act0 = act + (ulong)first * k + l2; \
            uint blk = b_start; \
            for (; blk + 3u < b_end; blk += 4u) { \
                __global const uchar *bp0 = w_row + (ulong)blk * 34ul; \
                __global const uchar *bp1 = bp0 + 34u; \
                __global const uchar *bp2 = bp0 + 68u; \
                __global const uchar *bp3 = bp0 + 102u; \
                const ushort d0b = *((__global const ushort *)bp0); \
                const ushort d1b = *((__global const ushort *)bp1); \
                const ushort d2b = *((__global const ushort *)bp2); \
                const ushort d3b = *((__global const ushort *)bp3); \
                const ushort q0p = ((__global const ushort *)(bp0 + 2u))[lane]; \
                const ushort q1p = ((__global const ushort *)(bp1 + 2u))[lane]; \
                const ushort q2p = ((__global const ushort *)(bp2 + 2u))[lane]; \
                const ushort q3p = ((__global const ushort *)(bp3 + 2u))[lane]; \
                const float d0 = f16_bits_to_f32(d0b), d1 = f16_bits_to_f32(d1b); \
                const float d2 = f16_bits_to_f32(d2b), d3 = f16_bits_to_f32(d3b); \
                const float q00 = (float)(char)(q0p & 0xFFu), q01 = (float)(char)(q0p >> 8u); \
                const float q10 = (float)(char)(q1p & 0xFFu), q11 = (float)(char)(q1p >> 8u); \
                const float q20 = (float)(char)(q2p & 0xFFu), q21 = (float)(char)(q2p >> 8u); \
                const float q30 = (float)(char)(q3p & 0xFFu), q31 = (float)(char)(q3p >> 8u); \
                const uint k0 = blk << 5u; \
                _Pragma("unroll") \
                for (uint j = 0u; j < N; ++j) { \
                    const uint rj = (first + j < rows) ? j : (rows - 1u - first); \
                    __global const float *ar = act0 + (ulong)rj * k + k0; \
                    const float2 a0 = vload2(0, ar); \
                    const float2 a1 = vload2(0, ar + 32u); \
                    const float2 a2 = vload2(0, ar + 64u); \
                    const float2 a3 = vload2(0, ar + 96u); \
                    float ac = acc[j]; \
                    ac = mad(d0, mad(q00, a0.s0, q01 * a0.s1), ac); \
                    ac = mad(d1, mad(q10, a1.s0, q11 * a1.s1), ac); \
                    ac = mad(d2, mad(q20, a2.s0, q21 * a2.s1), ac); \
                    ac = mad(d3, mad(q30, a3.s0, q31 * a3.s1), ac); \
                    acc[j] = ac; \
                } \
            } \
            for (; blk < b_end; ++blk) { \
                __global const uchar *bp = w_row + (ulong)blk * 34ul; \
                const float d = f16_bits_to_f32(*((__global const ushort *)bp)); \
                const ushort q16 = ((__global const ushort *)(bp + 2u))[lane]; \
                const float fq0 = (float)(char)(q16 & 0xFFu); \
                const float fq1 = (float)(char)(q16 >> 8u); \
                const uint k0 = blk << 5u; \
                _Pragma("unroll") \
                for (uint j = 0u; j < N; ++j) { \
                    const uint rj = (first + j < rows) ? j : (rows - 1u - first); \
                    const float2 a = vload2(0, act0 + (ulong)rj * k + k0); \
                    acc[j] = mad(d, mad(fq0, a.s0, fq1 * a.s1), acc[j]); \
                } \
            } \
            _Pragma("unroll") \
            for (uint j = 0u; j < N; ++j) { \
                const float sum = sub_group_reduce_add(acc[j]); \
                if (lane == 0u && j < r_rem) out[((ulong)sp * rows + first + j) * n_out + n] = sum; \
            } \
        } while (0)
        if (r_rem == 2u) { RUN_Q8_0_BATCH(2u); }
        else if (r_rem == 3u) { RUN_Q8_0_BATCH(3u); }
        else if (r_rem <= 4u) { RUN_Q8_0_BATCH(4u); }
        else { RUN_Q8_0_BATCH(8u); }
        #undef RUN_Q8_0_BATCH
        return;
    }

    for (uint r0 = 0u; r0 < rows; r0 += 4u) {
        const uint r_cnt = min(4u, rows - r0);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (uint blk = b_start; blk < b_end; ++blk) {
            __global const uchar *bp = w_row + (ulong)blk * 34ul;
            const ushort d_bits = (ushort)bp[0] | ((ushort)bp[1] << 8u);
            const float d = f16_bits_to_f32(d_bits);
            __global const char *qs = (__global const char *)(bp + 2u);
            const uint k_base = blk << 5u;

            const float w0 = d * (float)qs[lane];
            const float w1 = d * (float)qs[lane + 16u];
            const uint k0 = k_base + lane;
            const uint k1 = k_base + lane + 16u;

            acc0 = mad(w0, act[(ulong)(r0 + 0u) * k + k0], mad(w1, act[(ulong)(r0 + 0u) * k + k1], acc0));
            if (r_cnt > 1u) acc1 = mad(w0, act[(ulong)(r0 + 1u) * k + k0], mad(w1, act[(ulong)(r0 + 1u) * k + k1], acc1));
            if (r_cnt > 2u) acc2 = mad(w0, act[(ulong)(r0 + 2u) * k + k0], mad(w1, act[(ulong)(r0 + 2u) * k + k1], acc2));
            if (r_cnt > 3u) acc3 = mad(w0, act[(ulong)(r0 + 3u) * k + k0], mad(w1, act[(ulong)(r0 + 3u) * k + k1], acc3));
        }

        const float t0 = sub_group_reduce_add(acc0);
        const float t1 = sub_group_reduce_add(acc1);
        const float t2 = sub_group_reduce_add(acc2);
        const float t3 = sub_group_reduce_add(acc3);
        if (lane == 0u) {
            const ulong sp_off = (ulong)sp * (ulong)rows * (ulong)n_out;
            out[sp_off + (ulong)(r0 + 0u) * n_out + n] = t0;
            if (r_cnt > 1u) out[sp_off + (ulong)(r0 + 1u) * n_out + n] = t1;
            if (r_cnt > 2u) out[sp_off + (ulong)(r0 + 2u) * n_out + n] = t2;
            if (r_cnt > 3u) out[sp_off + (ulong)(r0 + 3u) * n_out + n] = t3;
        }
    }
}

// -----------------------------------------------------------------------------
// 7. Native GGUF Q4_K GEMV (B1..B4 in Registern, Split-K, SG16, 0 SLM)
//    GGUF block_q4_K: 256 Gewichte = 144 Bytes:
//      [0..2) d (f16), [2..4) dmin (f16), [4..16) scales[12], [16..144) qs[128]
// -----------------------------------------------------------------------------
// The same per-block arithmetic is shared by B1 and independent decode rows.
static inline float independent_q4_k(__global const uchar *w_row, __global const float *act,
                                   uint lane, uint blk, float acc) {
    const uint l4 = (lane & 7u) * 4u;
        __global const uchar *bp = w_row + (ulong)blk * 144ul;
        // 144 B/Block ist 16-B-ausgerichtet: d, dmin und alle 12 Scale-Bytes in einem uint4-Load.
        const uint4 hdr = *((__global const uint4 *)bp);
        const float d = f16_bits_to_f32((ushort)(hdr.s0 & 0xFFFFu));
        const float dmin = f16_bits_to_f32((ushort)(hdr.s0 >> 16u));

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
            decode_q5_k_scale_min(sc_bytes, ig * 2u, &sc0, &m0);
            decode_q5_k_scale_min(sc_bytes, ig * 2u + 1u, &sc1, &m1);
            const float d0 = d * (float)sc0;
            const float mn0 = dmin * (float)m0;
            const float d1 = d * (float)sc1;
            const float mn1 = dmin * (float)m1;
            const uint k0 = k_base + ig * 64u + l4;
            const float4 a0 = vload4(0, act + k0);
            const float4 a1 = vload4(0, act + k0 + 32u);

            const uchar qb0 = (uchar)(q32 & 0xFFu);
            const uchar qb1 = (uchar)((q32 >> 8u) & 0xFFu);
            const uchar qb2 = (uchar)((q32 >> 16u) & 0xFFu);
            const uchar qb3 = (uchar)(q32 >> 24u);

            acc = mad(d0 * (float)(qb0 & 0x0Fu) - mn0, a0.s0, mad(d1 * (float)(qb0 >> 4u) - mn1, a1.s0, acc));
            acc = mad(d0 * (float)(qb1 & 0x0Fu) - mn0, a0.s1, mad(d1 * (float)(qb1 >> 4u) - mn1, a1.s1, acc));
            acc = mad(d0 * (float)(qb2 & 0x0Fu) - mn0, a0.s2, mad(d1 * (float)(qb2 >> 4u) - mn1, a1.s2, acc));
            acc = mad(d0 * (float)(qb3 & 0x0Fu) - mn0, a0.s3, mad(d1 * (float)(qb3 >> 4u) - mn1, a1.s3, acc));
        }
    return acc;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_q4_k_gemv(
    __global const uchar *weights,  // [n_out, (k / 256) * 144]
    __global const float *act,      // [rows, k]
    __global float *out,            // [split_k, rows, n_out]
    const uint n_out,
    const uint k,
    const uint rows,
    const uint split_k
) {
    const uint n = (get_num_groups(2) > 1 ? get_group_id(2) : get_group_id(0)) * get_local_size(1) + get_local_id(1);
    const uint sp = get_group_id(1);
    const uint lane = get_sub_group_local_id();
    if (n >= n_out || sp >= split_k) return;

    const uint n_blocks = k >> 8u;
    const uint blk_per_sp = (n_blocks + split_k - 1u) / split_k;
    const uint b_start = sp * blk_per_sp;
    const uint b_end = min(b_start + blk_per_sp, n_blocks);
    const ulong row_bytes = (ulong)n_blocks * 144ul;
    __global const uchar *w_row = weights + (ulong)n * row_bytes;

    // Schneller B1-Pfad: 1x 16-B uint4-Header-Load + 2x 64-B uint-Loads für qs[128] + float4 für act (Neon-2)
    if (rows == 1u) {
        float acc = 0.0f;
        for (uint blk = b_start; blk < b_end; ++blk)
            acc = independent_q4_k(w_row, act, lane, blk, acc);
        const float sum = sub_group_reduce_add(acc);
        if (lane == 0u) out[(ulong)sp * n_out + n] = sum;
        return;
    }
    if (get_num_groups(2) > 1 || rows <= 8u) {
        const uint rb = (rows <= 4u) ? 4u : 8u;
        const uint first = (get_num_groups(2) > 1) ? (get_group_id(0) * rb) : 0u;
        const uint r_rem = (rows > first) ? min(rb, rows - first) : 0u;
        if (r_rem == 0u) return;
        if (r_rem == 1u) {
            float acc = 0.0f;
            __global const float *ar = act + (ulong)first * k;
            for (uint blk = b_start; blk < b_end; ++blk)
                acc = independent_q4_k(w_row, ar, lane, blk, acc);
            const float sum = sub_group_reduce_add(acc);
            if (lane == 0u) out[((ulong)sp * rows + first) * n_out + n] = sum;
            return;
        }
        const uint l4 = (lane & 7u) * 4u;
        #define RUN_Q4K_BATCH(N) do { \
            float acc[N] = {0}; \
            const __global float *act0 = act + (ulong)first * k + l4; \
            for (uint blk = b_start; blk < b_end; ++blk) { \
                __global const uchar *bp = w_row + (ulong)blk * 144ul; \
                const uint4 hdr = *((__global const uint4 *)bp); \
                const float d = f16_bits_to_f32((ushort)(hdr.s0 & 0xFFFFu)); \
                const float dmin = f16_bits_to_f32((ushort)(hdr.s0 >> 16u)); \
                const uchar sc_bytes[12] = { \
                    (uchar)(hdr.s1 & 0xFFu), (uchar)((hdr.s1 >> 8u) & 0xFFu), \
                    (uchar)((hdr.s1 >> 16u) & 0xFFu), (uchar)(hdr.s1 >> 24u), \
                    (uchar)(hdr.s2 & 0xFFu), (uchar)((hdr.s2 >> 8u) & 0xFFu), \
                    (uchar)((hdr.s2 >> 16u) & 0xFFu), (uchar)(hdr.s2 >> 24u), \
                    (uchar)(hdr.s3 & 0xFFu), (uchar)((hdr.s3 >> 8u) & 0xFFu), \
                    (uchar)((hdr.s3 >> 16u) & 0xFFu), (uchar)(hdr.s3 >> 24u) \
                }; \
                __global const uint *qs_u32 = (__global const uint *)(bp + 16u); \
                const uint q32_0 = qs_u32[lane]; \
                const uint q32_1 = qs_u32[16u + lane]; \
                const uint k_base = blk << 8u; \
                _Pragma("unroll") \
                for (uint pass = 0u; pass < 2u; ++pass) { \
                    const uint q32 = (pass == 0u) ? q32_0 : q32_1; \
                    const uint ig = pass * 2u + (lane >> 3u); \
                    uchar sc0, m0, sc1, m1; \
                    decode_q5_k_scale_min(sc_bytes, ig * 2u, &sc0, &m0); \
                    decode_q5_k_scale_min(sc_bytes, ig * 2u + 1u, &sc1, &m1); \
                    const float d0 = d * (float)sc0, mn0 = dmin * (float)m0; \
                    const float d1 = d * (float)sc1, mn1 = dmin * (float)m1; \
                    const uchar qb0 = (uchar)(q32 & 0xFFu), qb1 = (uchar)((q32 >> 8u) & 0xFFu); \
                    const uchar qb2 = (uchar)((q32 >> 16u) & 0xFFu), qb3 = (uchar)(q32 >> 24u); \
                    const float w00 = d0 * (float)(qb0 & 0x0Fu) - mn0, w10 = d1 * (float)(qb0 >> 4u) - mn1; \
                    const float w01 = d0 * (float)(qb1 & 0x0Fu) - mn0, w11 = d1 * (float)(qb1 >> 4u) - mn1; \
                    const float w02 = d0 * (float)(qb2 & 0x0Fu) - mn0, w12 = d1 * (float)(qb2 >> 4u) - mn1; \
                    const float w03 = d0 * (float)(qb3 & 0x0Fu) - mn0, w13 = d1 * (float)(qb3 >> 4u) - mn1; \
                    const uint k0 = k_base + ig * 64u; \
                    _Pragma("unroll") \
                    for (uint j = 0u; j < N; ++j) { \
                        const uint rj = (first + j < rows) ? j : (rows - 1u - first); \
                        __global const float *ar = act0 + (ulong)rj * k + k0; \
                        const float4 a0 = vload4(0, ar); \
                        const float4 a1 = vload4(0, ar + 32u); \
                        acc[j] = mad(w00, a0.s0, mad(w10, a1.s0, acc[j])); \
                        acc[j] = mad(w01, a0.s1, mad(w11, a1.s1, acc[j])); \
                        acc[j] = mad(w02, a0.s2, mad(w12, a1.s2, acc[j])); \
                        acc[j] = mad(w03, a0.s3, mad(w13, a1.s3, acc[j])); \
                    } \
                } \
            } \
            _Pragma("unroll") \
            for (uint j = 0u; j < N; ++j) { \
                const float sum = sub_group_reduce_add(acc[j]); \
                if (lane == 0u && j < r_rem) out[((ulong)sp * rows + first + j) * n_out + n] = sum; \
            } \
        } while (0)
        if (r_rem == 2u) { RUN_Q4K_BATCH(2u); }
        else if (r_rem == 3u) { RUN_Q4K_BATCH(3u); }
        else if (r_rem <= 4u) { RUN_Q4K_BATCH(4u); }
        else { RUN_Q4K_BATCH(8u); }
        #undef RUN_Q4K_BATCH
        return;
    }

    for (uint r0 = 0u; r0 < rows; r0 += 4u) {
        const uint r_cnt = min(4u, rows - r0);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (uint blk = b_start; blk < b_end; ++blk) {
            __global const uchar *bp = w_row + (ulong)blk * 144ul;
            const ushort d_bits = (ushort)bp[0] | ((ushort)bp[1] << 8u);
            const ushort dm_bits = (ushort)bp[2] | ((ushort)bp[3] << 8u);
            const float d = f16_bits_to_f32(d_bits);
            const float dmin = f16_bits_to_f32(dm_bits);

            uchar sc_bytes[12];
            #pragma unroll
            for (uint s = 0u; s < 12u; ++s) sc_bytes[s] = bp[4u + s];
            __global const uchar *qs = bp + 16u;
            const uint k_base = blk << 8u;

            for (uint ig = 0u; ig < 4u; ++ig) {
                uchar sc0, m0, sc1, m1;
                decode_q5_k_scale_min(sc_bytes, ig * 2u, &sc0, &m0);
                decode_q5_k_scale_min(sc_bytes, ig * 2u + 1u, &sc1, &m1);
                const float d0 = d * (float)sc0;
                const float mn0 = dmin * (float)m0;
                const float d1 = d * (float)sc1;
                const float mn1 = dmin * (float)m1;

                const uint q_off = ig * 32u;
                const uint k_off = k_base + ig * 64u;
                #pragma unroll
                for (uint half_i = 0u; half_i < 2u; ++half_i) {
                    const uint l = lane + half_i * 16u;
                    const uchar qb = qs[q_off + l];
                    const float w0 = d0 * (float)(qb & 0x0Fu) - mn0;
                    const float w1 = d1 * (float)(qb >> 4u)   - mn1;
                    const uint k0 = k_off + l;
                    const uint k1 = k_off + 32u + l;
                    acc0 = mad(w0, act[(ulong)(r0 + 0u) * k + k0], mad(w1, act[(ulong)(r0 + 0u) * k + k1], acc0));
                    if (r_cnt > 1u) acc1 = mad(w0, act[(ulong)(r0 + 1u) * k + k0], mad(w1, act[(ulong)(r0 + 1u) * k + k1], acc1));
                    if (r_cnt > 2u) acc2 = mad(w0, act[(ulong)(r0 + 2u) * k + k0], mad(w1, act[(ulong)(r0 + 2u) * k + k1], acc2));
                    if (r_cnt > 3u) acc3 = mad(w0, act[(ulong)(r0 + 3u) * k + k0], mad(w1, act[(ulong)(r0 + 3u) * k + k1], acc3));
                }
            }
        }

        const float t0 = sub_group_reduce_add(acc0);
        const float t1 = sub_group_reduce_add(acc1);
        const float t2 = sub_group_reduce_add(acc2);
        const float t3 = sub_group_reduce_add(acc3);
        if (lane == 0u) {
            const ulong sp_off = (ulong)sp * (ulong)rows * (ulong)n_out;
            out[sp_off + (ulong)(r0 + 0u) * n_out + n] = t0;
            if (r_cnt > 1u) out[sp_off + (ulong)(r0 + 1u) * n_out + n] = t1;
            if (r_cnt > 2u) out[sp_off + (ulong)(r0 + 2u) * n_out + n] = t2;
            if (r_cnt > 3u) out[sp_off + (ulong)(r0 + 3u) * n_out + n] = t3;
        }
    }
}

// -----------------------------------------------------------------------------
// 8. Native GGUF IQ4_XS GEMV (14 GDN-Projektionen, B1..B4, Split-K, SG16)
//    GGUF block_iq4_xs: 256 Gewichte = 136 Bytes:
//      [0..2) d (f16), [2..4) scales_h (u16), [4..8) scales_l[4], [8..136) qs[128]
// -----------------------------------------------------------------------------
__constant char IQ4NL_TABLE[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// The same per-block arithmetic is shared by B1 and independent decode rows.
static inline float independent_iq4_xs(__global const uchar *w_row, __global const float *act,
                                   uint lane, uint blk, float acc) {
    const uint off4 = (lane & 3u) * 4u;
        __global const uchar *bp = w_row + (ulong)blk * 136ul;
        // 136 B/Block ist 8-B-ausgerichtet: d, scales_h und scales_l[4] in einem uint2-Load.
        const uint2 hdr = *((__global const uint2 *)bp);
        const float d = f16_bits_to_f32((ushort)(hdr.s0 & 0xFFFFu));
        const ushort sc_h = (ushort)(hdr.s0 >> 16u);
        const uchar sc_l[4] = {
            (uchar)(hdr.s1 & 0xFFu), (uchar)((hdr.s1 >> 8u) & 0xFFu),
            (uchar)((hdr.s1 >> 16u) & 0xFFu), (uchar)(hdr.s1 >> 24u)
        };
        __global const uint *qs_u32 = (__global const uint *)(bp + 8u);
        const uint q32_0 = qs_u32[lane];
        const uint q32_1 = qs_u32[16u + lane];
        const uint k_base = blk << 8u;

        #pragma unroll
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint q32 = (pass == 0u) ? q32_0 : q32_1;
            const uint ib = pass * 4u + (lane >> 2u);
            const uint ls_lo = (sc_l[ib >> 1u] >> ((ib & 1u) * 4u)) & 0x0Fu;
            const uint ls_hi = (sc_h >> (ib * 2u)) & 0x03u;
            const float dl = d * (float)((int)(ls_lo | (ls_hi << 4u)) - 32);

            const uint k0 = k_base + ib * 32u + off4;
            const float4 a0 = vload4(0, act + k0);
            const float4 a1 = vload4(0, act + k0 + 16u);

            const uchar qb0 = (uchar)(q32 & 0xFFu);
            const uchar qb1 = (uchar)((q32 >> 8u) & 0xFFu);
            const uchar qb2 = (uchar)((q32 >> 16u) & 0xFFu);
            const uchar qb3 = (uchar)(q32 >> 24u);

            float dot = mad((float)IQ4NL_TABLE[qb0 & 0x0Fu], a0.s0, (float)IQ4NL_TABLE[qb0 >> 4u] * a1.s0);
            dot = mad((float)IQ4NL_TABLE[qb1 & 0x0Fu], a0.s1, mad((float)IQ4NL_TABLE[qb1 >> 4u], a1.s1, dot));
            dot = mad((float)IQ4NL_TABLE[qb2 & 0x0Fu], a0.s2, mad((float)IQ4NL_TABLE[qb2 >> 4u], a1.s2, dot));
            dot = mad((float)IQ4NL_TABLE[qb3 & 0x0Fu], a0.s3, mad((float)IQ4NL_TABLE[qb3 >> 4u], a1.s3, dot));
            acc = mad(dl, dot, acc);
        }
    return acc;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_iq4_xs_gemv(
    __global const uchar *weights,  // [n_out, (k / 256) * 136]
    __global const float *act,      // [rows, k]
    __global float *out,            // [split_k, rows, n_out]
    const uint n_out,
    const uint k,
    const uint rows,
    const uint split_k
) {
    const uint n = (get_num_groups(2) > 1 ? get_group_id(2) : get_group_id(0)) * get_local_size(1) + get_local_id(1);
    const uint sp = get_group_id(1);
    const uint lane = get_sub_group_local_id();
    if (n >= n_out || sp >= split_k) return;

    const uint n_blocks = k >> 8u;
    const uint blk_per_sp = (n_blocks + split_k - 1u) / split_k;
    const uint b_start = sp * blk_per_sp;
    const uint b_end = min(b_start + blk_per_sp, n_blocks);
    const ulong row_bytes = (ulong)n_blocks * 136ul;
    __global const uchar *w_row = weights + (ulong)n * row_bytes;

    // Schneller B1-Pfad: 1x 8-B uint2-Header-Load + 2x 64-B uint-Loads für qs[128] + float4 für act (Neon-2)
    if (rows == 1u) {
        float acc = 0.0f;
        for (uint blk = b_start; blk < b_end; ++blk)
            acc = independent_iq4_xs(w_row, act, lane, blk, acc);
        const float sum = sub_group_reduce_add(acc);
        if (lane == 0u) out[(ulong)sp * n_out + n] = sum;
        return;
    }
    if (get_num_groups(2) > 1 || rows <= 8u) {
        const uint rb = (rows <= 4u) ? 4u : 8u;
        const uint first = (get_num_groups(2) > 1) ? (get_group_id(0) * rb) : 0u;
        const uint r_rem = (rows > first) ? min(rb, rows - first) : 0u;
        if (r_rem == 0u) return;
        if (r_rem == 1u) {
            float acc = 0.0f;
            __global const float *ar = act + (ulong)first * k;
            for (uint blk = b_start; blk < b_end; ++blk)
                acc = independent_iq4_xs(w_row, ar, lane, blk, acc);
            const float sum = sub_group_reduce_add(acc);
            if (lane == 0u) out[((ulong)sp * rows + first) * n_out + n] = sum;
            return;
        }
        const uint off4 = (lane & 3u) * 4u;
        #define RUN_IQ4XS_BATCH(N) do { \
            float acc[N] = {0}; \
            const __global float *act0 = act + (ulong)first * k + off4; \
            for (uint blk = b_start; blk < b_end; ++blk) { \
                __global const uchar *bp = w_row + (ulong)blk * 136ul; \
                const uint2 hdr = *((__global const uint2 *)bp); \
                const float d = f16_bits_to_f32((ushort)(hdr.s0 & 0xFFFFu)); \
                const ushort sc_h = (ushort)(hdr.s0 >> 16u); \
                const uchar sc_l[4] = { \
                    (uchar)(hdr.s1 & 0xFFu), (uchar)((hdr.s1 >> 8u) & 0xFFu), \
                    (uchar)((hdr.s1 >> 16u) & 0xFFu), (uchar)(hdr.s1 >> 24u) \
                }; \
                __global const uint *qs_u32 = (__global const uint *)(bp + 8u); \
                const uint q32_0 = qs_u32[lane]; \
                const uint q32_1 = qs_u32[16u + lane]; \
                const uint k_base = blk << 8u; \
                _Pragma("unroll") \
                for (uint pass = 0u; pass < 2u; ++pass) { \
                    const uint q32 = (pass == 0u) ? q32_0 : q32_1; \
                    const uint ib = pass * 4u + (lane >> 2u); \
                    const uint ls_lo = (sc_l[ib >> 1u] >> ((ib & 1u) * 4u)) & 0x0Fu; \
                    const uint ls_hi = (sc_h >> (ib * 2u)) & 0x03u; \
                    const float dl = d * (float)((int)(ls_lo | (ls_hi << 4u)) - 32); \
                    const uchar qb0 = (uchar)(q32 & 0xFFu), qb1 = (uchar)((q32 >> 8u) & 0xFFu); \
                    const uchar qb2 = (uchar)((q32 >> 16u) & 0xFFu), qb3 = (uchar)(q32 >> 24u); \
                    const float w00 = (float)IQ4NL_TABLE[qb0 & 0x0Fu], w10 = (float)IQ4NL_TABLE[qb0 >> 4u]; \
                    const float w01 = (float)IQ4NL_TABLE[qb1 & 0x0Fu], w11 = (float)IQ4NL_TABLE[qb1 >> 4u]; \
                    const float w02 = (float)IQ4NL_TABLE[qb2 & 0x0Fu], w12 = (float)IQ4NL_TABLE[qb2 >> 4u]; \
                    const float w03 = (float)IQ4NL_TABLE[qb3 & 0x0Fu], w13 = (float)IQ4NL_TABLE[qb3 >> 4u]; \
                    const uint k0 = k_base + ib * 32u; \
                    _Pragma("unroll") \
                    for (uint j = 0u; j < N; ++j) { \
                        const uint rj = (first + j < rows) ? j : (rows - 1u - first); \
                        __global const float *ar = act0 + (ulong)rj * k + k0; \
                        const float4 a0 = vload4(0, ar); \
                        const float4 a1 = vload4(0, ar + 16u); \
                        float dot = mad(w00, a0.s0, w10 * a1.s0); \
                        dot = mad(w01, a0.s1, mad(w11, a1.s1, dot)); \
                        dot = mad(w02, a0.s2, mad(w12, a1.s2, dot)); \
                        dot = mad(w03, a0.s3, mad(w13, a1.s3, dot)); \
                        acc[j] = mad(dl, dot, acc[j]); \
                    } \
                } \
            } \
            _Pragma("unroll") \
            for (uint j = 0u; j < N; ++j) { \
                const float sum = sub_group_reduce_add(acc[j]); \
                if (lane == 0u && j < r_rem) out[((ulong)sp * rows + first + j) * n_out + n] = sum; \
            } \
        } while (0)
        if (r_rem == 2u) { RUN_IQ4XS_BATCH(2u); }
        else if (r_rem == 3u) { RUN_IQ4XS_BATCH(3u); }
        else if (r_rem <= 4u) { RUN_IQ4XS_BATCH(4u); }
        else { RUN_IQ4XS_BATCH(8u); }
        #undef RUN_IQ4XS_BATCH
        return;
    }

    for (uint r0 = 0u; r0 < rows; r0 += 4u) {
        const uint r_cnt = min(4u, rows - r0);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (uint blk = b_start; blk < b_end; ++blk) {
            __global const uchar *bp = w_row + (ulong)blk * 136ul;
            const ushort d_bits = (ushort)bp[0] | ((ushort)bp[1] << 8u);
            const float d = f16_bits_to_f32(d_bits);
            const ushort sc_h = (ushort)bp[2] | ((ushort)bp[3] << 8u);
            const uchar sl0 = bp[4], sl1 = bp[5], sl2 = bp[6], sl3 = bp[7];
            const uchar sc_l[4] = { sl0, sl1, sl2, sl3 };
            __global const uchar *qs = bp + 8u;
            const uint k_base = blk << 8u;

            #pragma unroll
            for (uint ib = 0u; ib < 8u; ++ib) {
                const uint ls_lo = (sc_l[ib >> 1u] >> ((ib & 1u) * 4u)) & 0x0Fu;
                const uint ls_hi = (sc_h >> (ib * 2u)) & 0x03u;
                const float dl = d * (float)((int)(ls_lo | (ls_hi << 4u)) - 32);

                const uchar qb = qs[ib * 16u + lane];
                const float w0 = dl * (float)IQ4NL_TABLE[qb & 0x0Fu];
                const float w1 = dl * (float)IQ4NL_TABLE[qb >> 4u];
                const uint k0 = k_base + ib * 32u + lane;
                const uint k1 = k0 + 16u;

                acc0 = mad(w0, act[(ulong)(r0 + 0u) * k + k0], mad(w1, act[(ulong)(r0 + 0u) * k + k1], acc0));
                if (r_cnt > 1u) acc1 = mad(w0, act[(ulong)(r0 + 1u) * k + k0], mad(w1, act[(ulong)(r0 + 1u) * k + k1], acc1));
                if (r_cnt > 2u) acc2 = mad(w0, act[(ulong)(r0 + 2u) * k + k0], mad(w1, act[(ulong)(r0 + 2u) * k + k1], acc2));
                if (r_cnt > 3u) acc3 = mad(w0, act[(ulong)(r0 + 3u) * k + k0], mad(w1, act[(ulong)(r0 + 3u) * k + k1], acc3));
            }
        }

        const float t0 = sub_group_reduce_add(acc0);
        const float t1 = sub_group_reduce_add(acc1);
        const float t2 = sub_group_reduce_add(acc2);
        const float t3 = sub_group_reduce_add(acc3);
        if (lane == 0u) {
            const ulong sp_off = (ulong)sp * (ulong)rows * (ulong)n_out;
            out[sp_off + (ulong)(r0 + 0u) * n_out + n] = t0;
            if (r_cnt > 1u) out[sp_off + (ulong)(r0 + 1u) * n_out + n] = t1;
            if (r_cnt > 2u) out[sp_off + (ulong)(r0 + 2u) * n_out + n] = t2;
            if (r_cnt > 3u) out[sp_off + (ulong)(r0 + 3u) * n_out + n] = t3;
        }
    }
}

// -----------------------------------------------------------------------------
// 9. Native GGUF BF16 GEMV (20 QSA K/V-Projektionen, B1..B4, Split-K, SG16)
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_bf16_gemv(
    __global const ushort *weights, // [n_out, k]
    __global const float *act,      // [rows, k]
    __global float *out,            // [split_k, rows, n_out]
    const uint n_out,
    const uint k,
    const uint rows,
    const uint split_k
) {
    const uint n = get_group_id(0) * get_local_size(1) + get_local_id(1);
    const uint sp = get_group_id(1);
    const uint lane = get_sub_group_local_id();
    if (n >= n_out || sp >= split_k) return;

    const uint k_per_sp = ((k + split_k - 1u) / split_k + 15u) & ~15u;
    const uint k_start = sp * k_per_sp;
    const uint k_end = min(k_start + k_per_sp, k);
    __global const ushort *w_row = weights + (ulong)n * k;

    if (rows <= 8u) {
        #define RUN_BF16_BATCH(N) do { \
            float acc[N] = {0}; \
            for (uint ki = k_start + lane; ki < k_end; ki += 16u) { \
                const float w = as_float((uint)w_row[ki] << 16u); \
                _Pragma("unroll") \
                for (uint j = 0u; j < N; ++j) { \
                    const ulong r = min(j, rows - 1u); \
                    acc[j] = mad(w, act[r * k + ki], acc[j]); \
                } \
            } \
            const ulong sp_off = (ulong)sp * (ulong)rows * (ulong)n_out; \
            _Pragma("unroll") \
            for (uint j = 0u; j < N; ++j) { \
                const float t = sub_group_reduce_add(acc[j]); \
                if (lane == 0u && j < rows) out[sp_off + (ulong)j * n_out + n] = t; \
            } \
        } while (0)
        if (rows == 1u) { RUN_BF16_BATCH(1u); }
        else if (rows == 2u) { RUN_BF16_BATCH(2u); }
        else if (rows == 3u) { RUN_BF16_BATCH(3u); }
        else if (rows == 4u) { RUN_BF16_BATCH(4u); }
        else { RUN_BF16_BATCH(8u); }
        #undef RUN_BF16_BATCH
        return;
    }

    for (uint r0 = 0u; r0 < rows; r0 += 4u) {
        const uint r_cnt = min(4u, rows - r0);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (uint ki = k_start + lane; ki < k_end; ki += 16u) {
            const float w = as_float((uint)w_row[ki] << 16u);
            acc0 = mad(w, act[(ulong)(r0 + 0u) * k + ki], acc0);
            if (r_cnt > 1u) acc1 = mad(w, act[(ulong)(r0 + 1u) * k + ki], acc1);
            if (r_cnt > 2u) acc2 = mad(w, act[(ulong)(r0 + 2u) * k + ki], acc2);
            if (r_cnt > 3u) acc3 = mad(w, act[(ulong)(r0 + 3u) * k + ki], acc3);
        }

        const float t0 = sub_group_reduce_add(acc0);
        const float t1 = sub_group_reduce_add(acc1);
        const float t2 = sub_group_reduce_add(acc2);
        const float t3 = sub_group_reduce_add(acc3);
        if (lane == 0u) {
            const ulong sp_off = (ulong)sp * (ulong)rows * (ulong)n_out;
            out[sp_off + (ulong)(r0 + 0u) * n_out + n] = t0;
            if (r_cnt > 1u) out[sp_off + (ulong)(r0 + 1u) * n_out + n] = t1;
            if (r_cnt > 2u) out[sp_off + (ulong)(r0 + 2u) * n_out + n] = t2;
            if (r_cnt > 3u) out[sp_off + (ulong)(r0 + 3u) * n_out + n] = t3;
        }
    }
}

// -----------------------------------------------------------------------------
// 10. Kausale QSA-Decode-Attention direkt auf IKV4G401 (2112 B / Vierergruppe)
//     Format IKV4G401 (#16): je Token 512 B INT4 (K0[128], K1[128], V0[128], V1[128],
//     signed 2er-Komplement, gerade Dim im unteren Nibble) + 4 FP32-Skalen ab Byte 512
//     (sK0, sK1, sV0, sV1). 16 Query-Köpfe, 2 KV-Köpfe (8 Q-Köpfe je KV-Kopf), D = 256.
//     Global: (16 * n_q_heads, batch, 1), Local: (16, 1, 1) -> 1 SG16 je (q_head, batch).
//     Replay-fähig: liest Gruppen-IDs + Anzahl aus festen Gerätepuffern.
// -----------------------------------------------------------------------------
inline void fwht256_o16(float x[16], const uint lane) {
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        float a = x[i * 2u], b = x[i * 2u + 1u];
        x[i * 2u] = a + b; x[i * 2u + 1u] = a - b;
    }
    #pragma unroll
    for (uint bit = 1u; bit <= 8u; bit <<= 1u) {
        bool hi = (lane & bit) != 0u;
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) {
            float y = intel_sub_group_shuffle_xor(x[k], bit);
            x[k] = hi ? (y - x[k]) : (x[k] + y);
        }
    }
    #pragma unroll
    for (uint i = 0u; i < 8u; i += 2u) {
        float a0 = x[i * 2u], b0 = x[(i + 1u) * 2u];
        float a1 = x[i * 2u + 1u], b1 = x[(i + 1u) * 2u + 1u];
        x[i * 2u] = a0 + b0; x[(i + 1u) * 2u] = a0 - b0;
        x[i * 2u + 1u] = a1 + b1; x[(i + 1u) * 2u + 1u] = a1 - b1;
    }
    #pragma unroll
    for (uint base = 0u; base < 8u; base += 4u) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            uint i0 = base + j, i1 = base + j + 2u;
            float a0 = x[i0 * 2u], b0 = x[i1 * 2u];
            float a1 = x[i0 * 2u + 1u], b1 = x[i1 * 2u + 1u];
            x[i0 * 2u] = a0 + b0; x[i1 * 2u] = a0 - b0;
            x[i0 * 2u + 1u] = a1 + b1; x[i1 * 2u + 1u] = a1 - b1;
        }
    }
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint i0 = j, i1 = j + 4u;
        float a0 = x[i0 * 2u], b0 = x[i1 * 2u];
        float a1 = x[i0 * 2u + 1u], b1 = x[i1 * 2u + 1u];
        x[i0 * 2u] = a0 + b0; x[i1 * 2u] = a0 - b0;
        x[i0 * 2u + 1u] = a1 + b1; x[i1 * 2u + 1u] = a1 - b1;
    }
}

inline float decode_s4_lo(uchar b) {
    int v = (int)(b & 0x0Fu);
    return (float)(v >= 8 ? v - 16 : v);
}

inline float decode_s4_hi(uchar b) {
    int v = (int)(b >> 4u);
    return (float)(v >= 8 ? v - 16 : v);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_qsa_attention_ikv4(
    __global const float *q_all,         // [batch, n_q_heads, 256]
    __global const uchar *kv_groups,     // [num_groups_in_pool, 2112] (IKV4G401)
    __global const uint *selected_ids,   // [batch, max_groups] (Gerätepuffer, Replay-fest)
    __global const uint *n_selected,     // [batch] Anzahl vollständiger Gruppen (<= 512)
    __global const uchar *tail_group,    // [batch, 2112] aktuelle unvollständige Gruppe
    __global const uint *n_tail,         // [batch] Anzahl gültiger Tail-Tokens (0..=3)
    __global float *out_all,             // [batch, n_q_heads, 256]
    const uint n_q_heads,
    const uint max_groups,
    const float scale                    // 1 / sqrt(256) = 0.0625
) {
    const uint qh = get_group_id(0);
    const uint b = get_group_id(1);
    const uint lane = get_sub_group_local_id();
    if (qh >= n_q_heads) return;

    const uint kvh = qh / (n_q_heads / 2u); // 0 oder 1
    __global const float *q = q_all + ((ulong)b * n_q_heads + qh) * 256ul;

    // 256 Dimensionen auf 16 Lanes verteilt -> 16 Elemente je Lane in Registern (8 Byte-Paare).
    float q_reg[16];
    float o_reg[16];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const uint d0 = (lane + i * 16u) * 2u;
        q_reg[i * 2u]      = q[d0];
        q_reg[i * 2u + 1u] = q[d0 + 1u];
        o_reg[i * 2u]      = 0.0f;
        o_reg[i * 2u + 1u] = 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;

    const uint ng = n_selected[b];
    __global const uint *gids = selected_ids + (ulong)b * max_groups;
    const uint k_off = kvh * 128u;
    const uint v_off = 256u + kvh * 128u;

    // 1. Alle ausgewählten vollständigen Vierergruppen
    for (uint gi = 0u; gi < ng; ++gi) {
        __global const uchar *grp = kv_groups + (ulong)gids[gi] * 2080ul;
        for (uint t = 0u; t < 4u; ++t) {
            __global const uchar *tok = grp + (ulong)t * 520ul;
            __global const half *scales = (__global const half *)(tok + 512u);
            const float sk = vload_half(kvh, scales);
            const float sv = vload_half(2u + kvh, scales);

            float dot = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uchar kb = tok[k_off + lane + i * 16u];
                dot = mad(q_reg[i * 2u], decode_s4_lo(kb), mad(q_reg[i * 2u + 1u], decode_s4_hi(kb), dot));
            }
            const float score = sub_group_reduce_add(dot) * sk * scale;
            const float m_new = fmax(m_max, score);
            const float alpha = exp(m_max - m_new);
            const float p = exp(score - m_new);
            l_sum = l_sum * alpha + p;
            m_max = m_new;

            const float pv = p * sv;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uchar vb = tok[v_off + lane + i * 16u];
                o_reg[i * 2u]      = mad(pv, decode_s4_lo(vb), o_reg[i * 2u] * alpha);
                o_reg[i * 2u + 1u] = mad(pv, decode_s4_hi(vb), o_reg[i * 2u + 1u] * alpha);
            }
        }
    }

    // 2. Resttokens (0..=3) aus der aktuellen Teilgruppe
    const uint nt = n_tail[b];
    __global const uchar *tgrp = tail_group + (ulong)b * 2080ul;
    for (uint t = 0u; t < nt; ++t) {
        __global const uchar *tok = tgrp + (ulong)t * 520ul;
        __global const half *scales = (__global const half *)(tok + 512u);
        const float sk = vload_half(kvh, scales);
        const float sv = vload_half(2u + kvh, scales);

        float dot = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uchar kb = tok[k_off + lane + i * 16u];
            dot = mad(q_reg[i * 2u], decode_s4_lo(kb), mad(q_reg[i * 2u + 1u], decode_s4_hi(kb), dot));
        }
        const float score = sub_group_reduce_add(dot) * sk * scale;
        const float m_new = fmax(m_max, score);
        const float alpha = exp(m_max - m_new);
        const float p = exp(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        const float pv = p * sv;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uchar vb = tok[v_off + lane + i * 16u];
            o_reg[i * 2u]      = mad(pv, decode_s4_lo(vb), o_reg[i * 2u] * alpha);
            o_reg[i * 2u + 1u] = mad(pv, decode_s4_hi(vb), o_reg[i * 2u + 1u] * alpha);
        }
    }

    fwht256_o16(o_reg, lane);
    const float inv_l = (l_sum > 0.0f) ? (0.0625f / l_sum) : 0.0f;
    __global float *out = out_all + ((ulong)b * n_q_heads + qh) * 256ul;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const uint d0 = (lane + i * 16u) * 2u;
        out[d0]      = o_reg[i * 2u] * inv_l;
        out[d0 + 1u] = o_reg[i * 2u + 1u] * inv_l;
    }
}

// -----------------------------------------------------------------------------
// 11. MoE Top-8 Router (256 Experten -> Top-8 IDs & normierte Gewichte, SG16)
//     Global: (16 * rows, 1, 1), Local: (16, 1, 1), 0 SLM, Replay-fähig.
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_moe_router_topk8(
    __global const float *logits,   // [rows, 256]
    __global uint *top_ids,         // [rows, 8]
    __global float *top_weights     // [rows, 8]
) {
    const uint row = get_group_id(0);
    const uint lane = get_sub_group_local_id();
    __global const float *lr = logits + (ulong)row * 256ul;

    // 16 Experten je Lane in Registern (256 / 16 = 16)
    float vals[16];
    float local_max = -1e30f;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        float v = lr[lane * 16u + i];
        vals[i] = isnan(v) ? -1e30f : v;
        local_max = fmax(local_max, vals[i]);
    }
    const float max_v = sub_group_reduce_max(local_max);

    float local_sum = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        vals[i] = exp(vals[i] - max_v);
        local_sum += vals[i];
    }
    const float inv_sum = 1.0f / sub_group_reduce_add(local_sum);
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        vals[i] *= inv_sum;
    }

    // 8 Runden deterministisches Subgroup-Argmax (kleinerer Index gewinnt bei Gleichstand)
    uint chosen_id[8];
    float chosen_w[8];
    float top_sum = 0.0f;

    for (uint k = 0u; k < 8u; ++k) {
        float best_v = -1.0f;
        uint best_idx = 256u;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            const uint idx = lane * 16u + i;
            if (vals[i] > best_v || (vals[i] == best_v && idx < best_idx)) {
                best_v = vals[i];
                best_idx = idx;
            }
        }
        const float g_max = sub_group_reduce_max(best_v);
        const uint cand_idx = (best_v == g_max) ? best_idx : 256u;
        const uint win_idx = sub_group_reduce_min(cand_idx);

        // Gewinner ausmaskieren
        if (win_idx >= lane * 16u && win_idx < (lane + 1u) * 16u) {
            vals[win_idx - lane * 16u] = -2.0f;
        }
        chosen_id[k] = win_idx;
        chosen_w[k] = g_max;
        top_sum += g_max;
    }

    if (lane == 0u) {
        const float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : 0.125f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            top_ids[(ulong)row * 8ul + k] = chosen_id[k];
            top_weights[(ulong)row * 8ul + k] = chosen_w[k] * inv_top;
        }
    }
}

// -----------------------------------------------------------------------------
// 12. MoE Combine: out = [residual +] sum_{k=0..7} w[k] * routed_out[k] + shared_w * shared_out
//     Korrektur #71/#80/#81 (Neon-2): Shared-Expert-Gate shared_w[row] = sigmoid(<shexp_gate, x>),
//     Rangfolge 0..7 + Shared wie forward.rs::moe, optionaler residual-Zeiger (NULL für HC-Scatter).
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_moe_combine_f32(
    __global const float *routed_out,   // [rows, 8, dim]
    __global const float *top_weights,  // [rows, 8]
    __global const float *shared_out,   // [rows, dim]
    __global const float *shared_w,     // [rows] = sigmoid(<ffn_gate_inp_shexp, x>)
    __global const float *residual,     // [rows, dim] oder NULL (bei anschließendem HC-Scatter)
    __global float *out,                // [rows, dim]
    const uint dim,
    const uint rows
) {
    const uint d = get_global_id(0);
    const uint row = get_global_id(1);
    if (d >= dim || row >= rows) return;

    // Rangfolge 0..7 zuerst, dann Shared-Expert mit Gate shared_w[row] (wie forward.rs:254-261).
    float acc = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const float w = top_weights[(ulong)row * 8ul + k];
        acc = mad(w, routed_out[((ulong)row * 8ul + k) * dim + d], acc);
    }
    acc = mad(shared_w[row], shared_out[(ulong)row * dim + d], acc);
    if (residual != 0) {
        acc += residual[(ulong)row * dim + d];
    }
    out[(ulong)row * dim + d] = acc;
}

// -----------------------------------------------------------------------------
// 13. Native GGUF F32 GEMV (MoE-Router ffn_gate_inp.weight [256, 2048], SG16)
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_f32_gemv(
    __global const float *weights,  // [n_out, k]
    __global const float *act,      // [rows, k]
    __global float *out,            // [split_k, rows, n_out]
    const uint n_out,
    const uint k,
    const uint rows,
    const uint split_k
) {
    const uint n = get_group_id(0) * get_local_size(1) + get_local_id(1);
    const uint sp = get_group_id(1);
    const uint lane = get_sub_group_local_id();
    if (n >= n_out || sp >= split_k) return;

    const uint k_per_sp = ((k + split_k - 1u) / split_k + 15u) & ~15u;
    const uint k_start = sp * k_per_sp;
    const uint k_end = min(k_start + k_per_sp, k);
    __global const float *w_row = weights + (ulong)n * k;

    if (rows <= 8u) {
        #define RUN_F32_BATCH(N) do { \
            float acc[N] = {0}; \
            for (uint ki = k_start + lane; ki < k_end; ki += 16u) { \
                const float w = w_row[ki]; \
                _Pragma("unroll") \
                for (uint j = 0u; j < N; ++j) { \
                    const ulong r = min(j, rows - 1u); \
                    acc[j] = mad(w, act[r * k + ki], acc[j]); \
                } \
            } \
            const ulong sp_off = (ulong)sp * (ulong)rows * (ulong)n_out; \
            _Pragma("unroll") \
            for (uint j = 0u; j < N; ++j) { \
                const float t = sub_group_reduce_add(acc[j]); \
                if (lane == 0u && j < rows) out[sp_off + (ulong)j * n_out + n] = t; \
            } \
        } while (0)
        if (rows == 1u) { RUN_F32_BATCH(1u); }
        else if (rows == 2u) { RUN_F32_BATCH(2u); }
        else if (rows == 3u) { RUN_F32_BATCH(3u); }
        else if (rows == 4u) { RUN_F32_BATCH(4u); }
        else { RUN_F32_BATCH(8u); }
        #undef RUN_F32_BATCH
        return;
    }

    for (uint r0 = 0u; r0 < rows; r0 += 4u) {
        const uint r_cnt = min(4u, rows - r0);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (uint ki = k_start + lane; ki < k_end; ki += 16u) {
            const float w = w_row[ki];
            acc0 = mad(w, act[(ulong)(r0 + 0u) * k + ki], acc0);
            if (r_cnt > 1u) acc1 = mad(w, act[(ulong)(r0 + 1u) * k + ki], acc1);
            if (r_cnt > 2u) acc2 = mad(w, act[(ulong)(r0 + 2u) * k + ki], acc2);
            if (r_cnt > 3u) acc3 = mad(w, act[(ulong)(r0 + 3u) * k + ki], acc3);
        }

        const float t0 = sub_group_reduce_add(acc0);
        const float t1 = sub_group_reduce_add(acc1);
        const float t2 = sub_group_reduce_add(acc2);
        const float t3 = sub_group_reduce_add(acc3);
        if (lane == 0u) {
            const ulong sp_off = (ulong)sp * (ulong)rows * (ulong)n_out;
            out[sp_off + (ulong)(r0 + 0u) * n_out + n] = t0;
            if (r_cnt > 1u) out[sp_off + (ulong)(r0 + 1u) * n_out + n] = t1;
            if (r_cnt > 2u) out[sp_off + (ulong)(r0 + 2u) * n_out + n] = t2;
            if (r_cnt > 3u) out[sp_off + (ulong)(r0 + 3u) * n_out + n] = t3;
        }
    }
}

// -----------------------------------------------------------------------------
// 14. Split-KV Flash-Decoding auf IKV4G401 (256..512 SG16 statt 16!)
//     Global: (16 * n_q_heads, split_kv, batch), Local: (16, 1, 1)
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_qsa_attention_ikv4_split(
    __global const float *q_all,
    __global const uchar *kv_groups,
    __global const uint  *selected_ids,
    __global const uint  *n_selected,
    __global const uchar *tail_group,
    __global const uint  *n_tail,
    __global float       *part_o,
    __global float       *part_ml,
    const uint n_q_heads,
    const uint max_groups,
    const uint split_kv,
    const float scale
) {
    const uint qh = get_group_id(0);
    const uint s  = get_group_id(1);
    const uint b  = get_group_id(2);
    const uint lane = get_sub_group_local_id();
    if (qh >= n_q_heads || s >= split_kv) return;

    const uint kvh = qh / (n_q_heads / 2u);
    __global const float *q = q_all + ((ulong)b * n_q_heads + qh) * 256ul;

    float q_reg[16];
    float o_reg[16];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const uint d0 = (lane + i * 16u) * 2u;
        q_reg[i * 2u]      = q[d0];
        q_reg[i * 2u + 1u] = q[d0 + 1u];
        o_reg[i * 2u]      = 0.0f;
        o_reg[i * 2u + 1u] = 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;

    const uint ng = n_selected[b];
    const uint g_per_s = (ng + split_kv - 1u) / split_kv;
    const uint g_start = s * g_per_s;
    const uint g_end   = min(g_start + g_per_s, ng);

    __global const uint *gids = selected_ids + (ulong)b * max_groups;
    const uint k_off = kvh * 128u;
    const uint v_off = 256u + kvh * 128u;

    for (uint gi = g_start; gi < g_end; ++gi) {
        __global const uchar *grp = kv_groups + (ulong)gids[gi] * 2080ul;
        for (uint t = 0u; t < 4u; ++t) {
            __global const uchar *tok = grp + (ulong)t * 520ul;
            __global const half *scales = (__global const half *)(tok + 512u);
            const float sk = vload_half(kvh, scales);
            const float sv = vload_half(2u + kvh, scales);

            float dot = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uchar kb = tok[k_off + lane + i * 16u];
                dot = mad(q_reg[i * 2u], decode_s4_lo(kb), mad(q_reg[i * 2u + 1u], decode_s4_hi(kb), dot));
            }
            const float score = sub_group_reduce_add(dot) * sk * scale;
            const float m_new = fmax(m_max, score);
            const float alpha = exp(m_max - m_new);
            const float p = exp(score - m_new);
            l_sum = l_sum * alpha + p;
            m_max = m_new;

            const float pv = p * sv;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uchar vb = tok[v_off + lane + i * 16u];
                o_reg[i * 2u]      = mad(pv, decode_s4_lo(vb), o_reg[i * 2u] * alpha);
                o_reg[i * 2u + 1u] = mad(pv, decode_s4_hi(vb), o_reg[i * 2u + 1u] * alpha);
            }
        }
    }

    if (s == 0u) {
        const uint nt = n_tail[b];
        __global const uchar *tgrp = tail_group + (ulong)b * 2080ul;
        for (uint t = 0u; t < nt; ++t) {
            __global const uchar *tok = tgrp + (ulong)t * 520ul;
            __global const half *scales = (__global const half *)(tok + 512u);
            const float sk = vload_half(kvh, scales);
            const float sv = vload_half(2u + kvh, scales);

            float dot = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uchar kb = tok[k_off + lane + i * 16u];
                dot = mad(q_reg[i * 2u], decode_s4_lo(kb), mad(q_reg[i * 2u + 1u], decode_s4_hi(kb), dot));
            }
            const float score = sub_group_reduce_add(dot) * sk * scale;
            const float m_new = fmax(m_max, score);
            const float alpha = exp(m_max - m_new);
            const float p = exp(score - m_new);
            l_sum = l_sum * alpha + p;
            m_max = m_new;

            const float pv = p * sv;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uchar vb = tok[v_off + lane + i * 16u];
                o_reg[i * 2u]      = mad(pv, decode_s4_lo(vb), o_reg[i * 2u] * alpha);
                o_reg[i * 2u + 1u] = mad(pv, decode_s4_hi(vb), o_reg[i * 2u + 1u] * alpha);
            }
        }
    }

    const ulong base_s = (((ulong)b * n_q_heads + qh) * split_kv + s);
    __global float *po = part_o + base_s * 256ul;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const uint d0 = (lane + i * 16u) * 2u;
        po[d0]      = o_reg[i * 2u];
        po[d0 + 1u] = o_reg[i * 2u + 1u];
    }
    if (lane == 0u) {
        part_ml[base_s * 2ul]      = m_max;
        part_ml[base_s * 2ul + 1u] = l_sum;
    }
}

// -----------------------------------------------------------------------------
// 15. Split-KV Log-Sum-Exp Reduce (kombiniert split_kv Teil-Outputs exakt)
//     Global: (16 * n_q_heads, batch, 1), Local: (16, 1, 1)
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_qsa_reduce_f32(
    __global const float *part_o,   // [batch, n_q_heads, split_kv, 256]
    __global const float *part_ml,  // [batch, n_q_heads, split_kv, 2]
    __global float       *out_all,  // [batch, n_q_heads, 256]
    const uint n_q_heads,
    const uint split_kv
) {
    const uint qh = get_group_id(0);
    const uint b  = get_group_id(1);
    const uint lane = get_sub_group_local_id();
    if (qh >= n_q_heads) return;

    const ulong head_base = ((ulong)b * n_q_heads + qh) * split_kv;

    float m_glob = -1e30f;
    for (uint s = 0u; s < split_kv; ++s) {
        const float ls = part_ml[(head_base + s) * 2ul + 1u];
        if (ls > 0.0f) {
            m_glob = fmax(m_glob, part_ml[(head_base + s) * 2ul]);
        }
    }

    float o_acc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) o_acc[i] = 0.0f;

    float l_glob = 0.0f;
    for (uint s = 0u; s < split_kv; ++s) {
        const float ms = part_ml[(head_base + s) * 2ul];
        const float ls = part_ml[(head_base + s) * 2ul + 1u];
        if (ls > 0.0f) {
            const float w = exp(ms - m_glob);
            l_glob += ls * w;
            __global const float *po = part_o + (head_base + s) * 256ul;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint d0 = (lane + i * 16u) * 2u;
                o_acc[i * 2u]      = mad(w, po[d0], o_acc[i * 2u]);
                o_acc[i * 2u + 1u] = mad(w, po[d0 + 1u], o_acc[i * 2u + 1u]);
            }
        }
    }

    fwht256_o16(o_acc, lane);
    const float inv_l = (l_glob > 0.0f) ? (0.0625f / l_glob) : 0.0f;
    __global float *out = out_all + ((ulong)b * n_q_heads + qh) * 256ul;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const uint d0 = (lane + i * 16u) * 2u;
        out[d0]      = o_acc[i * 2u] * inv_l;
        out[d0 + 1u] = o_acc[i * 2u + 1u] * inv_l;
    }
}

// -----------------------------------------------------------------------------
// 16. P1 Wave 1 (Neon): In-WG K-Split GEMVs (Original-GGUF-Skalen, 0 split_sum,
//     0 ULP bitgleich zu decode_*_gemv(split_k) + ik_split_sum!)
//     Local: (16, min(split_k, 8), 1), Grid: (n_out, ceil(rows / 8), 1), split_k <= 16.
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_q8_0_gemv_ks(
    __global const uchar *weights,  // [n_out, (k / 32) * 34]
    __global const float *act,      // [rows, k]
    __global float *out,            // [rows, n_out]
    const uint n_out,
    const uint k,
    const uint rows,
    const uint split_k
) {
    const uint n = get_group_id(0);
    const uint first = get_group_id(1) * 8u;
    const uint sg = get_local_id(1);
    const uint n_sg = get_local_size(1);
    const uint lane = get_sub_group_local_id();
    if (n >= n_out || first >= rows) return;

    const uint r_rem = min(8u, rows - first);
    const uint n_blocks = k >> 5u;
    const uint blk_per_sp = (n_blocks + split_k - 1u) / split_k;
    const ulong row_bytes = (ulong)n_blocks * 34ul;
    __global const uchar *w_row = weights + (ulong)n * row_bytes;
    const uint l2 = lane * 2u;

    __local float smem[16][8];

    if (r_rem == 1u) {
        __global const float *ar = act + (ulong)first * k;
        for (uint sp = sg; sp < split_k; sp += n_sg) {
            const uint b_start = sp * blk_per_sp;
            const uint b_end = min(b_start + blk_per_sp, n_blocks);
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
                const float2 a0 = vload2(0, ar + k0);
                const float2 a1 = vload2(0, ar + k0 + 32u);
                const float2 a2 = vload2(0, ar + k0 + 64u);
                const float2 a3 = vload2(0, ar + k0 + 96u);
                acc = mad(f16_bits_to_f32(d0b), mad((float)(char)(q0p & 0xFFu), a0.s0, (float)(char)(q0p >> 8u) * a0.s1), acc);
                acc = mad(f16_bits_to_f32(d1b), mad((float)(char)(q1p & 0xFFu), a1.s0, (float)(char)(q1p >> 8u) * a1.s1), acc);
                acc = mad(f16_bits_to_f32(d2b), mad((float)(char)(q2p & 0xFFu), a2.s0, (float)(char)(q2p >> 8u) * a2.s1), acc);
                acc = mad(f16_bits_to_f32(d3b), mad((float)(char)(q3p & 0xFFu), a3.s0, (float)(char)(q3p >> 8u) * a3.s1), acc);
            }
            for (; blk < b_end; ++blk)
                acc = independent_q8_0(w_row, ar, lane, blk, acc);
            const float sum = sub_group_reduce_add(acc);
            if (lane == 0u) smem[sp][0] = sum;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0u && lane == 0u) {
            float tot = 0.0f;
            for (uint s = 0u; s < split_k; ++s) tot += smem[s][0];
            out[(ulong)first * n_out + n] = tot;
        }
        return;
    }

    #define RUN_Q8_KS(N) do { \
        const __global float *act0 = act + (ulong)first * k + l2; \
        for (uint sp = sg; sp < split_k; sp += n_sg) { \
            const uint b_start = sp * blk_per_sp; \
            const uint b_end = min(b_start + blk_per_sp, n_blocks); \
            float acc[N] = {0}; \
            uint blk = b_start; \
            for (; blk + 3u < b_end; blk += 4u) { \
                __global const uchar *bp0 = w_row + (ulong)blk * 34ul; \
                __global const uchar *bp1 = bp0 + 34u; \
                __global const uchar *bp2 = bp0 + 68u; \
                __global const uchar *bp3 = bp0 + 102u; \
                const float d0 = f16_bits_to_f32(*((__global const ushort *)bp0)); \
                const float d1 = f16_bits_to_f32(*((__global const ushort *)bp1)); \
                const float d2 = f16_bits_to_f32(*((__global const ushort *)bp2)); \
                const float d3 = f16_bits_to_f32(*((__global const ushort *)bp3)); \
                const ushort q0p = ((__global const ushort *)(bp0 + 2u))[lane]; \
                const ushort q1p = ((__global const ushort *)(bp1 + 2u))[lane]; \
                const ushort q2p = ((__global const ushort *)(bp2 + 2u))[lane]; \
                const ushort q3p = ((__global const ushort *)(bp3 + 2u))[lane]; \
                const float q00 = (float)(char)(q0p & 0xFFu), q01 = (float)(char)(q0p >> 8u); \
                const float q10 = (float)(char)(q1p & 0xFFu), q11 = (float)(char)(q1p >> 8u); \
                const float q20 = (float)(char)(q2p & 0xFFu), q21 = (float)(char)(q2p >> 8u); \
                const float q30 = (float)(char)(q3p & 0xFFu), q31 = (float)(char)(q3p >> 8u); \
                const uint kb = blk << 5u; \
                _Pragma("unroll") \
                for (uint j = 0u; j < N; ++j) { \
                    const uint rj = min(j, r_rem - 1u); \
                    const __global float *ap = act0 + (ulong)rj * k + kb; \
                    const float2 a0 = vload2(0, ap); \
                    const float2 a1 = vload2(0, ap + 32u); \
                    const float2 a2 = vload2(0, ap + 64u); \
                    const float2 a3 = vload2(0, ap + 96u); \
                    acc[j] = mad(d0, mad(q00, a0.s0, q01 * a0.s1), acc[j]); \
                    acc[j] = mad(d1, mad(q10, a1.s0, q11 * a1.s1), acc[j]); \
                    acc[j] = mad(d2, mad(q20, a2.s0, q21 * a2.s1), acc[j]); \
                    acc[j] = mad(d3, mad(q30, a3.s0, q31 * a3.s1), acc[j]); \
                } \
            } \
            for (; blk < b_end; ++blk) { \
                __global const uchar *bp = w_row + (ulong)blk * 34ul; \
                const float d = f16_bits_to_f32(*((__global const ushort *)bp)); \
                const ushort qp = ((__global const ushort *)(bp + 2u))[lane]; \
                const float q0 = (float)(char)(qp & 0xFFu), q1 = (float)(char)(qp >> 8u); \
                const uint kb = blk << 5u; \
                _Pragma("unroll") \
                for (uint j = 0u; j < N; ++j) { \
                    const uint rj = min(j, r_rem - 1u); \
                    const float2 a = vload2(0, act0 + (ulong)rj * k + kb); \
                    acc[j] = mad(d, mad(q0, a.s0, q1 * a.s1), acc[j]); \
                } \
            } \
            _Pragma("unroll") \
            for (uint j = 0u; j < N; ++j) { \
                const float t = sub_group_reduce_add(acc[j]); \
                if (lane == 0u && j < r_rem) smem[sp][j] = t; \
            } \
        } \
    } while (0)

    if (r_rem == 2u) { RUN_Q8_KS(2u); }
    else if (r_rem == 3u) { RUN_Q8_KS(3u); }
    else if (r_rem == 4u) { RUN_Q8_KS(4u); }
    else { RUN_Q8_KS(8u); }
    #undef RUN_Q8_KS

    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0u && lane < r_rem) {
        float tot = 0.0f;
        for (uint s = 0u; s < split_k; ++s) tot += smem[s][lane];
        out[(ulong)(first + lane) * n_out + n] = tot;
    }
}

// -----------------------------------------------------------------------------
// 17. P1 Wave 1 (Neon): Fusionierter Shared-Expert Q8_0 gate+up+SwiGLU (Original-GGUF)
//     Local: (16, min(split_k, 8), 1), Grid: (n_out, ceil(rows / 8), 1), split_k <= 16.
//     0 ULP bitgleich zu gate_sh(split_k)+split_sum + up_sh(split_k)+split_sum + ik_swiglu!
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_q8_0_gu_swiglu_ks(
    __global const uchar *w_gate,   // [n_out, (k / 32) * 34]
    __global const uchar *w_up,     // [n_out, (k / 32) * 34]
    __global const float *act,      // [rows, k]
    __global float *out,            // [rows, n_out]
    const uint n_out,
    const uint k,
    const uint rows,
    const uint split_k
) {
    const uint n = get_group_id(0);
    const uint first = get_group_id(1) * 8u;
    const uint sg = get_local_id(1);
    const uint n_sg = get_local_size(1);
    const uint lane = get_sub_group_local_id();
    if (n >= n_out || first >= rows) return;

    const uint r_rem = min(8u, rows - first);
    const uint n_blocks = k >> 5u;
    const uint blk_per_sp = (n_blocks + split_k - 1u) / split_k;
    const ulong row_bytes = (ulong)n_blocks * 34ul;
    __global const uchar *wg_row = w_gate + (ulong)n * row_bytes;
    __global const uchar *wu_row = w_up   + (ulong)n * row_bytes;
    const uint l2 = lane * 2u;

    __local float smem_g[16][8];
    __local float smem_u[16][8];

    if (r_rem == 1u) {
        __global const float *ar = act + (ulong)first * k;
        for (uint sp = sg; sp < split_k; sp += n_sg) {
            const uint b_start = sp * blk_per_sp;
            const uint b_end = min(b_start + blk_per_sp, n_blocks);
            float acc_g = 0.0f, acc_u = 0.0f;
            uint blk = b_start;
            for (; blk + 3u < b_end; blk += 4u) {
                const uint k0 = (blk << 5u) + l2;
                const float2 a0 = vload2(0, ar + k0);
                const float2 a1 = vload2(0, ar + k0 + 32u);
                const float2 a2 = vload2(0, ar + k0 + 64u);
                const float2 a3 = vload2(0, ar + k0 + 96u);

                __global const uchar *gp0 = wg_row + (ulong)blk * 34ul;
                const float gd0 = f16_bits_to_f32(*((__global const ushort *)gp0));
                const float gd1 = f16_bits_to_f32(*((__global const ushort *)(gp0 + 34u)));
                const float gd2 = f16_bits_to_f32(*((__global const ushort *)(gp0 + 68u)));
                const float gd3 = f16_bits_to_f32(*((__global const ushort *)(gp0 + 102u)));
                const ushort gq0 = ((__global const ushort *)(gp0 + 2u))[lane];
                const ushort gq1 = ((__global const ushort *)(gp0 + 36u))[lane];
                const ushort gq2 = ((__global const ushort *)(gp0 + 70u))[lane];
                const ushort gq3 = ((__global const ushort *)(gp0 + 104u))[lane];
                acc_g = mad(gd0, mad((float)(char)(gq0 & 0xFFu), a0.s0, (float)(char)(gq0 >> 8u) * a0.s1), acc_g);
                acc_g = mad(gd1, mad((float)(char)(gq1 & 0xFFu), a1.s0, (float)(char)(gq1 >> 8u) * a1.s1), acc_g);
                acc_g = mad(gd2, mad((float)(char)(gq2 & 0xFFu), a2.s0, (float)(char)(gq2 >> 8u) * a2.s1), acc_g);
                acc_g = mad(gd3, mad((float)(char)(gq3 & 0xFFu), a3.s0, (float)(char)(gq3 >> 8u) * a3.s1), acc_g);

                __global const uchar *up0 = wu_row + (ulong)blk * 34ul;
                const float ud0 = f16_bits_to_f32(*((__global const ushort *)up0));
                const float ud1 = f16_bits_to_f32(*((__global const ushort *)(up0 + 34u)));
                const float ud2 = f16_bits_to_f32(*((__global const ushort *)(up0 + 68u)));
                const float ud3 = f16_bits_to_f32(*((__global const ushort *)(up0 + 102u)));
                const ushort uq0 = ((__global const ushort *)(up0 + 2u))[lane];
                const ushort uq1 = ((__global const ushort *)(up0 + 36u))[lane];
                const ushort uq2 = ((__global const ushort *)(up0 + 70u))[lane];
                const ushort uq3 = ((__global const ushort *)(up0 + 104u))[lane];
                acc_u = mad(ud0, mad((float)(char)(uq0 & 0xFFu), a0.s0, (float)(char)(uq0 >> 8u) * a0.s1), acc_u);
                acc_u = mad(ud1, mad((float)(char)(uq1 & 0xFFu), a1.s0, (float)(char)(uq1 >> 8u) * a1.s1), acc_u);
                acc_u = mad(ud2, mad((float)(char)(uq2 & 0xFFu), a2.s0, (float)(char)(uq2 >> 8u) * a2.s1), acc_u);
                acc_u = mad(ud3, mad((float)(char)(uq3 & 0xFFu), a3.s0, (float)(char)(uq3 >> 8u) * a3.s1), acc_u);
            }
            for (; blk < b_end; ++blk) {
                const float2 a = vload2(0, ar + (blk << 5u) + l2);
                __global const uchar *gp = wg_row + (ulong)blk * 34ul;
                const float gd = f16_bits_to_f32(*((__global const ushort *)gp));
                const ushort gq = ((__global const ushort *)(gp + 2u))[lane];
                acc_g = mad(gd, mad((float)(char)(gq & 0xFFu), a.s0, (float)(char)(gq >> 8u) * a.s1), acc_g);
                __global const uchar *up = wu_row + (ulong)blk * 34ul;
                const float ud = f16_bits_to_f32(*((__global const ushort *)up));
                const ushort uq = ((__global const ushort *)(up + 2u))[lane];
                acc_u = mad(ud, mad((float)(char)(uq & 0xFFu), a.s0, (float)(char)(uq >> 8u) * a.s1), acc_u);
            }
            const float sg_g = sub_group_reduce_add(acc_g);
            const float sg_u = sub_group_reduce_add(acc_u);
            if (lane == 0u) {
                smem_g[sp][0] = sg_g;
                smem_u[sp][0] = sg_u;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0u && lane == 0u) {
            float g = 0.0f, u = 0.0f;
            for (uint s = 0u; s < split_k; ++s) { g += smem_g[s][0]; u += smem_u[s][0]; }
            out[(ulong)first * n_out + n] = g * (1.0f / (1.0f + exp(-g))) * u;
        }
        return;
    }

    #define RUN_Q8_GU_KS(N) do { \
        const __global float *act0 = act + (ulong)first * k + l2; \
        for (uint sp = sg; sp < split_k; sp += n_sg) { \
            const uint b_start = sp * blk_per_sp; \
            const uint b_end = min(b_start + blk_per_sp, n_blocks); \
            float acc_g[N] = {0}; \
            float acc_u[N] = {0}; \
            uint blk = b_start; \
            for (; blk + 1u < b_end; blk += 2u) { \
                __global const uchar *gp0 = wg_row + (ulong)blk * 34ul; \
                __global const uchar *up0 = wu_row + (ulong)blk * 34ul; \
                const float gd0 = f16_bits_to_f32(*((__global const ushort *)gp0)); \
                const float gd1 = f16_bits_to_f32(*((__global const ushort *)(gp0 + 34u))); \
                const ushort gq0 = ((__global const ushort *)(gp0 + 2u))[lane]; \
                const ushort gq1 = ((__global const ushort *)(gp0 + 36u))[lane]; \
                const float g00 = (float)(char)(gq0 & 0xFFu), g01 = (float)(char)(gq0 >> 8u); \
                const float g10 = (float)(char)(gq1 & 0xFFu), g11 = (float)(char)(gq1 >> 8u); \
                const float ud0 = f16_bits_to_f32(*((__global const ushort *)up0)); \
                const float ud1 = f16_bits_to_f32(*((__global const ushort *)(up0 + 34u))); \
                const ushort uq0 = ((__global const ushort *)(up0 + 2u))[lane]; \
                const ushort uq1 = ((__global const ushort *)(up0 + 36u))[lane]; \
                const float u00 = (float)(char)(uq0 & 0xFFu), u01 = (float)(char)(uq0 >> 8u); \
                const float u10 = (float)(char)(uq1 & 0xFFu), u11 = (float)(char)(uq1 >> 8u); \
                const uint kb = blk << 5u; \
                _Pragma("unroll") \
                for (uint j = 0u; j < N; ++j) { \
                    const uint rj = min(j, r_rem - 1u); \
                    const __global float *ap = act0 + (ulong)rj * k + kb; \
                    const float2 a0 = vload2(0, ap); \
                    const float2 a1 = vload2(0, ap + 32u); \
                    acc_g[j] = mad(gd0, mad(g00, a0.s0, g01 * a0.s1), acc_g[j]); \
                    acc_g[j] = mad(gd1, mad(g10, a1.s0, g11 * a1.s1), acc_g[j]); \
                    acc_u[j] = mad(ud0, mad(u00, a0.s0, u01 * a0.s1), acc_u[j]); \
                    acc_u[j] = mad(ud1, mad(u10, a1.s0, u11 * a1.s1), acc_u[j]); \
                } \
            } \
            for (; blk < b_end; ++blk) { \
                __global const uchar *gp = wg_row + (ulong)blk * 34ul; \
                __global const uchar *up = wu_row + (ulong)blk * 34ul; \
                const float gd = f16_bits_to_f32(*((__global const ushort *)gp)); \
                const ushort gq = ((__global const ushort *)(gp + 2u))[lane]; \
                const float g0 = (float)(char)(gq & 0xFFu), g1 = (float)(char)(gq >> 8u); \
                const float ud = f16_bits_to_f32(*((__global const ushort *)up)); \
                const ushort uq = ((__global const ushort *)(up + 2u))[lane]; \
                const float u0 = (float)(char)(uq & 0xFFu), u1 = (float)(char)(uq >> 8u); \
                const uint kb = blk << 5u; \
                _Pragma("unroll") \
                for (uint j = 0u; j < N; ++j) { \
                    const uint rj = min(j, r_rem - 1u); \
                    const float2 a = vload2(0, act0 + (ulong)rj * k + kb); \
                    acc_g[j] = mad(gd, mad(g0, a.s0, g1 * a.s1), acc_g[j]); \
                    acc_u[j] = mad(ud, mad(u0, a.s0, u1 * a.s1), acc_u[j]); \
                } \
            } \
            _Pragma("unroll") \
            for (uint j = 0u; j < N; ++j) { \
                const float tg = sub_group_reduce_add(acc_g[j]); \
                const float tu = sub_group_reduce_add(acc_u[j]); \
                if (lane == 0u && j < r_rem) { smem_g[sp][j] = tg; smem_u[sp][j] = tu; } \
            } \
        } \
    } while (0)

    if (r_rem == 2u) { RUN_Q8_GU_KS(2u); }
    else if (r_rem == 3u) { RUN_Q8_GU_KS(3u); }
    else if (r_rem == 4u) { RUN_Q8_GU_KS(4u); }
    else { RUN_Q8_GU_KS(8u); }
    #undef RUN_Q8_GU_KS

    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0u && lane < r_rem) {
        float g = 0.0f, u = 0.0f;
        for (uint s = 0u; s < split_k; ++s) { g += smem_g[s][lane]; u += smem_u[s][lane]; }
        out[(ulong)(first + lane) * n_out + n] = g * (1.0f / (1.0f + exp(-g))) * u;
    }
}

// -----------------------------------------------------------------------------
// 18. P1 Wave 1 (Neon): In-WG K-Split F32 GEMV (0 split_sum, 0 ULP bitgleich!)
//     Local: (16, min(split_k, 8), 1), Grid: (n_out, ceil(rows / 8), 1), split_k <= 16.
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_f32_gemv_ks(
    __global const float *weights,  // [n_out, k]
    __global const float *act,      // [rows, k]
    __global float *out,            // [rows, n_out]
    const uint n_out,
    const uint k,
    const uint rows,
    const uint split_k
) {
    const uint n = get_group_id(0);
    const uint first = get_group_id(1) * 8u;
    const uint sg = get_local_id(1);
    const uint n_sg = get_local_size(1);
    const uint lane = get_sub_group_local_id();
    if (n >= n_out || first >= rows) return;

    const uint r_rem = min(8u, rows - first);
    const uint k_per_sp = ((k + split_k - 1u) / split_k + 15u) & ~15u;
    __global const float *w_row = weights + (ulong)n * k;

    __local float smem[16][8];

    if (r_rem == 1u) {
        __global const float *ar = act + (ulong)first * k;
        for (uint sp = sg; sp < split_k; sp += n_sg) {
            const uint k_start = sp * k_per_sp;
            const uint k_end = min(k_start + k_per_sp, k);
            float acc = 0.0f;
            #pragma unroll 4
            for (uint ki = k_start + lane; ki < k_end; ki += 16u) {
                acc = mad(w_row[ki], ar[ki], acc);
            }
            const float sum = sub_group_reduce_add(acc);
            if (lane == 0u) smem[sp][0] = sum;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0u && lane == 0u) {
            float tot = 0.0f;
            for (uint s = 0u; s < split_k; ++s) tot += smem[s][0];
            out[(ulong)first * n_out + n] = tot;
        }
        return;
    }

    #define RUN_F32_KS(N) do { \
        const __global float *act0 = act + (ulong)first * k; \
        for (uint sp = sg; sp < split_k; sp += n_sg) { \
            const uint k_start = sp * k_per_sp; \
            const uint k_end = min(k_start + k_per_sp, k); \
            float acc[N] = {0}; \
            _Pragma("unroll 4") \
            for (uint ki = k_start + lane; ki < k_end; ki += 16u) { \
                const float w = w_row[ki]; \
                _Pragma("unroll") \
                for (uint j = 0u; j < N; ++j) { \
                    const uint rj = min(j, r_rem - 1u); \
                    acc[j] = mad(w, act0[(ulong)rj * k + ki], acc[j]); \
                } \
            } \
            _Pragma("unroll") \
            for (uint j = 0u; j < N; ++j) { \
                const float t = sub_group_reduce_add(acc[j]); \
                if (lane == 0u && j < r_rem) smem[sp][j] = t; \
            } \
        } \
    } while (0)

    if (r_rem == 2u) { RUN_F32_KS(2u); }
    else if (r_rem == 3u) { RUN_F32_KS(3u); }
    else if (r_rem == 4u) { RUN_F32_KS(4u); }
    else { RUN_F32_KS(8u); }
    #undef RUN_F32_KS

    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0u && lane < r_rem) {
        float tot = 0.0f;
        for (uint s = 0u; s < split_k; ++s) tot += smem[s][lane];
        out[(ulong)(first + lane) * n_out + n] = tot;
    }
}

// -----------------------------------------------------------------------------
// 19. P1 Wave 1 (Neon): In-WG K-Split BF16 GEMV (0 split_sum, 0 ULP bitgleich!)
//     Local: (16, min(split_k, 8), 1), Grid: (n_out, ceil(rows / 8), 1), split_k <= 16.
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_bf16_gemv_ks(
    __global const ushort *weights, // [n_out, k]
    __global const float *act,      // [rows, k]
    __global float *out,            // [rows, n_out]
    const uint n_out,
    const uint k,
    const uint rows,
    const uint split_k
) {
    const uint n = get_group_id(0);
    const uint first = get_group_id(1) * 8u;
    const uint sg = get_local_id(1);
    const uint n_sg = get_local_size(1);
    const uint lane = get_sub_group_local_id();
    if (n >= n_out || first >= rows) return;

    const uint r_rem = min(8u, rows - first);
    const uint k_per_sp = ((k + split_k - 1u) / split_k + 15u) & ~15u;
    __global const ushort *w_row = weights + (ulong)n * k;

    __local float smem[16][8];

    if (r_rem == 1u) {
        __global const float *ar = act + (ulong)first * k;
        for (uint sp = sg; sp < split_k; sp += n_sg) {
            const uint k_start = sp * k_per_sp;
            const uint k_end = min(k_start + k_per_sp, k);
            float acc = 0.0f;
            #pragma unroll 4
            for (uint ki = k_start + lane; ki < k_end; ki += 16u) {
                const float w = as_float((uint)w_row[ki] << 16u);
                acc = mad(w, ar[ki], acc);
            }
            const float sum = sub_group_reduce_add(acc);
            if (lane == 0u) smem[sp][0] = sum;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0u && lane == 0u) {
            float tot = 0.0f;
            for (uint s = 0u; s < split_k; ++s) tot += smem[s][0];
            out[(ulong)first * n_out + n] = tot;
        }
        return;
    }

    #define RUN_BF16_KS(N) do { \
        const __global float *act0 = act + (ulong)first * k; \
        for (uint sp = sg; sp < split_k; sp += n_sg) { \
            const uint k_start = sp * k_per_sp; \
            const uint k_end = min(k_start + k_per_sp, k); \
            float acc[N] = {0}; \
            _Pragma("unroll 4") \
            for (uint ki = k_start + lane; ki < k_end; ki += 16u) { \
                const float w = as_float((uint)w_row[ki] << 16u); \
                _Pragma("unroll") \
                for (uint j = 0u; j < N; ++j) { \
                    const uint rj = min(j, r_rem - 1u); \
                    acc[j] = mad(w, act0[(ulong)rj * k + ki], acc[j]); \
                } \
            } \
            _Pragma("unroll") \
            for (uint j = 0u; j < N; ++j) { \
                const float t = sub_group_reduce_add(acc[j]); \
                if (lane == 0u && j < r_rem) smem[sp][j] = t; \
            } \
        } \
    } while (0)

    if (r_rem == 2u) { RUN_BF16_KS(2u); }
    else if (r_rem == 3u) { RUN_BF16_KS(3u); }
    else if (r_rem == 4u) { RUN_BF16_KS(4u); }
    else { RUN_BF16_KS(8u); }
    #undef RUN_BF16_KS

    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0u && lane < r_rem) {
        float tot = 0.0f;
        for (uint s = 0u; s < split_k; ++s) tot += smem[s][lane];
        out[(ulong)(first + lane) * n_out + n] = tot;
    }
}

// -----------------------------------------------------------------------------
// 20. P1 Wave 3a (Neon): Fusioniertes hc_down + ik_hc_pre (Q8_0, 0 ULP bitgleich!)
//     Local: (16, min(split_k, 8), 1), Grid: (n_out=260, ceil(rows/8), 1)
//     Ersetzt hc_down_ks + ik_hc_pre (-80 Starts/Token, 0 p-DRAM).
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_q8_0_hc_down_pre_ks(
    __global const uchar *weights,  // [n_out, (k / 32) * 34]
    __global const float *act,      // [rows, k]
    __global float *lo,             // [rows, n_lo]
    __global float *inj,            // [rows, n_out - n_lo]
    const uint n_out,
    const uint n_lo,
    const uint k,
    const uint rows,
    const uint split_k
) {
    const uint n = get_group_id(0);
    const uint first = get_group_id(1) * 8u;
    const uint sg = get_local_id(1);
    const uint n_sg = get_local_size(1);
    const uint lane = get_sub_group_local_id();
    if (n >= n_out || first >= rows) return;

    const uint r_rem = min(8u, rows - first);
    const uint n_blocks = k >> 5u;
    const uint blk_per_sp = (n_blocks + split_k - 1u) / split_k;
    const ulong row_bytes = (ulong)n_blocks * 34ul;
    __global const uchar *w_row = weights + (ulong)n * row_bytes;
    const uint l2 = lane * 2u;

    __local float smem[16][8];

    if (r_rem == 1u) {
        __global const float *ar = act + (ulong)first * k;
        for (uint sp = sg; sp < split_k; sp += n_sg) {
            const uint b_start = sp * blk_per_sp;
            const uint b_end = min(b_start + blk_per_sp, n_blocks);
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
                const float2 a0 = vload2(0, ar + k0);
                const float2 a1 = vload2(0, ar + k0 + 32u);
                const float2 a2 = vload2(0, ar + k0 + 64u);
                const float2 a3 = vload2(0, ar + k0 + 96u);
                acc = mad(f16_bits_to_f32(d0b), mad((float)(char)(q0p & 0xFFu), a0.s0, (float)(char)(q0p >> 8u) * a0.s1), acc);
                acc = mad(f16_bits_to_f32(d1b), mad((float)(char)(q1p & 0xFFu), a1.s0, (float)(char)(q1p >> 8u) * a1.s1), acc);
                acc = mad(f16_bits_to_f32(d2b), mad((float)(char)(q2p & 0xFFu), a2.s0, (float)(char)(q2p >> 8u) * a2.s1), acc);
                acc = mad(f16_bits_to_f32(d3b), mad((float)(char)(q3p & 0xFFu), a3.s0, (float)(char)(q3p >> 8u) * a3.s1), acc);
            }
            for (; blk < b_end; ++blk)
                acc = independent_q8_0(w_row, ar, lane, blk, acc);
            const float sum = sub_group_reduce_add(acc);
            if (lane == 0u) smem[sp][0] = sum;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0u && lane == 0u) {
            float tot = 0.0f;
            for (uint s = 0u; s < split_k; ++s) tot += smem[s][0];
            if (n < n_lo) {
                const float u = 0.25f * tot;
                lo[(ulong)first * n_lo + n] = u * (1.0f / (1.0f + exp(-u)));
            } else {
                inj[(ulong)first * (n_out - n_lo) + (n - n_lo)] = tot;
            }
        }
        return;
    }

    #define RUN_Q8_HCD_KS(N) do { \
        const __global float *act0 = act + (ulong)first * k + l2; \
        for (uint sp = sg; sp < split_k; sp += n_sg) { \
            const uint b_start = sp * blk_per_sp; \
            const uint b_end = min(b_start + blk_per_sp, n_blocks); \
            float acc[N] = {0}; \
            uint blk = b_start; \
            for (; blk + 3u < b_end; blk += 4u) { \
                __global const uchar *bp0 = w_row + (ulong)blk * 34ul; \
                __global const uchar *bp1 = bp0 + 34u; \
                __global const uchar *bp2 = bp0 + 68u; \
                __global const uchar *bp3 = bp0 + 102u; \
                const float d0 = f16_bits_to_f32(*((__global const ushort *)bp0)); \
                const float d1 = f16_bits_to_f32(*((__global const ushort *)bp1)); \
                const float d2 = f16_bits_to_f32(*((__global const ushort *)bp2)); \
                const float d3 = f16_bits_to_f32(*((__global const ushort *)bp3)); \
                const ushort q0p = ((__global const ushort *)(bp0 + 2u))[lane]; \
                const ushort q1p = ((__global const ushort *)(bp1 + 2u))[lane]; \
                const ushort q2p = ((__global const ushort *)(bp2 + 2u))[lane]; \
                const ushort q3p = ((__global const ushort *)(bp3 + 2u))[lane]; \
                const float q00 = (float)(char)(q0p & 0xFFu), q01 = (float)(char)(q0p >> 8u); \
                const float q10 = (float)(char)(q1p & 0xFFu), q11 = (float)(char)(q1p >> 8u); \
                const float q20 = (float)(char)(q2p & 0xFFu), q21 = (float)(char)(q2p >> 8u); \
                const float q30 = (float)(char)(q3p & 0xFFu), q31 = (float)(char)(q3p >> 8u); \
                const uint kb = blk << 5u; \
                _Pragma("unroll") \
                for (uint j = 0u; j < N; ++j) { \
                    const uint rj = min(j, r_rem - 1u); \
                    const __global float *ap = act0 + (ulong)rj * k + kb; \
                    const float2 a0 = vload2(0, ap); \
                    const float2 a1 = vload2(0, ap + 32u); \
                    const float2 a2 = vload2(0, ap + 64u); \
                    const float2 a3 = vload2(0, ap + 96u); \
                    acc[j] = mad(d0, mad(q00, a0.s0, q01 * a0.s1), acc[j]); \
                    acc[j] = mad(d1, mad(q10, a1.s0, q11 * a1.s1), acc[j]); \
                    acc[j] = mad(d2, mad(q20, a2.s0, q21 * a2.s1), acc[j]); \
                    acc[j] = mad(d3, mad(q30, a3.s0, q31 * a3.s1), acc[j]); \
                } \
            } \
            for (; blk < b_end; ++blk) { \
                __global const uchar *bp = w_row + (ulong)blk * 34ul; \
                const float d = f16_bits_to_f32(*((__global const ushort *)bp)); \
                const ushort qp = ((__global const ushort *)(bp + 2u))[lane]; \
                const float q0 = (float)(char)(qp & 0xFFu), q1 = (float)(char)(qp >> 8u); \
                const uint kb = blk << 5u; \
                _Pragma("unroll") \
                for (uint j = 0u; j < N; ++j) { \
                    const uint rj = min(j, r_rem - 1u); \
                    const float2 a = vload2(0, act0 + (ulong)rj * k + kb); \
                    acc[j] = mad(d, mad(q0, a.s0, q1 * a.s1), acc[j]); \
                } \
            } \
            _Pragma("unroll") \
            for (uint j = 0u; j < N; ++j) { \
                const float t = sub_group_reduce_add(acc[j]); \
                if (lane == 0u && j < r_rem) smem[sp][j] = t; \
            } \
        } \
    } while (0)

    if (r_rem == 2u) { RUN_Q8_HCD_KS(2u); }
    else if (r_rem == 3u) { RUN_Q8_HCD_KS(3u); }
    else if (r_rem == 4u) { RUN_Q8_HCD_KS(4u); }
    else { RUN_Q8_HCD_KS(8u); }
    #undef RUN_Q8_HCD_KS

    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0u && lane < r_rem) {
        float tot = 0.0f;
        for (uint s = 0u; s < split_k; ++s) tot += smem[s][lane];
        const ulong r = (ulong)(first + lane);
        if (n < n_lo) {
            const float u = 0.25f * tot;
            lo[r * n_lo + n] = u * (1.0f / (1.0f + exp(-u)));
        } else {
            inj[r * (n_out - n_lo) + (n - n_lo)] = tot;
        }
    }
}

// -----------------------------------------------------------------------------
// 21. P1 Wave 3a (Neon): Fusioniertes hc_up + ik_hc_mix (Q8_0, k=256, dim=2048, 0 ULP!)
//     Local: (16, 8, 1), Grid: (ceil(dim/8), ceil(rows/8), 1)
//     Jede SG berechnet alle 4 HC-Ströme s=0..3 einer Spalte i (lo[256] 1x im Register!),
//     eliminiert 80x ik_hc_mix-Starts + 80x g[R][8192]-DRAM-Verkehr, 0 ULP bitgleich!
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_q8_0_hc_up_mix(
    __global const uchar *w_up,     // [4 * dim, 8 * 34] (k = 256)
    __global const float *lo,       // [rows, 256]
    __global const float *xn,       // [rows, 4 * dim]
    __global float *x_out,          // [rows, dim]
    const uint dim,
    const uint rows
) {
    const uint col = get_group_id(0) * 8u + get_local_id(1);
    const uint first = get_group_id(1) * 8u;
    const uint lane = get_sub_group_local_id();
    if (col >= dim || first >= rows) return;

    const uint r_rem = min(8u, rows - first);
    const uint l2 = lane * 2u;
    const ulong row_bytes = 8ul * 34ul; // k = 256 -> 8 Q8_0 blocks

    if (r_rem == 1u) {
        __global const float *ar = lo + (ulong)first * 256ul + l2;
        const float2 a0 = vload2(0, ar);
        const float2 a1 = vload2(0, ar + 32u);
        const float2 a2 = vload2(0, ar + 64u);
        const float2 a3 = vload2(0, ar + 96u);
        const float2 a4 = vload2(0, ar + 128u);
        const float2 a5 = vload2(0, ar + 160u);
        const float2 a6 = vload2(0, ar + 192u);
        const float2 a7 = vload2(0, ar + 224u);

        float mix_acc = 0.0f;
        const ulong xn_base = (ulong)first * (4ul * dim) + col;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            __global const uchar *w_row = w_up + ((ulong)s * dim + col) * row_bytes;
            float g_acc = 0.0f;
            {
                const ushort d0 = *((__global const ushort *)(w_row + 0u));
                const ushort d1 = *((__global const ushort *)(w_row + 34u));
                const ushort d2 = *((__global const ushort *)(w_row + 68u));
                const ushort d3 = *((__global const ushort *)(w_row + 102u));
                const ushort q0 = ((__global const ushort *)(w_row + 2u))[lane];
                const ushort q1 = ((__global const ushort *)(w_row + 36u))[lane];
                const ushort q2 = ((__global const ushort *)(w_row + 70u))[lane];
                const ushort q3 = ((__global const ushort *)(w_row + 104u))[lane];
                g_acc = mad(f16_bits_to_f32(d0), mad((float)(char)(q0 & 0xFFu), a0.s0, (float)(char)(q0 >> 8u) * a0.s1), g_acc);
                g_acc = mad(f16_bits_to_f32(d1), mad((float)(char)(q1 & 0xFFu), a1.s0, (float)(char)(q1 >> 8u) * a1.s1), g_acc);
                g_acc = mad(f16_bits_to_f32(d2), mad((float)(char)(q2 & 0xFFu), a2.s0, (float)(char)(q2 >> 8u) * a2.s1), g_acc);
                g_acc = mad(f16_bits_to_f32(d3), mad((float)(char)(q3 & 0xFFu), a3.s0, (float)(char)(q3 >> 8u) * a3.s1), g_acc);
            }
            {
                const ushort d4 = *((__global const ushort *)(w_row + 136u));
                const ushort d5 = *((__global const ushort *)(w_row + 170u));
                const ushort d6 = *((__global const ushort *)(w_row + 204u));
                const ushort d7 = *((__global const ushort *)(w_row + 238u));
                const ushort q4 = ((__global const ushort *)(w_row + 138u))[lane];
                const ushort q5 = ((__global const ushort *)(w_row + 172u))[lane];
                const ushort q6 = ((__global const ushort *)(w_row + 206u))[lane];
                const ushort q7 = ((__global const ushort *)(w_row + 240u))[lane];
                g_acc = mad(f16_bits_to_f32(d4), mad((float)(char)(q4 & 0xFFu), a4.s0, (float)(char)(q4 >> 8u) * a4.s1), g_acc);
                g_acc = mad(f16_bits_to_f32(d5), mad((float)(char)(q5 & 0xFFu), a5.s0, (float)(char)(q5 >> 8u) * a5.s1), g_acc);
                g_acc = mad(f16_bits_to_f32(d6), mad((float)(char)(q6 & 0xFFu), a6.s0, (float)(char)(q6 >> 8u) * a6.s1), g_acc);
                g_acc = mad(f16_bits_to_f32(d7), mad((float)(char)(q7 & 0xFFu), a7.s0, (float)(char)(q7 >> 8u) * a7.s1), g_acc);
            }
            const float g_val = sub_group_reduce_add(g_acc);
            if (lane == 0u) {
                mix_acc = mad(xn[xn_base + (ulong)s * dim], 1.0f / (1.0f + exp(-g_val)), mix_acc);
            }
        }
        if (lane == 0u) x_out[(ulong)first * dim + col] = 0.25f * mix_acc;
        return;
    }

    #define RUN_Q8_HCU_MIX(N) do { \
        float mix_acc[N] = {0}; \
        const __global float *lo0 = lo + (ulong)first * 256ul + l2; \
        for (uint s = 0u; s < 4u; ++s) { \
            __global const uchar *w_row = w_up + ((ulong)s * dim + col) * row_bytes; \
            float g_acc[N] = {0}; \
            for (uint blk = 0u; blk < 8u; blk += 4u) { \
                __global const uchar *bp0 = w_row + (ulong)blk * 34ul; \
                const float d0 = f16_bits_to_f32(*((__global const ushort *)(bp0 + 0u))); \
                const float d1 = f16_bits_to_f32(*((__global const ushort *)(bp0 + 34u))); \
                const float d2 = f16_bits_to_f32(*((__global const ushort *)(bp0 + 68u))); \
                const float d3 = f16_bits_to_f32(*((__global const ushort *)(bp0 + 102u))); \
                const ushort q0p = ((__global const ushort *)(bp0 + 2u))[lane]; \
                const ushort q1p = ((__global const ushort *)(bp0 + 36u))[lane]; \
                const ushort q2p = ((__global const ushort *)(bp0 + 70u))[lane]; \
                const ushort q3p = ((__global const ushort *)(bp0 + 104u))[lane]; \
                const float q00 = (float)(char)(q0p & 0xFFu), q01 = (float)(char)(q0p >> 8u); \
                const float q10 = (float)(char)(q1p & 0xFFu), q11 = (float)(char)(q1p >> 8u); \
                const float q20 = (float)(char)(q2p & 0xFFu), q21 = (float)(char)(q2p >> 8u); \
                const float q30 = (float)(char)(q3p & 0xFFu), q31 = (float)(char)(q3p >> 8u); \
                const uint kb = blk << 5u; \
                _Pragma("unroll") \
                for (uint j = 0u; j < N; ++j) { \
                    const uint rj = min(j, r_rem - 1u); \
                    const __global float *ap = lo0 + (ulong)rj * 256ul + kb; \
                    const float2 a0 = vload2(0, ap); \
                    const float2 a1 = vload2(0, ap + 32u); \
                    const float2 a2 = vload2(0, ap + 64u); \
                    const float2 a3 = vload2(0, ap + 96u); \
                    g_acc[j] = mad(d0, mad(q00, a0.s0, q01 * a0.s1), g_acc[j]); \
                    g_acc[j] = mad(d1, mad(q10, a1.s0, q11 * a1.s1), g_acc[j]); \
                    g_acc[j] = mad(d2, mad(q20, a2.s0, q21 * a2.s1), g_acc[j]); \
                    g_acc[j] = mad(d3, mad(q30, a3.s0, q31 * a3.s1), g_acc[j]); \
                } \
            } \
            _Pragma("unroll") \
            for (uint j = 0u; j < N; ++j) { \
                const float g_val = sub_group_reduce_add(g_acc[j]); \
                if (lane == 0u && j < r_rem) { \
                    const ulong r = (ulong)(first + j); \
                    mix_acc[j] = mad(xn[r * (4ul * dim) + (ulong)s * dim + col], 1.0f / (1.0f + exp(-g_val)), mix_acc[j]); \
                } \
            } \
        } \
        if (lane == 0u) { \
            _Pragma("unroll") \
            for (uint j = 0u; j < N; ++j) { \
                if (j < r_rem) x_out[(ulong)(first + j) * dim + col] = 0.25f * mix_acc[j]; \
            } \
        } \
    } while (0)

    if (r_rem == 2u) { RUN_Q8_HCU_MIX(2u); }
    else if (r_rem == 3u) { RUN_Q8_HCU_MIX(3u); }
    else if (r_rem == 4u) { RUN_Q8_HCU_MIX(4u); }
    else { RUN_Q8_HCU_MIX(8u); }
    #undef RUN_Q8_HCU_MIX
}

// -----------------------------------------------------------------------------
// Neon-2 (#1150 / #1208): 0-ULP bitgleiches Q5_K GEMV (Original-GGUF-Skalen, opt-in IKARUS_P2_Q5K=1).
//   1. Branchloses Register-Scale-Decode direkt aus hdr.s1/s2/s3 (kein sc_bytes[12]-Array).
//   2. Exakte mad-Akkumulationsreihenfolge wie independent_q5_k (0 ULP bitgleich auf B1 & B2..B8).
//   3. Echtes 2-Block-Software-Pipelining (naechsten Block laden vor Berechnung des aktuellen).
// -----------------------------------------------------------------------------
static inline float q5k_p2_block_b1(
    const uint4 hdr, const uint h32, const uint q32_0, const uint q32_1,
    __global const float *act, uint lane, uint blk, float acc
) {
    const float d = f16_bits_to_f32((ushort)(hdr.s0 & 0xFFFFu));
    const float dmin = f16_bits_to_f32((ushort)(hdr.s0 >> 16u));
    const uint k_base = blk << 8u;
    const uint l4 = (lane & 7u) * 4u;
    const uint hi_lane = lane >> 3u;
    const uint s_sh = hi_lane * 16u;
    const uchar hb0 = (uchar)(h32 & 0xFFu), hb1 = (uchar)((h32 >> 8u) & 0xFFu);
    const uchar hb2 = (uchar)((h32 >> 16u) & 0xFFu), hb3 = (uchar)(h32 >> 24u);

    // Pass 0: ig = hi_lane (0 oder 1, j = 0/2 < 4) — exakte mad-Reihenfolge wie independent_q5_k (0 ULP).
    {
        const uint sc0 = (hdr.s1 >> s_sh) & 63u;
        const uint m0  = (hdr.s2 >> s_sh) & 63u;
        const uint sc1 = (hdr.s1 >> (s_sh + 8u)) & 63u;
        const uint m1  = (hdr.s2 >> (s_sh + 8u)) & 63u;
        const float d0 = d * (float)sc0, mn0 = dmin * (float)m0;
        const float d1 = d * (float)sc1, mn1 = dmin * (float)m1;
        const uint sh1 = hi_lane * 2u, sh2 = sh1 + 1u;
        const uint k0 = k_base + hi_lane * 64u + l4;
        const float4 a0 = vload4(0, act + k0);
        const float4 a1 = vload4(0, act + k0 + 32u);
        const uchar qb0 = (uchar)(q32_0 & 0xFFu), qb1 = (uchar)((q32_0 >> 8u) & 0xFFu);
        const uchar qb2 = (uchar)((q32_0 >> 16u) & 0xFFu), qb3 = (uchar)(q32_0 >> 24u);
        acc = mad(d0 * (float)((qb0 & 0x0Fu) | (((hb0 >> sh1) & 1u) << 4u)) - mn0, a0.s0,
              mad(d1 * (float)((qb0 >> 4u)   | (((hb0 >> sh2) & 1u) << 4u)) - mn1, a1.s0, acc));
        acc = mad(d0 * (float)((qb1 & 0x0Fu) | (((hb1 >> sh1) & 1u) << 4u)) - mn0, a0.s1,
              mad(d1 * (float)((qb1 >> 4u)   | (((hb1 >> sh2) & 1u) << 4u)) - mn1, a1.s1, acc));
        acc = mad(d0 * (float)((qb2 & 0x0Fu) | (((hb2 >> sh1) & 1u) << 4u)) - mn0, a0.s2,
              mad(d1 * (float)((qb2 >> 4u)   | (((hb2 >> sh2) & 1u) << 4u)) - mn1, a1.s2, acc));
        acc = mad(d0 * (float)((qb3 & 0x0Fu) | (((hb3 >> sh1) & 1u) << 4u)) - mn0, a0.s3,
              mad(d1 * (float)((qb3 >> 4u)   | (((hb3 >> sh2) & 1u) << 4u)) - mn1, a1.s3, acc));
    }
    // Pass 1: ig = 2 + hi_lane (2 oder 3, j = 4/6 >= 4) — exakte mad-Reihenfolge wie independent_q5_k (0 ULP).
    {
        const uint sc0 = ((hdr.s3 >> s_sh) & 0x0Fu) | (((hdr.s1 >> (s_sh + 6u)) & 3u) << 4u);
        const uint m0  = ((hdr.s3 >> (s_sh + 4u)) & 0x0Fu) | (((hdr.s2 >> (s_sh + 6u)) & 3u) << 4u);
        const uint sc1 = ((hdr.s3 >> (s_sh + 8u)) & 0x0Fu) | (((hdr.s1 >> (s_sh + 14u)) & 3u) << 4u);
        const uint m1  = ((hdr.s3 >> (s_sh + 12u)) & 0x0Fu) | (((hdr.s2 >> (s_sh + 14u)) & 3u) << 4u);
        const float d0 = d * (float)sc0, mn0 = dmin * (float)m0;
        const float d1 = d * (float)sc1, mn1 = dmin * (float)m1;
        const uint sh1 = 4u + hi_lane * 2u, sh2 = sh1 + 1u;
        const uint k0 = k_base + (2u + hi_lane) * 64u + l4;
        const float4 a0 = vload4(0, act + k0);
        const float4 a1 = vload4(0, act + k0 + 32u);
        const uchar qb0 = (uchar)(q32_1 & 0xFFu), qb1 = (uchar)((q32_1 >> 8u) & 0xFFu);
        const uchar qb2 = (uchar)((q32_1 >> 16u) & 0xFFu), qb3 = (uchar)(q32_1 >> 24u);
        acc = mad(d0 * (float)((qb0 & 0x0Fu) | (((hb0 >> sh1) & 1u) << 4u)) - mn0, a0.s0,
              mad(d1 * (float)((qb0 >> 4u)   | (((hb0 >> sh2) & 1u) << 4u)) - mn1, a1.s0, acc));
        acc = mad(d0 * (float)((qb1 & 0x0Fu) | (((hb1 >> sh1) & 1u) << 4u)) - mn0, a0.s1,
              mad(d1 * (float)((qb1 >> 4u)   | (((hb1 >> sh2) & 1u) << 4u)) - mn1, a1.s1, acc));
        acc = mad(d0 * (float)((qb2 & 0x0Fu) | (((hb2 >> sh1) & 1u) << 4u)) - mn0, a0.s2,
              mad(d1 * (float)((qb2 >> 4u)   | (((hb2 >> sh2) & 1u) << 4u)) - mn1, a1.s2, acc));
        acc = mad(d0 * (float)((qb3 & 0x0Fu) | (((hb3 >> sh1) & 1u) << 4u)) - mn0, a0.s3,
              mad(d1 * (float)((qb3 >> 4u)   | (((hb3 >> sh2) & 1u) << 4u)) - mn1, a1.s3, acc));
    }
    return acc;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_q5_k_gemv_p2(
    __global const uchar *weights,
    __global const float *act,
    __global float *out,
    const uint n_out,
    const uint k,
    const uint rows,
    const uint split_k
) {
    const uint n = (get_num_groups(2) > 1 ? get_group_id(2) : get_group_id(0)) * get_local_size(1) + get_local_id(1);
    const uint sp = get_group_id(1);
    const uint lane = get_sub_group_local_id();
    if (n >= n_out || sp >= split_k) return;

    const uint n_blocks = k >> 8u;
    const uint blk_per_sp = (n_blocks + split_k - 1u) / split_k;
    const uint b_start = sp * blk_per_sp;
    const uint b_end = min(b_start + blk_per_sp, n_blocks);
    const ulong row_bytes = (ulong)n_blocks * 176ul;
    __global const uchar *w_row = weights + (ulong)n * row_bytes;

    if (rows == 1u) {
        float acc = 0.0f;
        if (b_start < b_end) {
            __global const uchar *bp = w_row + (ulong)b_start * 176ul;
            uint4 hdr_c = *((__global const uint4 *)bp);
            uint h32_c = ((__global const uint *)(bp + 16u))[lane & 7u];
            uint q0_c = ((__global const uint *)(bp + 48u))[lane];
            uint q1_c = ((__global const uint *)(bp + 48u))[16u + lane];
            for (uint blk = b_start; blk + 1u < b_end; ++blk) {
                __global const uchar *bn = w_row + (ulong)(blk + 1u) * 176ul;
                const uint4 hdr_n = *((__global const uint4 *)bn);
                const uint h32_n = ((__global const uint *)(bn + 16u))[lane & 7u];
                const uint q0_n = ((__global const uint *)(bn + 48u))[lane];
                const uint q1_n = ((__global const uint *)(bn + 48u))[16u + lane];
                acc = q5k_p2_block_b1(hdr_c, h32_c, q0_c, q1_c, act, lane, blk, acc);
                hdr_c = hdr_n; h32_c = h32_n; q0_c = q0_n; q1_c = q1_n;
            }
            acc = q5k_p2_block_b1(hdr_c, h32_c, q0_c, q1_c, act, lane, b_end - 1u, acc);
        }
        const float sum = sub_group_reduce_add(acc);
        if (lane == 0u) out[(ulong)sp * n_out + n] = sum;
        return;
    }

    const uint rb = (rows <= 4u) ? 4u : 8u;
    const uint first = (get_num_groups(2) > 1) ? (get_group_id(0) * rb) : 0u;
    const uint r_rem = (rows > first) ? min(rb, rows - first) : 0u;
    if (r_rem == 0u) return;
    if (r_rem == 1u) {
        float acc = 0.0f;
        __global const float *ar = act + (ulong)first * k;
        if (b_start < b_end) {
            __global const uchar *bp = w_row + (ulong)b_start * 176ul;
            uint4 hdr_c = *((__global const uint4 *)bp);
            uint h32_c = ((__global const uint *)(bp + 16u))[lane & 7u];
            uint q0_c = ((__global const uint *)(bp + 48u))[lane];
            uint q1_c = ((__global const uint *)(bp + 48u))[16u + lane];
            for (uint blk = b_start; blk + 1u < b_end; ++blk) {
                __global const uchar *bn = w_row + (ulong)(blk + 1u) * 176ul;
                const uint4 hdr_n = *((__global const uint4 *)bn);
                const uint h32_n = ((__global const uint *)(bn + 16u))[lane & 7u];
                const uint q0_n = ((__global const uint *)(bn + 48u))[lane];
                const uint q1_n = ((__global const uint *)(bn + 48u))[16u + lane];
                acc = q5k_p2_block_b1(hdr_c, h32_c, q0_c, q1_c, ar, lane, blk, acc);
                hdr_c = hdr_n; h32_c = h32_n; q0_c = q0_n; q1_c = q1_n;
            }
            acc = q5k_p2_block_b1(hdr_c, h32_c, q0_c, q1_c, ar, lane, b_end - 1u, acc);
        }
        const float sum = sub_group_reduce_add(acc);
        if (lane == 0u) out[((ulong)sp * rows + first) * n_out + n] = sum;
        return;
    }

    const uint l4 = (lane & 7u) * 4u;
    const uint hi_lane = lane >> 3u;
    const uint s_sh = hi_lane * 16u;
    #define RUN_Q5K_P2_BATCH(N) do { \
        float acc[N] = {0}; \
        const __global float *act0 = act + (ulong)first * k + l4; \
        if (b_start < b_end) { \
            __global const uchar *bp0 = w_row + (ulong)b_start * 176ul; \
            uint4 hdr_c = *((__global const uint4 *)bp0); \
            uint h32_c = ((__global const uint *)(bp0 + 16u))[lane & 7u]; \
            uint q0_c = ((__global const uint *)(bp0 + 48u))[lane]; \
            uint q1_c = ((__global const uint *)(bp0 + 48u))[16u + lane]; \
            for (uint blk = b_start; blk < b_end; ++blk) { \
                uint4 hdr_n = hdr_c; uint h32_n = h32_c, q0_n = q0_c, q1_n = q1_c; \
                if (blk + 1u < b_end) { \
                    __global const uchar *bn = w_row + (ulong)(blk + 1u) * 176ul; \
                    hdr_n = *((__global const uint4 *)bn); \
                    h32_n = ((__global const uint *)(bn + 16u))[lane & 7u]; \
                    q0_n = ((__global const uint *)(bn + 48u))[lane]; \
                    q1_n = ((__global const uint *)(bn + 48u))[16u + lane]; \
                } \
                const float d = f16_bits_to_f32((ushort)(hdr_c.s0 & 0xFFFFu)); \
                const float dmin = f16_bits_to_f32((ushort)(hdr_c.s0 >> 16u)); \
                const uchar hb0 = (uchar)(h32_c & 0xFFu), hb1 = (uchar)((h32_c >> 8u) & 0xFFu); \
                const uchar hb2 = (uchar)((h32_c >> 16u) & 0xFFu), hb3 = (uchar)(h32_c >> 24u); \
                const uint k_base = blk << 8u; \
                _Pragma("unroll") \
                for (uint pass = 0u; pass < 2u; ++pass) { \
                    const uint q32 = (pass == 0u) ? q0_c : q1_c; \
                    const uint sc0 = (pass == 0u) ? ((hdr_c.s1 >> s_sh) & 63u) : (((hdr_c.s3 >> s_sh) & 0x0Fu) | (((hdr_c.s1 >> (s_sh + 6u)) & 3u) << 4u)); \
                    const uint m0  = (pass == 0u) ? ((hdr_c.s2 >> s_sh) & 63u) : (((hdr_c.s3 >> (s_sh + 4u)) & 0x0Fu) | (((hdr_c.s2 >> (s_sh + 6u)) & 3u) << 4u)); \
                    const uint sc1 = (pass == 0u) ? ((hdr_c.s1 >> (s_sh + 8u)) & 63u) : (((hdr_c.s3 >> (s_sh + 8u)) & 0x0Fu) | (((hdr_c.s1 >> (s_sh + 14u)) & 3u) << 4u)); \
                    const uint m1  = (pass == 0u) ? ((hdr_c.s2 >> (s_sh + 8u)) & 63u) : (((hdr_c.s3 >> (s_sh + 12u)) & 0x0Fu) | (((hdr_c.s2 >> (s_sh + 14u)) & 3u) << 4u)); \
                    const float d0 = d * (float)sc0, mn0 = dmin * (float)m0; \
                    const float d1 = d * (float)sc1, mn1 = dmin * (float)m1; \
                    const uint ig = pass * 2u + hi_lane; \
                    const uint sh1 = ig * 2u, sh2 = sh1 + 1u; \
                    const uchar qb0 = (uchar)(q32 & 0xFFu), qb1 = (uchar)((q32 >> 8u) & 0xFFu); \
                    const uchar qb2 = (uchar)((q32 >> 16u) & 0xFFu), qb3 = (uchar)(q32 >> 24u); \
                    const float w00 = d0 * (float)((qb0 & 0x0Fu) | (((hb0 >> sh1) & 1u) << 4u)) - mn0; \
                    const float w10 = d1 * (float)((qb0 >> 4u)   | (((hb0 >> sh2) & 1u) << 4u)) - mn1; \
                    const float w01 = d0 * (float)((qb1 & 0x0Fu) | (((hb1 >> sh1) & 1u) << 4u)) - mn0; \
                    const float w11 = d1 * (float)((qb1 >> 4u)   | (((hb1 >> sh2) & 1u) << 4u)) - mn1; \
                    const float w02 = d0 * (float)((qb2 & 0x0Fu) | (((hb2 >> sh1) & 1u) << 4u)) - mn0; \
                    const float w12 = d1 * (float)((qb2 >> 4u)   | (((hb2 >> sh2) & 1u) << 4u)) - mn1; \
                    const float w03 = d0 * (float)((qb3 & 0x0Fu) | (((hb3 >> sh1) & 1u) << 4u)) - mn0; \
                    const float w13 = d1 * (float)((qb3 >> 4u)   | (((hb3 >> sh2) & 1u) << 4u)) - mn1; \
                    const uint k0 = k_base + ig * 64u; \
                    _Pragma("unroll") \
                    for (uint j = 0u; j < N; ++j) { \
                        const uint rj = (first + j < rows) ? j : (rows - 1u - first); \
                        __global const float *ar = act0 + (ulong)rj * k + k0; \
                        const float4 a0 = vload4(0, ar); \
                        const float4 a1 = vload4(0, ar + 32u); \
                        acc[j] = mad(w00, a0.s0, mad(w10, a1.s0, acc[j])); \
                        acc[j] = mad(w01, a0.s1, mad(w11, a1.s1, acc[j])); \
                        acc[j] = mad(w02, a0.s2, mad(w12, a1.s2, acc[j])); \
                        acc[j] = mad(w03, a0.s3, mad(w13, a1.s3, acc[j])); \
                    } \
                } \
                hdr_c = hdr_n; h32_c = h32_n; q0_c = q0_n; q1_c = q1_n; \
            } \
        } \
        _Pragma("unroll") \
        for (uint j = 0u; j < N; ++j) { \
            const float sum = sub_group_reduce_add(acc[j]); \
            if (lane == 0u && j < r_rem) out[((ulong)sp * rows + first + j) * n_out + n] = sum; \
        } \
    } while (0)
    if (r_rem == 2u) { RUN_Q5K_P2_BATCH(2u); }
    else if (r_rem == 3u) { RUN_Q5K_P2_BATCH(3u); }
    else if (r_rem <= 4u) { RUN_Q5K_P2_BATCH(4u); }
    else { RUN_Q5K_P2_BATCH(8u); }
    #undef RUN_Q5K_P2_BATCH
}

// -----------------------------------------------------------------------------
// Neon-2 (#1150): Optimiertes IQ4_XS GEMV (Original-GGUF-Skalen, 0 ULP bitgleich, opt-in IKARUS_P2_IQ4XS=1).
//   1. Branchloses Scale-Decode direkt aus hdr.s1 (kein sc_l[4]-Array).
//   2. Echtes 2-Block-Software-Pipelining fuer B1 und B2..B8 (2x MLP auf Xe2 LSC).
// -----------------------------------------------------------------------------
static inline float iq4xs_p2_block_b1(
    const uint2 hdr, const uint q32_0, const uint q32_1,
    __global const float *act, uint lane, uint blk, float acc
) {
    const uint off4 = (lane & 3u) * 4u;
    const float d = f16_bits_to_f32((ushort)(hdr.s0 & 0xFFFFu));
    const uint sc_h = hdr.s0 >> 16u;
    const uint k_base = blk << 8u;
    _Pragma("unroll")
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint q32 = (pass == 0u) ? q32_0 : q32_1;
        const uint ib = pass * 4u + (lane >> 2u);
        const uint ls_lo = (hdr.s1 >> (ib * 4u)) & 0x0Fu;
        const uint ls_hi = (sc_h >> (ib * 2u)) & 0x03u;
        const float dl = d * (float)((int)(ls_lo | (ls_hi << 4u)) - 32);
        const uint k0 = k_base + ib * 32u + off4;
        const float4 a0 = vload4(0, act + k0);
        const float4 a1 = vload4(0, act + k0 + 16u);
        const uchar qb0 = (uchar)(q32 & 0xFFu), qb1 = (uchar)((q32 >> 8u) & 0xFFu);
        const uchar qb2 = (uchar)((q32 >> 16u) & 0xFFu), qb3 = (uchar)(q32 >> 24u);
        float dot = mad((float)IQ4NL_TABLE[qb0 & 0x0Fu], a0.s0, (float)IQ4NL_TABLE[qb0 >> 4u] * a1.s0);
        dot = mad((float)IQ4NL_TABLE[qb1 & 0x0Fu], a0.s1, mad((float)IQ4NL_TABLE[qb1 >> 4u], a1.s1, dot));
        dot = mad((float)IQ4NL_TABLE[qb2 & 0x0Fu], a0.s2, mad((float)IQ4NL_TABLE[qb2 >> 4u], a1.s2, dot));
        dot = mad((float)IQ4NL_TABLE[qb3 & 0x0Fu], a0.s3, mad((float)IQ4NL_TABLE[qb3 >> 4u], a1.s3, dot));
        acc = mad(dl, dot, acc);
    }
    return acc;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_iq4_xs_gemv_p2(
    __global const uchar *weights,
    __global const float *act,
    __global float *out,
    const uint n_out,
    const uint k,
    const uint rows,
    const uint split_k
) {
    const uint n = (get_num_groups(2) > 1 ? get_group_id(2) : get_group_id(0)) * get_local_size(1) + get_local_id(1);
    const uint sp = get_group_id(1);
    const uint lane = get_sub_group_local_id();
    if (n >= n_out || sp >= split_k) return;

    const uint n_blocks = k >> 8u;
    const uint blk_per_sp = (n_blocks + split_k - 1u) / split_k;
    const uint b_start = sp * blk_per_sp;
    const uint b_end = min(b_start + blk_per_sp, n_blocks);
    const ulong row_bytes = (ulong)n_blocks * 136ul;
    __global const uchar *w_row = weights + (ulong)n * row_bytes;

    if (rows == 1u) {
        float acc = 0.0f;
        if (b_start < b_end) {
            __global const uchar *bp = w_row + (ulong)b_start * 136ul;
            uint2 hdr_c = *((__global const uint2 *)bp);
            uint q0_c = ((__global const uint *)(bp + 8u))[lane];
            uint q1_c = ((__global const uint *)(bp + 8u))[16u + lane];
            for (uint blk = b_start; blk + 1u < b_end; ++blk) {
                __global const uchar *bn = w_row + (ulong)(blk + 1u) * 136ul;
                const uint2 hdr_n = *((__global const uint2 *)bn);
                const uint q0_n = ((__global const uint *)(bn + 8u))[lane];
                const uint q1_n = ((__global const uint *)(bn + 8u))[16u + lane];
                acc = iq4xs_p2_block_b1(hdr_c, q0_c, q1_c, act, lane, blk, acc);
                hdr_c = hdr_n; q0_c = q0_n; q1_c = q1_n;
            }
            acc = iq4xs_p2_block_b1(hdr_c, q0_c, q1_c, act, lane, b_end - 1u, acc);
        }
        const float sum = sub_group_reduce_add(acc);
        if (lane == 0u) out[(ulong)sp * n_out + n] = sum;
        return;
    }

    const uint rb = (rows <= 4u) ? 4u : 8u;
    const uint first = (get_num_groups(2) > 1) ? (get_group_id(0) * rb) : 0u;
    const uint r_rem = (rows > first) ? min(rb, rows - first) : 0u;
    if (r_rem == 0u) return;
    if (r_rem == 1u) {
        float acc = 0.0f;
        __global const float *ar = act + (ulong)first * k;
        if (b_start < b_end) {
            __global const uchar *bp = w_row + (ulong)b_start * 136ul;
            uint2 hdr_c = *((__global const uint2 *)bp);
            uint q0_c = ((__global const uint *)(bp + 8u))[lane];
            uint q1_c = ((__global const uint *)(bp + 8u))[16u + lane];
            for (uint blk = b_start; blk + 1u < b_end; ++blk) {
                __global const uchar *bn = w_row + (ulong)(blk + 1u) * 136ul;
                const uint2 hdr_n = *((__global const uint2 *)bn);
                const uint q0_n = ((__global const uint *)(bn + 8u))[lane];
                const uint q1_n = ((__global const uint *)(bn + 8u))[16u + lane];
                acc = iq4xs_p2_block_b1(hdr_c, q0_c, q1_c, ar, lane, blk, acc);
                hdr_c = hdr_n; q0_c = q0_n; q1_c = q1_n;
            }
            acc = iq4xs_p2_block_b1(hdr_c, q0_c, q1_c, ar, lane, b_end - 1u, acc);
        }
        const float sum = sub_group_reduce_add(acc);
        if (lane == 0u) out[((ulong)sp * rows + first) * n_out + n] = sum;
        return;
    }

    const uint off4 = (lane & 3u) * 4u;
    #define RUN_IQ4XS_P2_BATCH(N) do { \
        float acc[N] = {0}; \
        const __global float *act0 = act + (ulong)first * k + off4; \
        if (b_start < b_end) { \
            __global const uchar *bp0 = w_row + (ulong)b_start * 136ul; \
            uint2 hdr_c = *((__global const uint2 *)bp0); \
            uint q0_c = ((__global const uint *)(bp0 + 8u))[lane]; \
            uint q1_c = ((__global const uint *)(bp0 + 8u))[16u + lane]; \
            for (uint blk = b_start; blk < b_end; ++blk) { \
                uint2 hdr_n = hdr_c; uint q0_n = q0_c, q1_n = q1_c; \
                if (blk + 1u < b_end) { \
                    __global const uchar *bn = w_row + (ulong)(blk + 1u) * 136ul; \
                    hdr_n = *((__global const uint2 *)bn); \
                    q0_n = ((__global const uint *)(bn + 8u))[lane]; \
                    q1_n = ((__global const uint *)(bn + 8u))[16u + lane]; \
                } \
                const float d = f16_bits_to_f32((ushort)(hdr_c.s0 & 0xFFFFu)); \
                const uint sc_h = hdr_c.s0 >> 16u; \
                const uint k_base = blk << 8u; \
                _Pragma("unroll") \
                for (uint pass = 0u; pass < 2u; ++pass) { \
                    const uint q32 = (pass == 0u) ? q0_c : q1_c; \
                    const uint ib = pass * 4u + (lane >> 2u); \
                    const uint ls_lo = (hdr_c.s1 >> (ib * 4u)) & 0x0Fu; \
                    const uint ls_hi = (sc_h >> (ib * 2u)) & 0x03u; \
                    const float dl = d * (float)((int)(ls_lo | (ls_hi << 4u)) - 32); \
                    const uchar qb0 = (uchar)(q32 & 0xFFu), qb1 = (uchar)((q32 >> 8u) & 0xFFu); \
                    const uchar qb2 = (uchar)((q32 >> 16u) & 0xFFu), qb3 = (uchar)(q32 >> 24u); \
                    const float w00 = (float)IQ4NL_TABLE[qb0 & 0x0Fu], w10 = (float)IQ4NL_TABLE[qb0 >> 4u]; \
                    const float w01 = (float)IQ4NL_TABLE[qb1 & 0x0Fu], w11 = (float)IQ4NL_TABLE[qb1 >> 4u]; \
                    const float w02 = (float)IQ4NL_TABLE[qb2 & 0x0Fu], w12 = (float)IQ4NL_TABLE[qb2 >> 4u]; \
                    const float w03 = (float)IQ4NL_TABLE[qb3 & 0x0Fu], w13 = (float)IQ4NL_TABLE[qb3 >> 4u]; \
                    const uint k0 = k_base + ib * 32u; \
                    _Pragma("unroll") \
                    for (uint j = 0u; j < N; ++j) { \
                        const uint rj = (first + j < rows) ? j : (rows - 1u - first); \
                        __global const float *ar = act0 + (ulong)rj * k + k0; \
                        const float4 a0 = vload4(0, ar); \
                        const float4 a1 = vload4(0, ar + 16u); \
                        float dot = mad(w00, a0.s0, w10 * a1.s0); \
                        dot = mad(w01, a0.s1, mad(w11, a1.s1, dot)); \
                        dot = mad(w02, a0.s2, mad(w12, a1.s2, dot)); \
                        dot = mad(w03, a0.s3, mad(w13, a1.s3, dot)); \
                        acc[j] = mad(dl, dot, acc[j]); \
                    } \
                } \
                hdr_c = hdr_n; q0_c = q0_n; q1_c = q1_n; \
            } \
        } \
        _Pragma("unroll") \
        for (uint j = 0u; j < N; ++j) { \
            const float sum = sub_group_reduce_add(acc[j]); \
            if (lane == 0u && j < r_rem) out[((ulong)sp * rows + first + j) * n_out + n] = sum; \
        } \
    } while (0)
    if (r_rem == 2u) { RUN_IQ4XS_P2_BATCH(2u); }
    else if (r_rem == 3u) { RUN_IQ4XS_P2_BATCH(3u); }
    else if (r_rem <= 4u) { RUN_IQ4XS_P2_BATCH(4u); }
    else { RUN_IQ4XS_P2_BATCH(8u); }
    #undef RUN_IQ4XS_P2_BATCH
}

// -----------------------------------------------------------------------------
// Neon Wave 4: Optimiertes Q4_K GEMV (Original-GGUF-Skalen, opt-in IKARUS_P2_Q4K=1).
//   1. Branchloses Register-Scale-Decode direkt aus hdr.s1/s2/s3 (kein sc_bytes[12]-Array).
//   2. Elementweise mad-Reihenfolge wie im Referenzpfad (B1).
//   3. Echtes 2-Block-Software-Pipelining fuer B1 und B2..B8.
// -----------------------------------------------------------------------------
static inline float q4k_p2_block_b1(
    const uint4 hdr, const uint q32_0, const uint q32_1,
    __global const float *act, uint lane, uint blk, float acc
) {
    const float d = f16_bits_to_f32((ushort)(hdr.s0 & 0xFFFFu));
    const float dmin = f16_bits_to_f32((ushort)(hdr.s0 >> 16u));
    const uint k_base = blk << 8u;
    const uint l4 = (lane & 7u) * 4u;
    const uint hi_lane = lane >> 3u;
    const uint s_sh = hi_lane * 16u;

    // Pass 0: ig = hi_lane (0 oder 1, j = 0/2 < 4)
    {
        const uint sc0 = (hdr.s1 >> s_sh) & 63u;
        const uint m0  = (hdr.s2 >> s_sh) & 63u;
        const uint sc1 = (hdr.s1 >> (s_sh + 8u)) & 63u;
        const uint m1  = (hdr.s2 >> (s_sh + 8u)) & 63u;
        const float d0 = d * (float)sc0, mn0 = dmin * (float)m0;
        const float d1 = d * (float)sc1, mn1 = dmin * (float)m1;
        const uint k0 = k_base + hi_lane * 64u + l4;
        const float4 a0 = vload4(0, act + k0);
        const float4 a1 = vload4(0, act + k0 + 32u);
        const uchar qb0 = (uchar)(q32_0 & 0xFFu), qb1 = (uchar)((q32_0 >> 8u) & 0xFFu);
        const uchar qb2 = (uchar)((q32_0 >> 16u) & 0xFFu), qb3 = (uchar)((q32_0 >> 24u) & 0xFFu);
        acc = mad(d0 * (float)(qb0 & 0x0Fu) - mn0, a0.s0, mad(d1 * (float)(qb0 >> 4u) - mn1, a1.s0, acc));
        acc = mad(d0 * (float)(qb1 & 0x0Fu) - mn0, a0.s1, mad(d1 * (float)(qb1 >> 4u) - mn1, a1.s1, acc));
        acc = mad(d0 * (float)(qb2 & 0x0Fu) - mn0, a0.s2, mad(d1 * (float)(qb2 >> 4u) - mn1, a1.s2, acc));
        acc = mad(d0 * (float)(qb3 & 0x0Fu) - mn0, a0.s3, mad(d1 * (float)(qb3 >> 4u) - mn1, a1.s3, acc));
    }
    // Pass 1: ig = 2 + hi_lane (2 oder 3, j = 4/6 >= 4)
    {
        const uint sc0 = ((hdr.s3 >> s_sh) & 0x0Fu) | (((hdr.s1 >> (s_sh + 6u)) & 3u) << 4u);
        const uint m0  = ((hdr.s3 >> (s_sh + 4u)) & 0x0Fu) | (((hdr.s2 >> (s_sh + 6u)) & 3u) << 4u);
        const uint sc1 = ((hdr.s3 >> (s_sh + 8u)) & 0x0Fu) | (((hdr.s1 >> (s_sh + 14u)) & 3u) << 4u);
        const uint m1  = ((hdr.s3 >> (s_sh + 12u)) & 0x0Fu) | (((hdr.s2 >> (s_sh + 14u)) & 3u) << 4u);
        const float d0 = d * (float)sc0, mn0 = dmin * (float)m0;
        const float d1 = d * (float)sc1, mn1 = dmin * (float)m1;
        const uint k0 = k_base + (2u + hi_lane) * 64u + l4;
        const float4 a0 = vload4(0, act + k0);
        const float4 a1 = vload4(0, act + k0 + 32u);
        const uchar qb0 = (uchar)(q32_1 & 0xFFu), qb1 = (uchar)((q32_1 >> 8u) & 0xFFu);
        const uchar qb2 = (uchar)((q32_1 >> 16u) & 0xFFu), qb3 = (uchar)((q32_1 >> 24u) & 0xFFu);
        acc = mad(d0 * (float)(qb0 & 0x0Fu) - mn0, a0.s0, mad(d1 * (float)(qb0 >> 4u) - mn1, a1.s0, acc));
        acc = mad(d0 * (float)(qb1 & 0x0Fu) - mn0, a0.s1, mad(d1 * (float)(qb1 >> 4u) - mn1, a1.s1, acc));
        acc = mad(d0 * (float)(qb2 & 0x0Fu) - mn0, a0.s2, mad(d1 * (float)(qb2 >> 4u) - mn1, a1.s2, acc));
        acc = mad(d0 * (float)(qb3 & 0x0Fu) - mn0, a0.s3, mad(d1 * (float)(qb3 >> 4u) - mn1, a1.s3, acc));
    }
    return acc;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_q4_k_gemv_p2(
    __global const uchar *weights,
    __global const float *act,
    __global float *out,
    const uint n_out,
    const uint k,
    const uint rows,
    const uint split_k
) {
    const uint n = (get_num_groups(2) > 1 ? get_group_id(2) : get_group_id(0)) * get_local_size(1) + get_local_id(1);
    const uint sp = get_group_id(1);
    const uint lane = get_sub_group_local_id();
    if (n >= n_out || sp >= split_k) return;

    const uint n_blocks = k >> 8u;
    const uint blk_per_sp = (n_blocks + split_k - 1u) / split_k;
    const uint b_start = sp * blk_per_sp;
    const uint b_end = min(b_start + blk_per_sp, n_blocks);
    const ulong row_bytes = (ulong)n_blocks * 144ul;
    __global const uchar *w_row = weights + (ulong)n * row_bytes;

    if (rows == 1u) {
        float acc = 0.0f;
        if (b_start < b_end) {
            __global const uchar *bp0 = w_row + (ulong)b_start * 144ul;
            uint4 hdr_c = *((__global const uint4 *)bp0);
            uint q0_c = ((__global const uint *)(bp0 + 16u))[lane];
            uint q1_c = ((__global const uint *)(bp0 + 16u))[16u + lane];
            for (uint blk = b_start; blk < b_end; ++blk) {
                uint4 hdr_n = hdr_c; uint q0_n = q0_c, q1_n = q1_c;
                if (blk + 1u < b_end) {
                    __global const uchar *bn = w_row + (ulong)(blk + 1u) * 144ul;
                    hdr_n = *((__global const uint4 *)bn);
                    q0_n = ((__global const uint *)(bn + 16u))[lane];
                    q1_n = ((__global const uint *)(bn + 16u))[16u + lane];
                }
                acc = q4k_p2_block_b1(hdr_c, q0_c, q1_c, act, lane, blk, acc);
                hdr_c = hdr_n; q0_c = q0_n; q1_c = q1_n;
            }
        }
        const float sum = sub_group_reduce_add(acc);
        if (lane == 0u) out[(ulong)sp * n_out + n] = sum;
        return;
    }

    const uint rb = (rows <= 4u) ? 4u : 8u;
    const uint first = (get_num_groups(2) > 1) ? (get_group_id(0) * rb) : 0u;
    const uint r_rem = (rows > first) ? min(rb, rows - first) : 0u;
    if (r_rem == 0u) return;
    if (r_rem == 1u) {
        float acc = 0.0f;
        __global const float *ar = act + (ulong)first * k;
        if (b_start < b_end) {
            __global const uchar *bp0 = w_row + (ulong)b_start * 144ul;
            uint4 hdr_c = *((__global const uint4 *)bp0);
            uint q0_c = ((__global const uint *)(bp0 + 16u))[lane];
            uint q1_c = ((__global const uint *)(bp0 + 16u))[16u + lane];
            for (uint blk = b_start; blk < b_end; ++blk) {
                uint4 hdr_n = hdr_c; uint q0_n = q0_c, q1_n = q1_c;
                if (blk + 1u < b_end) {
                    __global const uchar *bn = w_row + (ulong)(blk + 1u) * 144ul;
                    hdr_n = *((__global const uint4 *)bn);
                    q0_n = ((__global const uint *)(bn + 16u))[lane];
                    q1_n = ((__global const uint *)(bn + 16u))[16u + lane];
                }
                acc = q4k_p2_block_b1(hdr_c, q0_c, q1_c, ar, lane, blk, acc);
                hdr_c = hdr_n; q0_c = q0_n; q1_c = q1_n;
            }
        }
        const float sum = sub_group_reduce_add(acc);
        if (lane == 0u) out[((ulong)sp * rows + first) * n_out + n] = sum;
        return;
    }

    const uint l4 = (lane & 7u) * 4u;
    const uint hi_lane = lane >> 3u;
    const uint s_sh = hi_lane * 16u;
    #define RUN_Q4K_P2_BATCH(N) do { \
        float acc[N] = {0}; \
        const __global float *act0 = act + (ulong)first * k + l4; \
        if (b_start < b_end) { \
            __global const uchar *bp0 = w_row + (ulong)b_start * 144ul; \
            uint4 hdr_c = *((__global const uint4 *)bp0); \
            uint q0_c = ((__global const uint *)(bp0 + 16u))[lane]; \
            uint q1_c = ((__global const uint *)(bp0 + 16u))[16u + lane]; \
            for (uint blk = b_start; blk < b_end; ++blk) { \
                uint4 hdr_n = hdr_c; uint q0_n = q0_c, q1_n = q1_c; \
                if (blk + 1u < b_end) { \
                    __global const uchar *bn = w_row + (ulong)(blk + 1u) * 144ul; \
                    hdr_n = *((__global const uint4 *)bn); \
                    q0_n = ((__global const uint *)(bn + 16u))[lane]; \
                    q1_n = ((__global const uint *)(bn + 16u))[16u + lane]; \
                } \
                const float d = f16_bits_to_f32((ushort)(hdr_c.s0 & 0xFFFFu)); \
                const float dmin = f16_bits_to_f32((ushort)(hdr_c.s0 >> 16u)); \
                const uint k_base = blk << 8u; \
                _Pragma("unroll") \
                for (uint pass = 0u; pass < 2u; ++pass) { \
                    const uint q32 = (pass == 0u) ? q0_c : q1_c; \
                    const uint sc0 = (pass == 0u) ? ((hdr_c.s1 >> s_sh) & 63u) : (((hdr_c.s3 >> s_sh) & 0x0Fu) | (((hdr_c.s1 >> (s_sh + 6u)) & 3u) << 4u)); \
                    const uint m0  = (pass == 0u) ? ((hdr_c.s2 >> s_sh) & 63u) : (((hdr_c.s3 >> (s_sh + 4u)) & 0x0Fu) | (((hdr_c.s2 >> (s_sh + 6u)) & 3u) << 4u)); \
                    const uint sc1 = (pass == 0u) ? ((hdr_c.s1 >> (s_sh + 8u)) & 63u) : (((hdr_c.s3 >> (s_sh + 8u)) & 0x0Fu) | (((hdr_c.s1 >> (s_sh + 14u)) & 3u) << 4u)); \
                    const uint m1  = (pass == 0u) ? ((hdr_c.s2 >> (s_sh + 8u)) & 63u) : (((hdr_c.s3 >> (s_sh + 12u)) & 0x0Fu) | (((hdr_c.s2 >> (s_sh + 14u)) & 3u) << 4u)); \
                    const float d0 = d * (float)sc0, mn0 = dmin * (float)m0; \
                    const float d1 = d * (float)sc1, mn1 = dmin * (float)m1; \
                    const uchar qb0 = (uchar)(q32 & 0xFFu), qb1 = (uchar)((q32 >> 8u) & 0xFFu); \
                    const uchar qb2 = (uchar)((q32 >> 16u) & 0xFFu), qb3 = (uchar)((q32 >> 24u) & 0xFFu); \
                    const float w00 = d0 * (float)(qb0 & 0x0Fu) - mn0, w10 = d1 * (float)(qb0 >> 4u) - mn1; \
                    const float w01 = d0 * (float)(qb1 & 0x0Fu) - mn0, w11 = d1 * (float)(qb1 >> 4u) - mn1; \
                    const float w02 = d0 * (float)(qb2 & 0x0Fu) - mn0, w12 = d1 * (float)(qb2 >> 4u) - mn1; \
                    const float w03 = d0 * (float)(qb3 & 0x0Fu) - mn0, w13 = d1 * (float)(qb3 >> 4u) - mn1; \
                    const uint k0 = k_base + (pass * 2u + hi_lane) * 64u; \
                    _Pragma("unroll") \
                    for (uint j = 0u; j < N; ++j) { \
                        const uint rj = (first + j < rows) ? j : (rows - 1u - first); \
                        __global const float *ar = act0 + (ulong)rj * k + k0; \
                        const float4 a0 = vload4(0, ar); \
                        const float4 a1 = vload4(0, ar + 32u); \
                        acc[j] = mad(w00, a0.s0, mad(w10, a1.s0, acc[j])); \
                        acc[j] = mad(w01, a0.s1, mad(w11, a1.s1, acc[j])); \
                        acc[j] = mad(w02, a0.s2, mad(w12, a1.s2, acc[j])); \
                        acc[j] = mad(w03, a0.s3, mad(w13, a1.s3, acc[j])); \
                    } \
                } \
                hdr_c = hdr_n; q0_c = q0_n; q1_c = q1_n; \
            } \
        } \
        _Pragma("unroll") \
        for (uint j = 0u; j < N; ++j) { \
            const float sum = sub_group_reduce_add(acc[j]); \
            if (lane == 0u && j < r_rem) out[((ulong)sp * rows + first + j) * n_out + n] = sum; \
        } \
    } while (0)
    if (r_rem == 2u) { RUN_Q4K_P2_BATCH(2u); }
    else if (r_rem == 3u) { RUN_Q4K_P2_BATCH(3u); }
    else if (r_rem <= 4u) { RUN_Q4K_P2_BATCH(4u); }
    else { RUN_Q4K_P2_BATCH(8u); }
    #undef RUN_Q4K_P2_BATCH
}

// -----------------------------------------------------------------------------
// -----------------------------------------------------------------------------
// Neon Wave 4b: Row-Planar Q6_K (0 Extra-Bytes/Zeile, 100 % bit-exakt, 0 ULP!)
//   Problem bei Roh-Q6_K: 210 B/Block (2 mod 4) -> unaligned d32-Gather-Trap (+3,59 ms).
//   Loesung: 8 Bloecke = 1.680 B = 105 * 16 B (16-B-ausgerichtet!).
//   Innerhalb jedes 1.680-B-Super-Chunks:
//     [0..1024)    ql: 4 x 256 B (uint4/Lane = 256-B LSC-Burst, je 2 Bloecke)
//     [1024..1536) qh: 2 x 256 B (uint4/Lane = 256-B LSC-Burst, je 4 Bloecke)
//     [1536..1664) sc: 16 x uint2 (8-B-ausgerichtet, sc_even[0..7] + sc_odd[0..7])
//     [1664..1680) d:  1 x uint4 (16-B-ausgerichtet, alle 8 FP16-Scales in 1 Load!)
//   Reduziert LSC-Messages je lm_head-Zeile von ~120 auf 8 koaleszierte Bursts!
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_q6_k_to_planar(
    __global const uchar *src,
    __global uchar *dst,
    const uint n_out,
    const uint k
) {
    const uint n = get_group_id(0) * get_local_size(1) + get_local_id(1);
    const uint lane = get_sub_group_local_id();
    if (n >= n_out) return;
    const uint n_chunks = k >> 11u; // k / 2048 (je 8 Q6_K-Bloecke = 1680 B)
    const ulong row_bytes = (ulong)n_chunks * 1680ul;
    __global const uchar *s_row = src + (ulong)n * row_bytes;
    __global uchar *d_row = dst + (ulong)n * row_bytes;

    for (uint c = 0u; c < n_chunks; ++c) {
        __global const uchar *sc_base = s_row + (ulong)c * 1680ul;
        __global uchar *dc_base = d_row + (ulong)c * 1680ul;

        // 1. ql: 4 Paare a 2 Bloecke -> 4 x 256 B (uint4/Lane)
        #pragma unroll
        for (uint pair = 0u; pair < 4u; ++pair) {
            __global const uchar *bp0 = sc_base + (ulong)(pair * 2u) * 210ul;
            __global const uchar *bp1 = sc_base + (ulong)(pair * 2u + 1u) * 210ul;
            const uint ql_a0 = (uint)((__global const ushort *)(bp0))[lane]
                             | ((uint)((__global const ushort *)(bp0 + 32u))[lane] << 16u);
            const uint ql_b0 = (uint)((__global const ushort *)(bp0 + 64u))[lane]
                             | ((uint)((__global const ushort *)(bp0 + 96u))[lane] << 16u);
            const uint ql_a1 = (uint)((__global const ushort *)(bp1))[lane]
                             | ((uint)((__global const ushort *)(bp1 + 32u))[lane] << 16u);
            const uint ql_b1 = (uint)((__global const ushort *)(bp1 + 64u))[lane]
                             | ((uint)((__global const ushort *)(bp1 + 96u))[lane] << 16u);
            ((__global uint4 *)(dc_base + pair * 256u))[lane] = (uint4)(ql_a0, ql_b0, ql_a1, ql_b1);
        }

        // 2. qh: 2 Quads a 4 Bloecke -> 2 x 256 B (uint4/Lane)
        #pragma unroll
        for (uint quad = 0u; quad < 2u; ++quad) {
            __global const uchar *b0 = sc_base + (ulong)(quad * 4u + 0u) * 210ul;
            __global const uchar *b1 = sc_base + (ulong)(quad * 4u + 1u) * 210ul;
            __global const uchar *b2 = sc_base + (ulong)(quad * 4u + 2u) * 210ul;
            __global const uchar *b3 = sc_base + (ulong)(quad * 4u + 3u) * 210ul;
            const uint h0 = (uint)((__global const ushort *)(b0 + 128u))[lane]
                          | ((uint)((__global const ushort *)(b0 + 160u))[lane] << 16u);
            const uint h1 = (uint)((__global const ushort *)(b1 + 128u))[lane]
                          | ((uint)((__global const ushort *)(b1 + 160u))[lane] << 16u);
            const uint h2 = (uint)((__global const ushort *)(b2 + 128u))[lane]
                          | ((uint)((__global const ushort *)(b2 + 160u))[lane] << 16u);
            const uint h3 = (uint)((__global const ushort *)(b3 + 128u))[lane]
                          | ((uint)((__global const ushort *)(b3 + 160u))[lane] << 16u);
            ((__global uint4 *)(dc_base + 1024u + quad * 256u))[lane] = (uint4)(h0, h1, h2, h3);
        }

        // 3. sc (even/odd getrennt, 8-B-ausgerichtet) + d (16-B-ausgerichtet): Lanes 0..7 je 1 Block
        if (lane < 8u) {
            __global const uchar *bp = sc_base + (ulong)lane * 210ul;
            __global const uchar *s = bp + 192u;
            const uint ev0 = (uint)s[0]  | ((uint)s[2]  << 8u) | ((uint)s[4]  << 16u) | ((uint)s[6]  << 24u);
            const uint ev1 = (uint)s[8]  | ((uint)s[10] << 8u) | ((uint)s[12] << 16u) | ((uint)s[14] << 24u);
            const uint od0 = (uint)s[1]  | ((uint)s[3]  << 8u) | ((uint)s[5]  << 16u) | ((uint)s[7]  << 24u);
            const uint od1 = (uint)s[9]  | ((uint)s[11] << 8u) | ((uint)s[13] << 16u) | ((uint)s[15] << 24u);
            ((__global uint2 *)(dc_base + 1536u))[lane] = (uint2)(ev0, ev1);
            ((__global uint2 *)(dc_base + 1536u))[8u + lane] = (uint2)(od0, od1);
            ((__global ushort *)(dc_base + 1664u))[lane] = *((__global const ushort *)(bp + 208u));
        }
    }
}

static inline float q6k_planar_block_b1(
    const uint ql_a, const uint ql_b, const uint qh,
    const uint2 sc_u2, const ushort d_bits,
    __global const float *act, uint lane, uint blk, float acc
) {
    const float d = f16_bits_to_f32(d_bits);
    const uint k_base = blk << 8u;
    const uint l2 = lane * 2u;
    float blk_acc = 0.0f;

    #pragma unroll
    for (uint n128 = 0u; n128 < 2u; ++n128) {
        const uint k_off = k_base + n128 * 128u;
        const uint ql_w = (n128 == 0u) ? ql_a : ql_b;
        const ushort ql0_p = (ushort)(ql_w & 0xFFFFu);
        const ushort ql1_p = (ushort)(ql_w >> 16u);
        const ushort qh_p  = (n128 == 0u) ? (ushort)(qh & 0xFFFFu) : (ushort)(qh >> 16u);
        const uint sc_w = (n128 == 0u) ? sc_u2.s0 : sc_u2.s1;

        const float s0 = (float)(char)(sc_w & 0xFFu);
        const float s2 = (float)(char)((sc_w >> 8u) & 0xFFu);
        const float s4 = (float)(char)((sc_w >> 16u) & 0xFFu);
        const float s6 = (float)(char)((sc_w >> 24u) & 0xFFu);

        const float2 a1 = vload2(0, act + k_off + l2);
        const float2 a2 = vload2(0, act + k_off + 32u + l2);
        const float2 a3 = vload2(0, act + k_off + 64u + l2);
        const float2 a4 = vload2(0, act + k_off + 96u + l2);

        const uchar ql0_0 = (uchar)(ql0_p & 0xFFu), ql0_1 = (uchar)(ql0_p >> 8u);
        const uchar ql1_0 = (uchar)(ql1_p & 0xFFu), ql1_1 = (uchar)(ql1_p >> 8u);
        const uchar qh_0  = (uchar)(qh_p  & 0xFFu), qh_1  = (uchar)(qh_p  >> 8u);

        const float p0 = (float)((int)((ql0_0 & 0x0Fu) | (((qh_0 >> 0u) & 3u) << 4u)) - 32) * a1.s0
                       + (float)((int)((ql0_1 & 0x0Fu) | (((qh_1 >> 0u) & 3u) << 4u)) - 32) * a1.s1;
        const float p2 = (float)((int)((ql1_0 & 0x0Fu) | (((qh_0 >> 2u) & 3u) << 4u)) - 32) * a2.s0
                       + (float)((int)((ql1_1 & 0x0Fu) | (((qh_1 >> 2u) & 3u) << 4u)) - 32) * a2.s1;
        const float p4 = (float)((int)((ql0_0 >> 4u)   | (((qh_0 >> 4u) & 3u) << 4u)) - 32) * a3.s0
                       + (float)((int)((ql0_1 >> 4u)   | (((qh_1 >> 4u) & 3u) << 4u)) - 32) * a3.s1;
        const float p6 = (float)((int)((ql1_0 >> 4u)   | (((qh_0 >> 6u) & 3u) << 4u)) - 32) * a4.s0
                       + (float)((int)((ql1_1 >> 4u)   | (((qh_1 >> 6u) & 3u) << 4u)) - 32) * a4.s1;

        blk_acc = mad(s0, p0, mad(s2, p2, mad(s4, p4, mad(s6, p6, blk_acc))));
    }
    return mad(d, blk_acc, acc);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_q6_k_planar_gemv(
    __global const uchar *weights,  // [n_out, (k / 2048) * 1680]
    __global const float *act,      // [rows, k]
    __global float *out,            // [rows, n_out]
    const uint n_out,
    const uint k,
    const uint rows
) {
    const uint n = get_group_id(0) * get_local_size(1) + get_local_id(1);
    const uint lane = get_sub_group_local_id();

    const uint n_chunks = k >> 11u;
    const ulong row_bytes = (ulong)n_chunks * 1680ul;
    __global const uchar *w_row = weights + (ulong)n * row_bytes;
    const uint is_hi = lane >> 3u;
    const uint sc_base_idx = is_hi * 8u;

    if (rows == 1u) {
        if (n >= n_out) return;
        float acc = 0.0f;
        for (uint c = 0u; c < n_chunks; ++c) {
            __global const uchar *cp = w_row + (ulong)c * 1680ul;
            const uint4 d_all = *((__global const uint4 *)(cp + 1664u));
            __global const uint2 *sc_ptr = (__global const uint2 *)(cp + 1536u) + sc_base_idx;
            const uint blk0 = c * 8u;

            // Quad 0: Bloecke 0..3 (3 x 256-B uint4-Bursts!)
            {
                const uint4 q01 = ((__global const uint4 *)(cp + 0u))[lane];
                const uint4 q23 = ((__global const uint4 *)(cp + 256u))[lane];
                const uint4 h03 = ((__global const uint4 *)(cp + 1024u))[lane];
                acc = q6k_planar_block_b1(q01.s0, q01.s1, h03.s0, sc_ptr[0], (ushort)(d_all.s0 & 0xFFFFu), act, lane, blk0 + 0u, acc);
                acc = q6k_planar_block_b1(q01.s2, q01.s3, h03.s1, sc_ptr[1], (ushort)(d_all.s0 >> 16u),   act, lane, blk0 + 1u, acc);
                acc = q6k_planar_block_b1(q23.s0, q23.s1, h03.s2, sc_ptr[2], (ushort)(d_all.s1 & 0xFFFFu), act, lane, blk0 + 2u, acc);
                acc = q6k_planar_block_b1(q23.s2, q23.s3, h03.s3, sc_ptr[3], (ushort)(d_all.s1 >> 16u),   act, lane, blk0 + 3u, acc);
            }
            // Quad 1: Bloecke 4..7 (3 x 256-B uint4-Bursts!)
            {
                const uint4 q45 = ((__global const uint4 *)(cp + 512u))[lane];
                const uint4 q67 = ((__global const uint4 *)(cp + 768u))[lane];
                const uint4 h47 = ((__global const uint4 *)(cp + 1280u))[lane];
                acc = q6k_planar_block_b1(q45.s0, q45.s1, h47.s0, sc_ptr[4], (ushort)(d_all.s2 & 0xFFFFu), act, lane, blk0 + 4u, acc);
                acc = q6k_planar_block_b1(q45.s2, q45.s3, h47.s1, sc_ptr[5], (ushort)(d_all.s2 >> 16u),   act, lane, blk0 + 5u, acc);
                acc = q6k_planar_block_b1(q67.s0, q67.s1, h47.s2, sc_ptr[6], (ushort)(d_all.s3 & 0xFFFFu), act, lane, blk0 + 6u, acc);
                acc = q6k_planar_block_b1(q67.s2, q67.s3, h47.s3, sc_ptr[7], (ushort)(d_all.s3 >> 16u),   act, lane, blk0 + 7u, acc);
            }
        }
        const float sum = sub_group_reduce_add(acc);
        if (lane == 0u) out[n] = sum;
        return;
    }

    // Batch-Pfad (rows = 2..8): SLM-gecachter Aktivierungsblock [N][256] (8 SGs teilen sich 1 koaleszierten Load,
    // 8x weniger globale act-Loads, 0 Spill, 0 ULP bitgleich zu decode_q6_k_gemv).
    const uint tid = get_local_id(1) * 16u + lane; // 0..127 (8 SGs x 16 Lanes)
    const uint l2 = lane * 2u;
    __local float a_slm[8 * 256]; // 8 KB SLM (<= 8 WGs/Xe-Core, kein Occupancy-Verlust)

    #define Q6K_PLANAR_ONE_BLK_SLM(N, QL_A, QL_B, QH, SC_U2, D_BITS, BLK) do { \
        const uint k_base = (BLK) << 8u; \
        _Pragma("unroll") \
        for (uint j = 0u; j < N; ++j) { \
            const uint rj = (j < rows) ? j : (rows - 1u); \
            const float2 av = vload2(0, act + (ulong)rj * k + k_base + tid * 2u); \
            a_slm[j * 256u + tid * 2u]      = av.s0; \
            a_slm[j * 256u + tid * 2u + 1u] = av.s1; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (n < n_out) { \
            const float d = f16_bits_to_f32(D_BITS); \
            float b[N] = {0}; \
            _Pragma("unroll") \
            for (uint n128 = 0u; n128 < 2u; ++n128) { \
                const uint k_off = n128 * 128u; \
                const uint ql_w = (n128 == 0u) ? (QL_A) : (QL_B); \
                const ushort ql0_p = (ushort)(ql_w & 0xFFFFu); \
                const ushort ql1_p = (ushort)(ql_w >> 16u); \
                const ushort qh_p  = (n128 == 0u) ? (ushort)((QH) & 0xFFFFu) : (ushort)((QH) >> 16u); \
                const uint sc_w = (n128 == 0u) ? (SC_U2).s0 : (SC_U2).s1; \
                const uchar ql0_0 = (uchar)(ql0_p & 0xFFu), ql0_1 = (uchar)(ql0_p >> 8u); \
                const uchar ql1_0 = (uchar)(ql1_p & 0xFFu), ql1_1 = (uchar)(ql1_p >> 8u); \
                const uchar qh_0  = (uchar)(qh_p  & 0xFFu), qh_1  = (uchar)(qh_p  >> 8u); \
                { \
                    const float s6 = (float)(char)((sc_w >> 24u) & 0xFFu); \
                    const float w0 = (float)((int)((ql1_0 >> 4u) | (((qh_0 >> 6u) & 3u) << 4u)) - 32); \
                    const float w1 = (float)((int)((ql1_1 >> 4u) | (((qh_1 >> 6u) & 3u) << 4u)) - 32); \
                    _Pragma("unroll") \
                    for (uint j = 0u; j < N; ++j) { \
                        const uint idx = j * 256u + k_off + 96u + l2; \
                        b[j] = mad(s6, w0 * a_slm[idx] + w1 * a_slm[idx + 1u], b[j]); \
                    } \
                } \
                { \
                    const float s4 = (float)(char)((sc_w >> 16u) & 0xFFu); \
                    const float w0 = (float)((int)((ql0_0 >> 4u) | (((qh_0 >> 4u) & 3u) << 4u)) - 32); \
                    const float w1 = (float)((int)((ql0_1 >> 4u) | (((qh_1 >> 4u) & 3u) << 4u)) - 32); \
                    _Pragma("unroll") \
                    for (uint j = 0u; j < N; ++j) { \
                        const uint idx = j * 256u + k_off + 64u + l2; \
                        b[j] = mad(s4, w0 * a_slm[idx] + w1 * a_slm[idx + 1u], b[j]); \
                    } \
                } \
                { \
                    const float s2 = (float)(char)((sc_w >> 8u) & 0xFFu); \
                    const float w0 = (float)((int)((ql1_0 & 0x0Fu) | (((qh_0 >> 2u) & 3u) << 4u)) - 32); \
                    const float w1 = (float)((int)((ql1_1 & 0x0Fu) | (((qh_1 >> 2u) & 3u) << 4u)) - 32); \
                    _Pragma("unroll") \
                    for (uint j = 0u; j < N; ++j) { \
                        const uint idx = j * 256u + k_off + 32u + l2; \
                        b[j] = mad(s2, w0 * a_slm[idx] + w1 * a_slm[idx + 1u], b[j]); \
                    } \
                } \
                { \
                    const float s0 = (float)(char)(sc_w & 0xFFu); \
                    const float w0 = (float)((int)((ql0_0 & 0x0Fu) | (((qh_0 >> 0u) & 3u) << 4u)) - 32); \
                    const float w1 = (float)((int)((ql0_1 & 0x0Fu) | (((qh_1 >> 0u) & 3u) << 4u)) - 32); \
                    _Pragma("unroll") \
                    for (uint j = 0u; j < N; ++j) { \
                        const uint idx = j * 256u + k_off + l2; \
                        b[j] = mad(s0, w0 * a_slm[idx] + w1 * a_slm[idx + 1u], b[j]); \
                    } \
                } \
            } \
            _Pragma("unroll") \
            for (uint j = 0u; j < N; ++j) acc[j] = mad(d, b[j], acc[j]); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } while (0)

    #define RUN_Q6K_PLANAR_BATCH(N) do { \
        float acc[N] = {0}; \
        for (uint c = 0u; c < n_chunks; ++c) { \
            const uint blk0 = c * 8u; \
            uint4 d_all = (uint4)(0u); \
            __global const uint2 *sc_ptr = 0; \
            __global const uchar *cp = w_row + (ulong)c * 1680ul; \
            if (n < n_out) { \
                d_all = *((__global const uint4 *)(cp + 1664u)); \
                sc_ptr = (__global const uint2 *)(cp + 1536u) + sc_base_idx; \
            } \
            { \
                uint4 q01 = (uint4)(0u), q23 = (uint4)(0u), h03 = (uint4)(0u); \
                uint2 sc0 = (uint2)(0u), sc1 = (uint2)(0u), sc2 = (uint2)(0u), sc3 = (uint2)(0u); \
                if (n < n_out) { \
                    q01 = ((__global const uint4 *)(cp + 0u))[lane]; \
                    q23 = ((__global const uint4 *)(cp + 256u))[lane]; \
                    h03 = ((__global const uint4 *)(cp + 1024u))[lane]; \
                    sc0 = sc_ptr[0]; sc1 = sc_ptr[1]; sc2 = sc_ptr[2]; sc3 = sc_ptr[3]; \
                } \
                Q6K_PLANAR_ONE_BLK_SLM(N, q01.s0, q01.s1, h03.s0, sc0, (ushort)(d_all.s0 & 0xFFFFu), blk0 + 0u); \
                Q6K_PLANAR_ONE_BLK_SLM(N, q01.s2, q01.s3, h03.s1, sc1, (ushort)(d_all.s0 >> 16u),   blk0 + 1u); \
                Q6K_PLANAR_ONE_BLK_SLM(N, q23.s0, q23.s1, h03.s2, sc2, (ushort)(d_all.s1 & 0xFFFFu), blk0 + 2u); \
                Q6K_PLANAR_ONE_BLK_SLM(N, q23.s2, q23.s3, h03.s3, sc3, (ushort)(d_all.s1 >> 16u),   blk0 + 3u); \
            } \
            { \
                uint4 q45 = (uint4)(0u), q67 = (uint4)(0u), h47 = (uint4)(0u); \
                uint2 sc4 = (uint2)(0u), sc5 = (uint2)(0u), sc6 = (uint2)(0u), sc7 = (uint2)(0u); \
                if (n < n_out) { \
                    q45 = ((__global const uint4 *)(cp + 512u))[lane]; \
                    q67 = ((__global const uint4 *)(cp + 768u))[lane]; \
                    h47 = ((__global const uint4 *)(cp + 1280u))[lane]; \
                    sc4 = sc_ptr[4]; sc5 = sc_ptr[5]; sc6 = sc_ptr[6]; sc7 = sc_ptr[7]; \
                } \
                Q6K_PLANAR_ONE_BLK_SLM(N, q45.s0, q45.s1, h47.s0, sc4, (ushort)(d_all.s2 & 0xFFFFu), blk0 + 4u); \
                Q6K_PLANAR_ONE_BLK_SLM(N, q45.s2, q45.s3, h47.s1, sc5, (ushort)(d_all.s2 >> 16u),   blk0 + 5u); \
                Q6K_PLANAR_ONE_BLK_SLM(N, q67.s0, q67.s1, h47.s2, sc6, (ushort)(d_all.s3 & 0xFFFFu), blk0 + 6u); \
                Q6K_PLANAR_ONE_BLK_SLM(N, q67.s2, q67.s3, h47.s3, sc7, (ushort)(d_all.s3 >> 16u),   blk0 + 7u); \
            } \
        } \
        if (n < n_out) { \
            _Pragma("unroll") \
            for (uint j = 0u; j < N; ++j) { \
                const float sum = sub_group_reduce_add(acc[j]); \
                if (lane == 0u && j < rows) out[(ulong)j * n_out + n] = sum; \
            } \
        } \
    } while (0)
    if (rows == 2u) { RUN_Q6K_PLANAR_BATCH(2u); }
    else if (rows == 3u) { RUN_Q6K_PLANAR_BATCH(3u); }
    else if (rows == 4u) { RUN_Q6K_PLANAR_BATCH(4u); }
    else { RUN_Q6K_PLANAR_BATCH(8u); }
    #undef RUN_Q6K_PLANAR_BATCH
    #undef Q6K_PLANAR_ONE_BLK_SLM
}

// -----------------------------------------------------------------------------
// Neon Wave 6 Fusion #2: QSA 4-Matrix BF16 Co-Launch auf geteiltem x[rows][2048]
//   Ersetzt 4 Einzelstarts (idx.k_proj n=128 sp=16, qw.k n=512 sp=4, qw.v n=512 sp=4,
//   idx.q_proj n=512 sp=4) durch 1 Start (-30 Starts/Schritt ueber 10 QSA-Schichten).
//   Local: (16, 4, 1), Grid: (1664, ceil(rows/8), 1)
//     g in [0, 128):     idx.k_proj[g]       (split=16 -> 0 ULP!)
//     g in [128, 640):   qw.k[g - 128]       (split=4  -> 0 ULP!)
//     g in [640, 1152):  qw.v[g - 640]       (split=4  -> 0 ULP!)
//     g in [1152, 1664): idx.q_proj[g - 1152](split=4  -> 0 ULP!)
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void decode_bf16_qsa4_gemv(
    __global const ushort *w0,   // idx.k_proj [128, 2048]
    __global const ushort *w1,   // qw.k       [512, 2048]
    __global const ushort *w2,   // qw.v       [512, 2048]
    __global const ushort *w3,   // idx.q_proj [512, 2048]
    __global const float *act,   // [rows, 2048]
    __global float *o0,          // [rows, 128]
    __global float *o1,          // [rows, 512]
    __global float *o2,          // [rows, 512]
    __global float *o3,          // [rows, 512]
    const uint rows
) {
    __local float smem[16][8];
    const uint g = get_group_id(0);
    const uint first = get_group_id(1) * 8u;
    const uint sg = get_local_id(1);
    const uint lane = get_sub_group_local_id();
    if (g >= 1664u || first >= rows) return;
    const uint r_rem = min(8u, rows - first);

    __global const ushort *w_row;
    __global float *out_ptr;
    uint n_out, n, split_k;
    if (g < 128u) {
        n = g; n_out = 128u; split_k = 16u; w_row = w0 + (ulong)n * 2048ul; out_ptr = o0;
    } else if (g < 640u) {
        n = g - 128u; n_out = 512u; split_k = 4u; w_row = w1 + (ulong)n * 2048ul; out_ptr = o1;
    } else if (g < 1152u) {
        n = g - 640u; n_out = 512u; split_k = 4u; w_row = w2 + (ulong)n * 2048ul; out_ptr = o2;
    } else {
        n = g - 1152u; n_out = 512u; split_k = 4u; w_row = w3 + (ulong)n * 2048ul; out_ptr = o3;
    }
    const uint k_per_sp = (split_k == 16u) ? 128u : 512u;

    if (r_rem == 1u) {
        __global const float *ar = act + (ulong)first * 2048ul;
        for (uint sp = sg; sp < split_k; sp += 4u) {
            const uint k_start = sp * k_per_sp;
            const uint k_end = k_start + k_per_sp;
            float acc = 0.0f;
            #pragma unroll 4
            for (uint ki = k_start + lane; ki < k_end; ki += 16u) {
                acc = mad(as_float((uint)w_row[ki] << 16u), ar[ki], acc);
            }
            const float sum = sub_group_reduce_add(acc);
            if (lane == 0u) smem[sp][0] = sum;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0u && lane == 0u) {
            float tot = 0.0f;
            for (uint s = 0u; s < split_k; ++s) tot += smem[s][0];
            out_ptr[(ulong)first * n_out + n] = tot;
        }
        return;
    }

    __global const float *act0 = act + (ulong)first * 2048ul;
    for (uint sp = sg; sp < split_k; sp += 4u) {
        const uint k_start = sp * k_per_sp;
        const uint k_end = k_start + k_per_sp;
        float acc[8] = {0};
        #pragma unroll 4
        for (uint ki = k_start + lane; ki < k_end; ki += 16u) {
            const float w = as_float((uint)w_row[ki] << 16u);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const uint rj = min(j, r_rem - 1u);
                acc[j] = mad(w, act0[(ulong)rj * 2048ul + ki], acc[j]);
            }
        }
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const float sum = sub_group_reduce_add(acc[j]);
            if (lane == 0u) smem[sp][j] = sum;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0u && lane < r_rem) {
        float tot = 0.0f;
        for (uint s = 0u; s < split_k; ++s) tot += smem[s][lane];
        out_ptr[((ulong)first + lane) * n_out + n] = tot;
    }
}
