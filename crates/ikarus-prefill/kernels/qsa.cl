#pragma OPENCL EXTENSION cl_khr_fp16 : enable
inline void fwht256_acc_qsa(float2 x[8], const uint lane) {
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        float a = x[i].x, b = x[i].y;
        x[i].x = a + b; x[i].y = a - b;
    }
    #pragma unroll
    for (uint bit = 1u; bit <= 8u; bit <<= 1u) {
        bool hi = (lane & bit) != 0u;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float yx = intel_sub_group_shuffle_xor(x[i].x, bit);
            float yy = intel_sub_group_shuffle_xor(x[i].y, bit);
            x[i].x = hi ? (yx - x[i].x) : (x[i].x + yx);
            x[i].y = hi ? (yy - x[i].y) : (x[i].y + yy);
        }
    }
    #pragma unroll
    for (uint i = 0u; i < 8u; i += 2u) {
        float2 a = x[i], b = x[i + 1u];
        x[i] = a + b; x[i + 1u] = a - b;
    }
    #pragma unroll
    for (uint base = 0u; base < 8u; base += 4u) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            float2 a = x[base + j], b = x[base + j + 2u];
            x[base + j] = a + b; x[base + j + 2u] = a - b;
        }
    }
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        float2 a = x[j], b = x[j + 4u];
        x[j] = a + b; x[j + 4u] = a - b;
    }
}
// Query-Köpfe je KV-Kopf: Qwen4 8, Flash-Next 12. K und V laden immer die Untergruppen 0..3 und 4..7.
#ifdef FLASH_NEXT
#define POOL_QH 12u
#define POOL_WG 192
#define POOL_LOAD_V else if (sg < 8u)
#else
#define POOL_QH 8u
#define POOL_WG 128
#define POOL_LOAD_V else
#endif
// One SIMD16 subgroup per (prompt row, query head). No score matrix.
// Each lane consumes a byte per iteration, even component in the low nibble.
inline float2 pair4(uchar b) {
    return convert_float2((int2)((int)(b&15)^8,(int)(b>>4)^8)-8);
}
#ifdef DIRECT_POOL
// Neon-2: 8:1 GQA-Workgroup (8 SG16 = alle 8 Query-Köpfe eines KV-Kopfs teilen 1 KV-Load im SLM).
// Lädt je 4er-Gruppe alle 4 Tokens (K+V = 1024 B) kooperativ und koalesziert in SLM -> ~8x weniger KV-Traffic.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(POOL_WG,1,1)))
kernel void prefill_pool(global const float *qg,global const uchar *history,
                         global float *out,uint rows,uint first,
                         global const uint *groups,global const uint *counts,
                         global const uchar *status){
    __local uchar k_slm[4][128];
    __local uchar v_slm[4][128];
    __local float sk_slm[4];
    __local float sv_slm[4];
    __local uint grp_valid;

    const uint r = get_group_id(1);
    const uint kvh = get_group_id(0); // 0 oder 1
    const uint tid = get_local_id(0);
    const uint sg = tid >> 4u;        // 0..7 (Query-Kopf innerhalb kvh)
    const uint lane = tid & 15u;
    const uint h = kvh * POOL_QH + sg;
    if (r >= rows) return;

    qg += (size_t)(2u * POOL_QH * r + h) * 512ul;
    out += (size_t)(2u * POOL_QH * r + h) * 256ul;

    const uint full = (first + r + 1u) / 4u;
    const uint selected = min(full, 512u);
    const uint tail_n = (first + r + 1u) & 3u;
    bool valid = (counts[r] == selected);

    float2 q[8], acc[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        q[i] = vload2(i * 16u + lane, qg);
        acc[i] = (float2)0;
    }
    float m = -INFINITY, sum = 0.0f;

    const uint k_off = 128u * kvh;
    const uint v_off = 256u + 128u * kvh;

    // 1. Vollständige 4er-Gruppen kooperativ laden (4 Tokens x 256 B = 1024 B -> 8 B/Thread)
    uint prev_g = 0u;
    for (uint gi = 0u; gi < selected && valid; ++gi) {
        const uint g = groups[(size_t)r * 512ul + gi];
        if (tid == 0u) {
            uint ok = (g < full && (gi == 0u || g > prev_g)) ? 1u : 0u;
            if (ok) {
                const uint t0 = 4u * g;
                #pragma unroll
                for (uint tt = 0u; tt < 4u; ++tt) {
                    if (any(vload4(t0 + tt, status) != (uchar4)0)) ok = 0u;
                }
            }
            grp_valid = ok;
        }
        prev_g = g;

        // 8 Subgroups laden 4 Tokens (sg 0..3 -> K, sg 4..7 -> V), 16 Lanes x 8 B = 128 B koalesziert
        const uint tt = sg & 3u;
        const uint tok = 4u * g + tt;
        global const uchar *p = history + (size_t)tok * 520ul;
        const uchar8 chunk = vload8(lane, p + ((sg < 4u) ? k_off : v_off));
        if (sg < 4u) {
            vstore8(chunk, lane, &k_slm[tt][0]);
            if (lane == 0u) {
                global const half *s = (global const half *)(p + 512u) + kvh;
                sk_slm[tt] = vload_half(0, s) * 0.0625f;
                sv_slm[tt] = vload_half(2, s);
            }
        } POOL_LOAD_V {
            vstore8(chunk, lane, &v_slm[tt][0]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (!grp_valid) { valid = false; break; }

        #pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            float d = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) d += dot(q[i], pair4(k_slm[t][16u * i + lane]));
            const float score = sub_group_reduce_add(d) * sk_slm[t];
            const float next = fmax(m, score);
            const float old = exp(m - next);
            const float w = exp(score - next);
            sum = sum * old + w;
            m = next;
            const float svw = sv_slm[t] * w;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) acc[i] = acc[i] * old + svw * pair4(v_slm[t][16u * i + lane]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 2. Resttokens (0..3) der unvollständigen Gruppe full
    if (tail_n > 0u && valid) {
        if (tid == 0u) {
            uint ok = 1u;
            const uint t0 = 4u * full;
            for (uint tt = 0u; tt < tail_n; ++tt) {
                if (any(vload4(t0 + tt, status) != (uchar4)0)) ok = 0u;
            }
            grp_valid = ok;
        }
        const uint tt = sg & 3u;
        if (tt < tail_n) {
            const uint tok = 4u * full + tt;
            global const uchar *p = history + (size_t)tok * 520ul;
            const uchar8 chunk = vload8(lane, p + ((sg < 4u) ? k_off : v_off));
            if (sg < 4u) {
                vstore8(chunk, lane, &k_slm[tt][0]);
                if (lane == 0u) {
                    global const half *s = (global const half *)(p + 512u) + kvh;
                    sk_slm[tt] = vload_half(0, s) * 0.0625f;
                    sv_slm[tt] = vload_half(2, s);
                }
            } POOL_LOAD_V {
                vstore8(chunk, lane, &v_slm[tt][0]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (!grp_valid) {
            valid = false;
        } else {
            for (uint t = 0u; t < tail_n; ++t) {
                float d = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) d += dot(q[i], pair4(k_slm[t][16u * i + lane]));
                const float score = sub_group_reduce_add(d) * sk_slm[t];
                const float next = fmax(m, score);
                const float old = exp(m - next);
                const float w = exp(score - next);
                sum = sum * old + w;
                m = next;
                const float svw = sv_slm[t] * w;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) acc[i] = acc[i] * old + svw * pair4(v_slm[t][16u * i + lane]);
            }
        }
    }

    fwht256_acc_qsa(acc, lane);
    sum *= 16.0f;
    if (!valid) sum = NAN;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const float2 gate = vload2(16u * i + lane, qg + 256u);
        vstore2((acc[i] / sum) / (1.0f + exp(-gate)), 16u * i + lane, out);
    }
}

// Neon: Langkontext-Decode Split-KV Attention (32K..256K):
// Verteilt die bis zu 512 aktiven 4er-Gruppen auf `splits` (z. B. 16) Workgroups je KV-Kopf
// -> 32 WGs bei B1 (statt 2 WGs!) / 256 WGs bei B8, alle 8 Q-Köpfe teilen 1 koaleszierten KV-Load im SLM.
// partial-Layout: [rows][16][splits][258] float: [0]=m, [1]=sum, [2..258]=acc[256].
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(POOL_WG,1,1)))
kernel void prefill_pool_decode_split(
    global const float *qg,
    global const uchar *history,
    global float *partial,
    uint rows,
    uint first,
    global const uint *groups,
    global const uint *counts,
    global const uchar *status,
    uint splits
) {
    __local uchar k_slm[4][128];
    __local uchar v_slm[4][128];
    __local float sk_slm[4];
    __local float sv_slm[4];
    __local uint grp_valid;

    const uint kvh = get_group_id(0);
    const uint r = get_group_id(1);
    const uint sp = get_group_id(2);
    const uint tid = get_local_id(0);
    const uint sg = tid >> 4u;
    const uint lane = tid & 15u;
    const uint h = kvh * POOL_QH + sg;
    if (r >= rows || sp >= splits) return;

    qg += (size_t)(2u * POOL_QH * r + h) * 512ul;
    const uint full = (first + r + 1u) / 4u;
    const uint selected = min(full, 512u);
    const uint tail_n = (first + r + 1u) & 3u;
    bool valid = (counts[r] == selected);

    const uint per = (selected + splits - 1u) / splits;
    const uint g_start = sp * per;
    const uint g_end = min(g_start + per, selected);

    float2 q[8], acc[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        q[i] = vload2(i * 16u + lane, qg);
        acc[i] = (float2)0;
    }
    float m = -INFINITY, sum = 0.0f;

    const uint k_off = 128u * kvh;
    const uint v_off = 256u + 128u * kvh;

    uint prev_g = (g_start > 0u) ? groups[(size_t)r * 512ul + g_start - 1u] : 0u;
    for (uint gi = g_start; gi < g_end && valid; ++gi) {
        const uint g = groups[(size_t)r * 512ul + gi];
        if (tid == 0u) {
            uint ok = (g < full && (gi == 0u || g > prev_g)) ? 1u : 0u;
            if (ok) {
                const uint t0 = 4u * g;
                #pragma unroll
                for (uint tt = 0u; tt < 4u; ++tt) {
                    if (any(vload4(t0 + tt, status) != (uchar4)0)) ok = 0u;
                }
            }
            grp_valid = ok;
        }
        prev_g = g;

        const uint tt = sg & 3u;
        const uint tok = 4u * g + tt;
        global const uchar *p = history + (size_t)tok * 520ul;
        const uchar8 chunk = vload8(lane, p + ((sg < 4u) ? k_off : v_off));
        if (sg < 4u) {
            vstore8(chunk, lane, &k_slm[tt][0]);
            if (lane == 0u) {
                global const half *s = (global const half *)(p + 512u) + kvh;
                sk_slm[tt] = vload_half(0, s) * 0.0625f;
                sv_slm[tt] = vload_half(2, s);
            }
        } POOL_LOAD_V {
            vstore8(chunk, lane, &v_slm[tt][0]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (!grp_valid) { valid = false; break; }

        #pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            float d = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) d += dot(q[i], pair4(k_slm[t][16u * i + lane]));
            const float score = sub_group_reduce_add(d) * sk_slm[t];
            const float next = fmax(m, score);
            const float old = exp(m - next);
            const float w = exp(score - next);
            sum = sum * old + w;
            m = next;
            const float svw = sv_slm[t] * w;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) acc[i] = acc[i] * old + svw * pair4(v_slm[t][16u * i + lane]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (sp == splits - 1u && tail_n > 0u && valid) {
        if (tid == 0u) {
            uint ok = 1u;
            const uint t0 = 4u * full;
            for (uint tt = 0u; tt < tail_n; ++tt) {
                if (any(vload4(t0 + tt, status) != (uchar4)0)) ok = 0u;
            }
            grp_valid = ok;
        }
        const uint tt = sg & 3u;
        if (tt < tail_n) {
            const uint tok = 4u * full + tt;
            global const uchar *p = history + (size_t)tok * 520ul;
            const uchar8 chunk = vload8(lane, p + ((sg < 4u) ? k_off : v_off));
            if (sg < 4u) {
                vstore8(chunk, lane, &k_slm[tt][0]);
                if (lane == 0u) {
                    global const half *s = (global const half *)(p + 512u) + kvh;
                    sk_slm[tt] = vload_half(0, s) * 0.0625f;
                    sv_slm[tt] = vload_half(2, s);
                }
            } POOL_LOAD_V {
                vstore8(chunk, lane, &v_slm[tt][0]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (!grp_valid) {
            valid = false;
        } else {
            for (uint t = 0u; t < tail_n; ++t) {
                float d = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) d += dot(q[i], pair4(k_slm[t][16u * i + lane]));
                const float score = sub_group_reduce_add(d) * sk_slm[t];
                const float next = fmax(m, score);
                const float old = exp(m - next);
                const float w = exp(score - next);
                sum = sum * old + w;
                m = next;
                const float svw = sv_slm[t] * w;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) acc[i] = acc[i] * old + svw * pair4(v_slm[t][16u * i + lane]);
            }
        }
    }

    global float *dst = partial + (((size_t)r * (2ul * POOL_QH) + h) * splits + sp) * 258ul;
    if (lane == 0u) {
        dst[0] = m;
        dst[1] = valid ? sum : NAN;
    }
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) vstore2(acc[i], i * 16u + lane, dst + 2u);
}

// Neon-2 (Stufe 3, #515/#517): Batched Multi-Slot Split-KV-Decode.
// Rechnet `rows` unabhängige Slots (je 1 Token an absoluter Position `firsts[r]`,
// eigene KV-History `history_ptrs[r]` und Status `status_ptrs[r]`) in 1 Start je Schicht.
// 0 ULP bitgleich zu `rows` Einzelaufrufen von `prefill_pool_decode_split`.
// Grid: [2, rows, splits], Local: [128, 1, 1]. Reduce über bestehendes `prefill_pool_decode_reduce`.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(POOL_WG,1,1)))
kernel void prefill_pool_decode_split_batch(
    global const float *qg,
    global const ulong *history_ptrs,
    global float *partial,
    uint rows,
    global const uint *firsts,
    global const uint *groups,
    global const uint *counts,
    global const ulong *status_ptrs,
    uint splits
) {
    __local uchar k_slm[4][128];
    __local uchar v_slm[4][128];
    __local float sk_slm[4];
    __local float sv_slm[4];
    __local uint grp_valid;

    const uint kvh = get_group_id(0);
    const uint r = get_group_id(1);
    const uint sp = get_group_id(2);
    const uint tid = get_local_id(0);
    const uint sg = tid >> 4u;
    const uint lane = tid & 15u;
    const uint h = kvh * POOL_QH + sg;
    if (r >= rows || sp >= splits) return;

    global const uchar *history = (global const uchar *)(uintptr_t)history_ptrs[r];
    global const uchar *status = (global const uchar *)(uintptr_t)status_ptrs[r];
    const uint first = firsts[r];

    qg += (size_t)(2u * POOL_QH * r + h) * 512ul;
    const uint full = (first + 1u) / 4u;
    const uint selected = min(full, 512u);
    const uint tail_n = (first + 1u) & 3u;
    bool valid = (counts[r] == selected);

    const uint per = (selected + splits - 1u) / splits;
    const uint g_start = sp * per;
    const uint g_end = min(g_start + per, selected);

    float2 q[8], acc[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        q[i] = vload2(i * 16u + lane, qg);
        acc[i] = (float2)0;
    }
    float m = -INFINITY, sum = 0.0f;

    const uint k_off = 128u * kvh;
    const uint v_off = 256u + 128u * kvh;

    uint prev_g = (g_start > 0u) ? groups[(size_t)r * 512ul + g_start - 1u] : 0u;
    for (uint gi = g_start; gi < g_end && valid; ++gi) {
        const uint g = groups[(size_t)r * 512ul + gi];
        if (tid == 0u) {
            uint ok = (g < full && (gi == 0u || g > prev_g)) ? 1u : 0u;
            if (ok && status != 0) {
                const uint t0 = 4u * g;
                #pragma unroll
                for (uint tt = 0u; tt < 4u; ++tt) {
                    if (any(vload4(t0 + tt, status) != (uchar4)0)) ok = 0u;
                }
            }
            grp_valid = ok;
        }
        prev_g = g;

        const uint tt = sg & 3u;
        const uint tok = 4u * g + tt;
        global const uchar *p = history + (size_t)tok * 520ul;
        const uchar8 chunk = vload8(lane, p + ((sg < 4u) ? k_off : v_off));
        if (sg < 4u) {
            vstore8(chunk, lane, &k_slm[tt][0]);
            if (lane == 0u) {
                global const half *s = (global const half *)(p + 512u) + kvh;
                sk_slm[tt] = vload_half(0, s) * 0.0625f;
                sv_slm[tt] = vload_half(2, s);
            }
        } POOL_LOAD_V {
            vstore8(chunk, lane, &v_slm[tt][0]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (!grp_valid) { valid = false; break; }

        #pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            float d = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) d += dot(q[i], pair4(k_slm[t][16u * i + lane]));
            const float score = sub_group_reduce_add(d) * sk_slm[t];
            const float next = fmax(m, score);
            const float old = exp(m - next);
            const float w = exp(score - next);
            sum = sum * old + w;
            m = next;
            const float svw = sv_slm[t] * w;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) acc[i] = acc[i] * old + svw * pair4(v_slm[t][16u * i + lane]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (sp == splits - 1u && tail_n > 0u && valid) {
        if (tid == 0u) {
            uint ok = 1u;
            if (status != 0) {
                const uint t0 = 4u * full;
                for (uint tt = 0u; tt < tail_n; ++tt) {
                    if (any(vload4(t0 + tt, status) != (uchar4)0)) ok = 0u;
                }
            }
            grp_valid = ok;
        }
        const uint tt = sg & 3u;
        if (tt < tail_n) {
            const uint tok = 4u * full + tt;
            global const uchar *p = history + (size_t)tok * 520ul;
            const uchar8 chunk = vload8(lane, p + ((sg < 4u) ? k_off : v_off));
            if (sg < 4u) {
                vstore8(chunk, lane, &k_slm[tt][0]);
                if (lane == 0u) {
                    global const half *s = (global const half *)(p + 512u) + kvh;
                    sk_slm[tt] = vload_half(0, s) * 0.0625f;
                    sv_slm[tt] = vload_half(2, s);
                }
            } POOL_LOAD_V {
                vstore8(chunk, lane, &v_slm[tt][0]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (!grp_valid) {
            valid = false;
        } else {
            for (uint t = 0u; t < tail_n; ++t) {
                float d = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) d += dot(q[i], pair4(k_slm[t][16u * i + lane]));
                const float score = sub_group_reduce_add(d) * sk_slm[t];
                const float next = fmax(m, score);
                const float old = exp(m - next);
                const float w = exp(score - next);
                sum = sum * old + w;
                m = next;
                const float svw = sv_slm[t] * w;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) acc[i] = acc[i] * old + svw * pair4(v_slm[t][16u * i + lane]);
            }
        }
    }

    global float *dst = partial + (((size_t)r * (2ul * POOL_QH) + h) * splits + sp) * 258ul;
    if (lane == 0u) {
        dst[0] = m;
        dst[1] = valid ? sum : NAN;
    }
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) vstore2(acc[i], i * 16u + lane, dst + 2u);
}

// -----------------------------------------------------------------------------
// P1 Wave 2 (Neon): Fast Split-KV-Decode (Single + Batch)
//   - Double-Buffered SLM (2 KB): 1 barrier() statt 2 je 4-Token-Gruppe!
//   - 4-Token-Block-Softmax: 1x acc[8]-Rescale & 1x exp(m-next) je Gruppe statt 4x!
//   - Exakte FP32-Arithmetik (kein native_exp), kompatibel mit prefill_pool_decode_reduce.
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128,1,1)))
kernel void prefill_pool_decode_split_fast(
    global const float *qg,
    global const uchar *history,
    global float *partial,
    uint rows,
    uint first,
    global const uint *groups,
    global const uint *counts,
    global const uchar *status,
    uint splits
) {
    __local uchar k_slm[2][4][128];
    __local uchar v_slm[2][4][128];
    __local float sk_slm[2][4];
    __local float sv_slm[2][4];
    __local uint grp_valid[2];

    const uint kvh = get_group_id(0);
    const uint r = get_group_id(1);
    const uint sp = get_group_id(2);
    const uint tid = get_local_id(0);
    const uint sg = tid >> 4u;
    const uint lane = tid & 15u;
    const uint h = kvh * 8u + sg;
    if (r >= rows || sp >= splits) return;

    qg += (size_t)(16u * r + h) * 512ul;
    const uint full = (first + r + 1u) / 4u;
    const uint selected = min(full, 512u);
    const uint tail_n = (first + r + 1u) & 3u;
    bool valid = (counts[r] == selected);

    const uint per = (selected + splits - 1u) / splits;
    const uint g_start = sp * per;
    const uint g_end = min(g_start + per, selected);

    float2 q[8], acc[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        q[i] = vload2(i * 16u + lane, qg);
        acc[i] = (float2)0;
    }
    float m = -INFINITY, sum = 0.0f;

    const uint k_off = 128u * kvh;
    const uint v_off = 256u + 128u * kvh;

    uint prev_g = (g_start > 0u) ? groups[(size_t)r * 512ul + g_start - 1u] : 0u;
    uint buf = 0u;
    for (uint gi = g_start; gi < g_end && valid; ++gi) {
        const uint g = groups[(size_t)r * 512ul + gi];
        if (tid == 0u) {
            uint ok = (g < full && (gi == 0u || g > prev_g)) ? 1u : 0u;
            if (ok) {
                const uint t0 = 4u * g;
                #pragma unroll
                for (uint tt = 0u; tt < 4u; ++tt) {
                    if (any(vload4(t0 + tt, status) != (uchar4)0)) ok = 0u;
                }
            }
            grp_valid[buf] = ok;
        }
        prev_g = g;

        const uint tt = sg & 3u;
        const uint tok = 4u * g + tt;
        global const uchar *p = history + (size_t)tok * 520ul;
        const uchar8 chunk = vload8(lane, p + ((sg < 4u) ? k_off : v_off));
        if (sg < 4u) {
            vstore8(chunk, lane, &k_slm[buf][tt][0]);
            if (lane == 0u) {
                global const float *s = (global const float *)(p + 512u) + kvh;
                sk_slm[buf][tt] = s[0] * 0.0625f;
                sv_slm[buf][tt] = s[2];
            }
        } else {
            vstore8(chunk, lane, &v_slm[buf][tt][0]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (!grp_valid[buf]) { valid = false; break; }

        #pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            float d = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) d += dot(q[i], pair4(k_slm[buf][t][16u * i + lane]));
            const float score = sub_group_reduce_add(d) * sk_slm[buf][t];
            const float next = fmax(m, score);
            const float old = exp(m - next);
            const float w = exp(score - next);
            sum = sum * old + w;
            m = next;
            const float svw = sv_slm[buf][t] * w;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) acc[i] = acc[i] * old + svw * pair4(v_slm[buf][t][16u * i + lane]);
        }
        buf ^= 1u;
    }

    if (sp == splits - 1u && tail_n > 0u && valid) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid == 0u) {
            uint ok = 1u;
            const uint t0 = 4u * full;
            for (uint tt = 0u; tt < tail_n; ++tt) {
                if (any(vload4(t0 + tt, status) != (uchar4)0)) ok = 0u;
            }
            grp_valid[0] = ok;
        }
        const uint tt = sg & 3u;
        if (tt < tail_n) {
            const uint tok = 4u * full + tt;
            global const uchar *p = history + (size_t)tok * 520ul;
            const uchar8 chunk = vload8(lane, p + ((sg < 4u) ? k_off : v_off));
            if (sg < 4u) {
                vstore8(chunk, lane, &k_slm[0][tt][0]);
                if (lane == 0u) {
                    global const float *s = (global const float *)(p + 512u) + kvh;
                    sk_slm[0][tt] = s[0] * 0.0625f;
                    sv_slm[0][tt] = s[2];
                }
            } else {
                vstore8(chunk, lane, &v_slm[0][tt][0]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (!grp_valid[0]) {
            valid = false;
        } else {
            for (uint t = 0u; t < tail_n; ++t) {
                float d = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) d += dot(q[i], pair4(k_slm[0][t][16u * i + lane]));
                const float score = sub_group_reduce_add(d) * sk_slm[0][t];
                const float next = fmax(m, score);
                const float old = exp(m - next);
                const float w = exp(score - next);
                sum = sum * old + w;
                m = next;
                const float svw = sv_slm[0][t] * w;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) acc[i] = acc[i] * old + svw * pair4(v_slm[0][t][16u * i + lane]);
            }
        }
    }

    global float *dst = partial + (((size_t)r * 16ul + h) * splits + sp) * 258ul;
    if (lane == 0u) {
        dst[0] = m;
        dst[1] = valid ? sum : NAN;
    }
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) vstore2(acc[i], i * 16u + lane, dst + 2u);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128,1,1)))
kernel void prefill_pool_decode_split_batch_fast(
    global const float *qg,
    global const ulong *history_ptrs,
    global float *partial,
    uint rows,
    global const uint *firsts,
    global const uint *groups,
    global const uint *counts,
    global const ulong *status_ptrs,
    uint splits
) {
    __local uchar k_slm[2][4][128];
    __local uchar v_slm[2][4][128];
    __local float sk_slm[2][4];
    __local float sv_slm[2][4];
    __local uint grp_valid[2];

    const uint kvh = get_group_id(0);
    const uint r = get_group_id(1);
    const uint sp = get_group_id(2);
    const uint tid = get_local_id(0);
    const uint sg = tid >> 4u;
    const uint lane = tid & 15u;
    const uint h = kvh * 8u + sg;
    if (r >= rows || sp >= splits) return;

    global const uchar *history = (global const uchar *)(uintptr_t)history_ptrs[r];
    global const uchar *status = (global const uchar *)(uintptr_t)status_ptrs[r];
    const uint first = firsts[r];

    qg += (size_t)(16u * r + h) * 512ul;
    const uint full = (first + 1u) / 4u;
    const uint selected = min(full, 512u);
    const uint tail_n = (first + 1u) & 3u;
    bool valid = (counts[r] == selected);

    const uint per = (selected + splits - 1u) / splits;
    const uint g_start = sp * per;
    const uint g_end = min(g_start + per, selected);

    float2 q[8], acc[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        q[i] = vload2(i * 16u + lane, qg);
        acc[i] = (float2)0;
    }
    float m = -INFINITY, sum = 0.0f;

    const uint k_off = 128u * kvh;
    const uint v_off = 256u + 128u * kvh;

    uint prev_g = (g_start > 0u) ? groups[(size_t)r * 512ul + g_start - 1u] : 0u;
    uint buf = 0u;
    for (uint gi = g_start; gi < g_end && valid; ++gi) {
        const uint g = groups[(size_t)r * 512ul + gi];
        if (tid == 0u) {
            uint ok = (g < full && (gi == 0u || g > prev_g)) ? 1u : 0u;
            if (ok && status != 0) {
                const uint t0 = 4u * g;
                #pragma unroll
                for (uint tt = 0u; tt < 4u; ++tt) {
                    if (any(vload4(t0 + tt, status) != (uchar4)0)) ok = 0u;
                }
            }
            grp_valid[buf] = ok;
        }
        prev_g = g;

        const uint tt = sg & 3u;
        const uint tok = 4u * g + tt;
        global const uchar *p = history + (size_t)tok * 520ul;
        const uchar8 chunk = vload8(lane, p + ((sg < 4u) ? k_off : v_off));
        if (sg < 4u) {
            vstore8(chunk, lane, &k_slm[buf][tt][0]);
            if (lane == 0u) {
                global const float *s = (global const float *)(p + 512u) + kvh;
                sk_slm[buf][tt] = s[0] * 0.0625f;
                sv_slm[buf][tt] = s[2];
            }
        } else {
            vstore8(chunk, lane, &v_slm[buf][tt][0]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (!grp_valid[buf]) { valid = false; break; }

        #pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            float d = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) d += dot(q[i], pair4(k_slm[buf][t][16u * i + lane]));
            const float score = sub_group_reduce_add(d) * sk_slm[buf][t];
            const float next = fmax(m, score);
            const float old = exp(m - next);
            const float w = exp(score - next);
            sum = sum * old + w;
            m = next;
            const float svw = sv_slm[buf][t] * w;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) acc[i] = acc[i] * old + svw * pair4(v_slm[buf][t][16u * i + lane]);
        }
        buf ^= 1u;
    }

    if (sp == splits - 1u && tail_n > 0u && valid) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid == 0u) {
            uint ok = 1u;
            if (status != 0) {
                const uint t0 = 4u * full;
                for (uint tt = 0u; tt < tail_n; ++tt) {
                    if (any(vload4(t0 + tt, status) != (uchar4)0)) ok = 0u;
                }
            }
            grp_valid[0] = ok;
        }
        const uint tt = sg & 3u;
        if (tt < tail_n) {
            const uint tok = 4u * full + tt;
            global const uchar *p = history + (size_t)tok * 520ul;
            const uchar8 chunk = vload8(lane, p + ((sg < 4u) ? k_off : v_off));
            if (sg < 4u) {
                vstore8(chunk, lane, &k_slm[0][tt][0]);
                if (lane == 0u) {
                    global const float *s = (global const float *)(p + 512u) + kvh;
                    sk_slm[0][tt] = s[0] * 0.0625f;
                    sv_slm[0][tt] = s[2];
                }
            } else {
                vstore8(chunk, lane, &v_slm[0][tt][0]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (!grp_valid[0]) {
            valid = false;
        } else {
            for (uint t = 0u; t < tail_n; ++t) {
                float d = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) d += dot(q[i], pair4(k_slm[0][t][16u * i + lane]));
                const float score = sub_group_reduce_add(d) * sk_slm[0][t];
                const float next = fmax(m, score);
                const float old = exp(m - next);
                const float w = exp(score - next);
                sum = sum * old + w;
                m = next;
                const float svw = sv_slm[0][t] * w;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) acc[i] = acc[i] * old + svw * pair4(v_slm[0][t][16u * i + lane]);
            }
        }
    }

    global float *dst = partial + (((size_t)r * 16ul + h) * splits + sp) * 258ul;
    if (lane == 0u) {
        dst[0] = m;
        dst[1] = valid ? sum : NAN;
    }
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) vstore2(acc[i], i * 16u + lane, dst + 2u);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16,1,1)))
kernel void prefill_pool_decode_reduce(
    global const float *qg,
    global const float *partial,
    global float *out,
    uint rows,
    uint splits
) {
    const uint h = get_group_id(0);
    const uint r = get_group_id(1);
    const uint lane = get_sub_group_local_id();
    if (r >= rows || h >= 2u * POOL_QH) return;

    qg += (size_t)(2u * POOL_QH * r + h) * 512ul;
    out += (size_t)(2u * POOL_QH * r + h) * 256ul;
    global const float *base = partial + ((size_t)r * (2ul * POOL_QH) + h) * splits * 258ul;

    float2 acc[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) acc[i] = (float2)0;
    float m = -INFINITY, sum = 0.0f;

    for (uint sp = 0u; sp < splits; ++sp) {
        global const float *src = base + (size_t)sp * 258ul;
        const float mp = src[0];
        const float sp_sum = src[1];
        if (isnan(sp_sum)) { sum = NAN; break; }
        if (sp_sum == 0.0f) continue;
        const float next = fmax(m, mp);
        const float old = (sum == 0.0f) ? 0.0f : exp(m - next);
        const float cur = exp(mp - next);
        sum = sum * old + sp_sum * cur;
        m = next;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const float2 a = vload2(i * 16u + lane, src + 2u);
            acc[i] = acc[i] * old + a * cur;
        }
    }

    fwht256_acc_qsa(acc, lane);
    sum *= 16.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const float2 gate = vload2(16u * i + lane, qg + 256u);
        vstore2((acc[i] / sum) / (1.0f + exp(-gate)), 16u * i + lane, out);
    }
}

// P1 Wave 2b-0ULP (Neon): 4-SG paralleler Split-Reduce entlang D=256 (0 SLM, 0 Barriere, 0 ULP!).
// Jede SG besitzt 2 der 8 float2-Ausgaben (i = sg*2, sg*2+1) und reduziert splits exakt sequenziell 0..splits.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64,1,1)))
kernel void prefill_pool_decode_reduce_fast(
    global const float *qg,
    global const float *partial,
    global float *out,
    uint rows,
    uint splits
) {
    const uint h = get_group_id(0);
    const uint r = get_group_id(1);
    const uint tid = get_local_id(0);
    const uint sg = tid >> 4u;
    const uint lane = tid & 15u;
    if (r >= rows || h >= 16u) return;

    qg += (size_t)(16u * r + h) * 512ul;
    out += (size_t)(16u * r + h) * 256ul;
    global const float *base = partial + ((size_t)r * 16ul + h) * splits * 258ul;

    const uint i0 = sg * 2u;
    const uint i1 = i0 + 1u;
    float2 acc0 = (float2)0;
    float2 acc1 = (float2)0;
    float m = -INFINITY, sum = 0.0f;

    for (uint sp = 0u; sp < splits; ++sp) {
        global const float *src = base + (size_t)sp * 258ul;
        const float mp = src[0];
        const float sp_sum = src[1];
        if (isnan(sp_sum)) { sum = NAN; break; }
        if (sp_sum == 0.0f) continue;
        const float next = fmax(m, mp);
        const float old = (sum == 0.0f) ? 0.0f : exp(m - next);
        const float cur = exp(mp - next);
        sum = sum * old + sp_sum * cur;
        m = next;
        const float2 a0 = vload2(i0 * 16u + lane, src + 2u);
        const float2 a1 = vload2(i1 * 16u + lane, src + 2u);
        acc0 = acc0 * old + a0 * cur;
        acc1 = acc1 * old + a1 * cur;
    }

    // Stages 0..4 within each float2 + across 16 lanes of this subgroup
    {
        float a = acc0.x, b = acc0.y; acc0.x = a + b; acc0.y = a - b;
        a = acc1.x; b = acc1.y; acc1.x = a + b; acc1.y = a - b;
        #pragma unroll
        for (uint bit = 1u; bit <= 8u; bit <<= 1u) {
            bool hi = (lane & bit) != 0u;
            float y0x = intel_sub_group_shuffle_xor(acc0.x, bit);
            float y0y = intel_sub_group_shuffle_xor(acc0.y, bit);
            float y1x = intel_sub_group_shuffle_xor(acc1.x, bit);
            float y1y = intel_sub_group_shuffle_xor(acc1.y, bit);
            acc0.x = hi ? (y0x - acc0.x) : (acc0.x + y0x);
            acc0.y = hi ? (y0y - acc0.y) : (acc0.y + y0y);
            acc1.x = hi ? (y1x - acc1.x) : (acc1.x + y1x);
            acc1.y = hi ? (y1y - acc1.y) : (acc1.y + y1y);
        }
        // Stage 5 (stride 32): between acc0 (i0) and acc1 (i1)
        float2 t0 = acc0 + acc1, t1 = acc0 - acc1;
        acc0 = t0; acc1 = t1;
    }
    __local float2 sm_vh[8][16];
    sm_vh[i0][lane] = acc0;
    sm_vh[i1][lane] = acc1;
    barrier(CLK_LOCAL_MEM_FENCE);
    // Stage 6 (stride 64: xor 2 in i) & Stage 7 (stride 128: xor 4 in i)
    {
        float2 p0 = sm_vh[i0 ^ 2u][lane];
        float2 p1 = sm_vh[i1 ^ 2u][lane];
        bool hi6 = (sg & 1u) != 0u;
        acc0 = hi6 ? (p0 - acc0) : (acc0 + p0);
        acc1 = hi6 ? (p1 - acc1) : (acc1 + p1);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    sm_vh[i0][lane] = acc0;
    sm_vh[i1][lane] = acc1;
    barrier(CLK_LOCAL_MEM_FENCE);
    {
        float2 p0 = sm_vh[i0 ^ 4u][lane];
        float2 p1 = sm_vh[i1 ^ 4u][lane];
        bool hi7 = (sg & 2u) != 0u;
        acc0 = hi7 ? (p0 - acc0) : (acc0 + p0);
        acc1 = hi7 ? (p1 - acc1) : (acc1 + p1);
    }
    sum *= 16.0f;
    const float2 gate0 = vload2(16u * i0 + lane, qg + 256u);
    const float2 gate1 = vload2(16u * i1 + lane, qg + 256u);
    vstore2((acc0 / sum) / (1.0f + exp(-gate0)), 16u * i0 + lane, out);
    vstore2((acc1 / sum) / (1.0f + exp(-gate1)), 16u * i1 + lane, out);
}

// Befund 13: ungenutzte Kernel prefill_pool_dpas / prefill_pool_dpas_dense entfernt.
// Neon-2 (Codex #244): 1-SG16 Zero-Barrier Gruppenvereinigung für beide KV-Köpfe (kvh=0 & kvh=1):
//   - 16 Lanes = 16 benachbarte Query-Zeilen; sub_group_reduce_min + sub_group_reduce_or in 1 Takt!
//   - 0 SLM, 0 Barrieren; schreibt union_entries[r_block, u] = (g_min << 16) | mask16,
//     union_len[r_block] und row_valid[r] (inkl. exakter counts- & Monotonie-Prüfung).
//   - Grid: [ceil(rows/16), 1, 1], Local: [16, 1, 1].
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16,1,1)))
kernel void prefill_qsa_union_mrq(
    global const uint *groups,
    global const uint *counts,
    global uint *union_entries,
    global uint *union_len,
    global uchar *row_valid,
    uint rows,
    uint first
) {
    const uint r_block = get_group_id(0);
    const uint lane = get_sub_group_local_id();
    const uint r = r_block * 16u + lane;
    const bool in_bounds = (r < rows);

    const uint pos = in_bounds ? (first + r + 1u) : 0u;
    const uint full = pos >> 2u;
    const uint selected = (full < 512u) ? full : 512u;
    bool valid_r = in_bounds && (counts[r] == selected);

    global const uint *g_row = in_bounds ? (groups + (size_t)r * 512ul) : 0;
    uint cur = 0u;
    uint prev_g = 0u;
    uint my_g = 0xffffffffu;
    if (valid_r && cur < selected) {
        const uint g0 = g_row[0];
        if (g0 < full) {
            my_g = g0;
        } else {
            valid_r = false;
        }
    }

    global uint *dst = union_entries + (size_t)r_block * 8192ul;
    uint n_out = 0u;
    while (true) {
        const uint g_min = sub_group_reduce_min(my_g);
        if (g_min == 0xffffffffu) break;
        const uint hit = (my_g == g_min) ? (1u << lane) : 0u;
        const uint mask16 = sub_group_reduce_add(hit);
        if (lane == 0u) dst[n_out] = (g_min << 16u) | mask16;
        ++n_out;
        if (my_g == g_min) {
            prev_g = my_g;
            ++cur;
            if (cur < selected) {
                const uint gn = g_row[cur];
                if (gn < full && gn > prev_g) {
                    my_g = gn;
                } else {
                    valid_r = false;
                    my_g = 0xffffffffu;
                }
            } else {
                my_g = 0xffffffffu;
            }
        }
    }
    if (lane == 0u) union_len[r_block] = n_out;
    if (in_bounds) row_valid[r] = valid_r ? (uchar)1u : (uchar)0u;
}

// Neon: 4Q-Union (XeStrata flash_attn.hpp:164 Mittelweg zwischen 1Q und 16Q-MRQ).
// 1 Subgroup (16 Lanes) berechnet 4 unabhaengige 4Q-Unions parallel (sub = lane >> 2, in_sub = lane & 3).
// Alle shuffles laufen konvergiert ueber sub_group_any(my_g != 0xffffffffu).
// Ausgabe: union_entries[q4_block * 2048 + k] = (g_min << 4u) | mask4 (max 2048 Eintraege/4Q-Block).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
kernel void prefill_qsa_union_4q(
    global const uint *groups,
    global const uint *counts,
    global uint *union_entries,
    global uint *union_len,
    global uchar *row_valid,
    uint rows,
    uint first
) {
    const uint r_block = get_group_id(0);
    const uint lane = get_sub_group_local_id();
    const uint sub = lane >> 2u;
    const uint in_sub = lane & 3u;
    const uint q4_block = r_block * 4u + sub;
    const uint r = r_block * 16u + lane;
    const bool in_bounds = (r < rows);

    const uint pos = in_bounds ? (first + r + 1u) : 0u;
    const uint full = pos >> 2u;
    const uint selected = (full < 512u) ? full : 512u;
    bool valid_r = in_bounds && (counts[r] == selected);

    global const uint *g_row = in_bounds ? (groups + (size_t)r * 512ul) : 0;
    uint cur = 0u;
    uint prev_g = 0u;
    uint my_g = 0xffffffffu;
    if (valid_r && cur < selected) {
        const uint g0 = g_row[0];
        if (g0 < full) {
            my_g = g0;
        } else {
            valid_r = false;
        }
    }

    global uint *dst = union_entries + (size_t)q4_block * 2048ul;
    uint n_out = 0u;
    while (sub_group_any(my_g != 0xffffffffu)) {
        uint g_min = my_g;
        g_min = min(g_min, intel_sub_group_shuffle_xor(g_min, 1u));
        g_min = min(g_min, intel_sub_group_shuffle_xor(g_min, 2u));
        uint m = (g_min != 0xffffffffu && my_g == g_min) ? (1u << in_sub) : 0u;
        m |= intel_sub_group_shuffle_xor(m, 1u);
        m |= intel_sub_group_shuffle_xor(m, 2u);
        if (g_min != 0xffffffffu) {
            if (in_sub == 0u) dst[n_out] = (g_min << 4u) | m;
            ++n_out;
            if (my_g == g_min) {
                prev_g = my_g;
                ++cur;
                if (cur < selected) {
                    const uint gn = g_row[cur];
                    if (gn < full && gn > prev_g) {
                        my_g = gn;
                    } else {
                        valid_r = false;
                        my_g = 0xffffffffu;
                    }
                } else {
                    my_g = 0xffffffffu;
                }
            }
        }
    }
    if (in_sub == 0u && q4_block * 4u < rows) union_len[q4_block] = n_out;
    if (in_bounds) row_valid[r] = valid_r ? (uchar)1u : (uchar)0u;
}
#else
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16,1,1)))
kernel void prefill_qsa(global const float *qg,global const uchar *history,
                         global float *out,uint rows,uint stride){
    uint r=get_group_id(1),h=get_group_id(0),lane=get_local_id(0);
    if(r>=rows)return;
    qg+=(16*r+h)*512;
    out+=(16*r+h)*256;
    history+=stride*r;
    uint count=*(__global const uint*)history;
    float2 q[8], acc[8];
    #pragma unroll
    for(uint i=0;i<8;i++){
        q[i]=vload2(i*16+lane,qg);
        acc[i]=(float2)0;
    }
    float m=-INFINITY, sum=0;
    for(uint t=0;t<count && t<(stride-4)/520;t++){
        __global const uchar *p=history+4+t*520;
        __global const half *s=(__global const half*)(p+512)+h/8;
        p+=128*(h/8)+lane;
        float d=0;
        #pragma unroll
        for(uint i=0;i<8;i++) d+=dot(q[i],pair4(p[16*i]));
        float score=sub_group_reduce_add(d)*(vload_half(0,s)*0.0625f);
        float next=fmax(m,score),old=exp(m-next),w=exp(score-next);
        sum=sum*old+w;
        m=next;
        #pragma unroll
        for(uint i=0;i<8;i++) acc[i]=acc[i]*old+(vload_half(2,s)*w)*pair4(p[256+16*i]);
    }
    fwht256_acc_qsa(acc, lane);
    sum *= 16.0f;
    #pragma unroll
    for(uint i=0;i<8;i++){
        float2 gate=vload2(16*i+lane,qg+256);
        vstore2((acc[i]/sum)/(1.f+exp(-gate)),16*i+lane,out);
    }
}
#endif
