// One SIMD16 subgroup per query. The radix threshold is the 512th largest
// finite FP32 score. Scan in absolute ID order to break ties and emit sorted IDs.
// Neon-2: 5-Pass 8-Bit Radix (4x 256-bin SLM histogram + 1x emit) instead of 34 passes -> ~6x less DRAM traffic!
#ifndef HOST_CHECK
#define WIDTH 16u
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16,1,1)))
#endif
__kernel void index_topk(__global const float *scores, __global uint *ids,
                         __global uint *counts, uint first, uint stride) {
    const uint row = get_group_id(0), lane = get_local_id(0);
    const uint n = (first + row + 1) / 4;
    ids += (size_t)row * 512ul;
    if (n <= 512) {
        for (uint i = lane; i < n; i += WIDTH) ids[i] = i;
        if (!lane) counts[row] = n;
        return;
    }
    if (n > stride) {
        if (!lane) counts[row] = 0xffffffffu;
        return;
    }
    scores += (size_t)row * (size_t)stride;
#ifdef HOST_CHECK
    uint threshold = 0, bad = 0;
    for (uint bit = 0x80000000u; bit; bit >>= 1) {
        const uint candidate = threshold | bit;
        uint above = 0;
        for (uint i = lane; i < n; i += WIDTH) {
            const float v = scores[i];
            if (bit == 0x80000000u) bad |= !isfinite(v);
            const uint bits = v == 0.0f ? 0u : as_uint(v);
            const uint key = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
            above += key >= candidate;
        }
        if (sub_group_reduce_add(above) >= 512) threshold = candidate;
    }
    if (sub_group_reduce_add(bad)) {
        if (!lane) counts[row] = 0xffffffffu;
        return;
    }
    const float cutoff = as_float(threshold ^ ((threshold >> 31) ? 0x80000000u : 0xffffffffu));
    uint higher = 0;
    for (uint i = lane; i < n; i += WIDTH) higher += scores[i] > cutoff;
    const uint ties = 512 - sub_group_reduce_add(higher);
#else
    __local uint hist[256];
    uint threshold = 0u;
    uint need = 512u;
    uint bad = 0u;
    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint shift = 24u - pass * 8u;
        const uint mask = (pass == 0u) ? 0u : (0xffffffffu << (shift + 8u));
        #pragma unroll
        for (uint b = 0u; b < 256u; b += 16u) hist[b + lane] = 0u;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint i = lane; i < n; i += WIDTH) {
            const float v = scores[i];
            if (pass == 0u) bad |= !isfinite(v);
            const uint bits = (v == 0.0f) ? 0u : as_uint(v);
            const uint key = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
            if ((key & mask) == threshold) {
                atomic_inc(&hist[(key >> shift) & 0xffu]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (pass == 0u && sub_group_reduce_add(bad)) {
            if (!lane) counts[row] = 0xffffffffu;
            return;
        }
        uint chosen = 0u;
        uint running = 0u;
        for (int hi = 240; hi >= 0; hi -= 16) {
            const uint bin = (uint)hi + (15u - lane);
            const uint c = hist[bin];
            const uint block_sum = sub_group_reduce_add(c);
            if (running + block_sum >= need) {
                const uint incl = running + sub_group_scan_inclusive_add(c);
                const uint hit = (incl >= need) ? lane : 16u;
                const uint win_lane = sub_group_reduce_min(hit);
                chosen = (uint)hi + (15u - win_lane);
                const uint excl = running + sub_group_scan_exclusive_add(c);
                const uint gt_count = sub_group_broadcast(excl, win_lane);
                need -= gt_count;
                break;
            }
            running += block_sum;
        }
        threshold |= (chosen << shift);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float cutoff = as_float(threshold ^ ((threshold >> 31) ? 0x80000000u : 0xffffffffu));
    const uint ties = need;
#endif
    uint seen = 0, written = 0;
    for (uint base = 0; base < n; base += WIDTH) {
        const uint i = base + lane;
        const float v = i < n ? scores[i] : -INFINITY;
        const uint equal = v == cutoff;
        const uint rank = seen + sub_group_scan_exclusive_add(equal);
        const uint take = v > cutoff || (equal && rank < ties);
        const uint dst = written + sub_group_scan_exclusive_add(take);
        if (take && dst < 512) ids[dst] = i;
        seen += sub_group_reduce_add(equal);
        written += sub_group_reduce_add(take);
    }
    if (!lane) counts[row] = written == 512 ? written : 0xffffffffu;
}

#ifndef HOST_CHECK
inline uint topk_ordered_key(float v) {
    const uint bits = (v == 0.0f) ? 0u : as_uint(v);
    return bits ^ ((bits >> 31u) ? 0xffffffffu : 0x80000000u);
}

// ============================================================================
// Neon: Exakter paralleler 256-Thread (16 SG16) Top-512-Kernel (1 WG/Zeile).
// - 16 private Subgruppen-Histogramme (16 KB SLM) -> 0 Cross-SG-Atomic-Konflikte
// - Früher Abbruch sobald hist[chosen] == need (100% bit-exakt über uint-Key!)
// - 16-fach paralleler Emit in exakter aufsteigender ID-Reihenfolge & Tie-Break
// Grid: [rows, 1, 1], Local: [256, 1, 1]. 0 Scratch-Puffer, Drop-In zu index_topk!
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
// redo = 1: nur Zeilen, in deren `counts` 0xfffffffe steht (Rückweg von esimd_index.cpp).
__kernel void index_topk_wg256(__global const float *scores, __global uint *ids,
                               __global uint *counts, uint first, uint stride, uint redo) {
    const uint row = get_group_id(0);
    if (redo) {
        const bool done = counts[row] != 0xfffffffeu;
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE); // erst lesen alle, dann überschreibt einer counts[row]
        if (done) return;
    }
    const uint tid = get_local_id(0);
    const uint sg = tid >> 4u;
    const uint lane = tid & 15u;
    const uint n = (first + row + 1u) / 4u;
    ids += (size_t)row * 512ul;

    if (n <= 512u) {
        for (uint i = tid; i < n; i += 256u) ids[i] = i;
        if (tid == 0u) counts[row] = n;
        return;
    }
    if (n > stride) {
        if (tid == 0u) counts[row] = 0xffffffffu;
        return;
    }
    scores += (size_t)row * (size_t)stride;

    __local uint hist[16][256];
    __local uint sg_buf[16];
    __local uint sg_gt[16];
    __local uint sg_eq[16];
    __local uint sg_dst[16];
    __local uint sg_rem[16];
    __local uint l_thresh;
    __local uint l_need;
    __local uint l_bad;
    __local uint l_early;
    __local uint l_total;

    if (tid == 0u) {
        l_thresh = 0u;
        l_need = 512u;
        l_bad = 0u;
        l_early = 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint n4 = n & ~3u;
    for (uint pass = 0u; pass < 4u; ++pass) {
        if (l_early) break;
        const uint shift = 24u - pass * 8u;
        const uint mask = (pass == 0u) ? 0u : (0xffffffffu << (shift + 8u));
        const uint thresh = l_thresh;

        #pragma unroll
        for (uint b = 0u; b < 256u; b += 16u) hist[sg][b + lane] = 0u;
        // Kein Barrier nötig vor eigener SG-Nutzung!
        uint bad = 0u;
        for (uint i = tid * 4u; i < n4; i += 1024u) {
            const float4 v4 = vload4(0, scores + i);
            if (pass == 0u) {
                bad |= (!isfinite(v4.x)) | (!isfinite(v4.y)) | (!isfinite(v4.z)) | (!isfinite(v4.w));
            }
            const uint k0 = topk_ordered_key(v4.x);
            const uint k1 = topk_ordered_key(v4.y);
            const uint k2 = topk_ordered_key(v4.z);
            const uint k3 = topk_ordered_key(v4.w);
            if ((k0 & mask) == thresh) atomic_inc(&hist[sg][(k0 >> shift) & 0xffu]);
            if ((k1 & mask) == thresh) atomic_inc(&hist[sg][(k1 >> shift) & 0xffu]);
            if ((k2 & mask) == thresh) atomic_inc(&hist[sg][(k2 >> shift) & 0xffu]);
            if ((k3 & mask) == thresh) atomic_inc(&hist[sg][(k3 >> shift) & 0xffu]);
        }
        if (n4 + tid < n) {
            const float v = scores[n4 + tid];
            if (pass == 0u) bad |= !isfinite(v);
            const uint k = topk_ordered_key(v);
            if ((k & mask) == thresh) atomic_inc(&hist[sg][(k >> shift) & 0xffu]);
        }
        if (pass == 0u) {
            const uint sbad = sub_group_reduce_add(bad);
            if (lane == 0u) sg_buf[sg] = sbad;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (pass == 0u) {
            if (sg == 0u) {
                const uint tot_bad = sub_group_reduce_add(sg_buf[lane]);
                if (lane == 0u) l_bad = tot_bad;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (l_bad) {
                if (tid == 0u) counts[row] = 0xffffffffu;
                return;
            }
        }

        // Reduziere 16 Subgruppen-Histogramme in hist[0][tid] (256 Threads, 0 Atomics!)
        uint sum = 0u;
        #pragma unroll
        for (uint s = 0u; s < 16u; ++s) sum += hist[s][tid];
        hist[0][tid] = sum;
        barrier(CLK_LOCAL_MEM_FENCE);

        // Subgruppe 0 findet chosen bin + need
        if (sg == 0u) {
            uint need = l_need;
            uint chosen = 0u;
            uint chosen_cnt = 0u;
            uint running = 0u;
            for (int hi = 240; hi >= 0; hi -= 16) {
                const uint bin = (uint)hi + (15u - lane);
                const uint c = hist[0][bin];
                const uint block_sum = sub_group_reduce_add(c);
                if (running + block_sum >= need) {
                    const uint incl = running + sub_group_scan_inclusive_add(c);
                    const uint hit = (incl >= need) ? lane : 16u;
                    const uint win_lane = sub_group_reduce_min(hit);
                    chosen = (uint)hi + (15u - win_lane);
                    chosen_cnt = sub_group_broadcast(c, win_lane);
                    const uint excl = running + sub_group_scan_exclusive_add(c);
                    const uint gt_count = sub_group_broadcast(excl, win_lane);
                    need -= gt_count;
                    break;
                }
                running += block_sum;
            }
            if (lane == 0u) {
                l_thresh = thresh | (chosen << shift);
                l_need = need;
                if (chosen_cnt == need) l_early = 1u;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint threshold = l_thresh;
    const uint early = l_early;

    // 16-fach paralleler Emit in exakter aufsteigender ID-Reihenfolge:
    // Jede Subgruppe besitzt einen zusammenhängenden Abschnitt [s_lo, s_hi).
    const uint chunk = (((n + 15u) >> 4u) + 15u) & ~15u;
    const uint s_lo = min(sg * chunk, n);
    const uint s_hi = min(s_lo + chunk, n);

    uint my_gt = 0u;
    uint my_eq = 0u;
    for (uint i = s_lo + lane; i < s_hi; i += 16u) {
        const uint k = topk_ordered_key(scores[i]);
        if (early) {
            my_gt += (k >= threshold);
        } else {
            my_gt += (k > threshold);
            my_eq += (k == threshold);
        }
    }
    const uint r_gt = sub_group_reduce_add(my_gt);
    const uint r_eq = sub_group_reduce_add(my_eq);
    if (lane == 0u) {
        sg_gt[sg] = r_gt;
        sg_eq[sg] = r_eq;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0u) {
        const uint g = sg_gt[lane];
        const uint e = sg_eq[lane];
        const uint ex_g = sub_group_scan_exclusive_add(g);
        const uint tot_g = sub_group_reduce_add(g);
        const uint ex_e = sub_group_scan_exclusive_add(e);
        const uint tot_e = sub_group_reduce_add(e);
        const uint ties = (tot_g < 512u) ? (512u - tot_g) : 0u;
        const uint ties_before = min(ex_e, ties);
        sg_dst[lane] = ex_g + ties_before;
        sg_rem[lane] = (ties > ex_e) ? (ties - ex_e) : 0u;
        if (lane == 0u) l_total = tot_g + min(tot_e, ties);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint rem_ties = sg_rem[sg];
    if (sg_gt[sg] > 0u || (sg_eq[sg] > 0u && rem_ties > 0u)) {
        uint seen = 0u;
        uint written = sg_dst[sg];
        for (uint base = s_lo; base < s_hi; base += 16u) {
            const uint i = base + lane;
            const uint valid = (i < s_hi);
            const uint k = valid ? topk_ordered_key(scores[i]) : 0u;
            uint take;
            if (early) {
                take = valid && (k >= threshold);
            } else {
                const uint is_eq = valid && (k == threshold);
                const uint rank = seen + sub_group_scan_exclusive_add(is_eq);
                take = valid && ((k > threshold) || (is_eq && rank < rem_ties));
                seen += sub_group_reduce_add(is_eq);
            }
            const uint dst = written + sub_group_scan_exclusive_add(take);
            if (take && dst < 512u) ids[dst] = i;
            written += sub_group_reduce_add(take);
        }
    }
    if (tid == 0u) counts[row] = (l_total == 512u) ? 512u : 0xffffffffu;
}

// ============================================================================
// Neon: Multi-WG Exakter Paralleler Top-512 (für Langkontext-Decode 32K–256K!).
// Nutzt P Workgroups (z. B. P = 16 oder 32) à 256 Threads pro Zeile -> volle
// B70-Auslastung über alle 24 Xe-Kerne auch bei rows = 1!
// Scratch-Layout pro Zeile (stride = 384 uints = 1536 B/Zeile):
//   [0..255]   : globales 256-Bin-Histogramm
//   [256..259] : state: [0]=thresh, [1]=need, [2]=bad, [3]=early
//   [260..323] : wg_gt[0..63]
//   [324..387] : wg_eq[0..63]  (total 388 -> aufgerundet 512 uints = 2 KB/Zeile!)
// ============================================================================
#define TOPK_MW_STRIDE 512u
#define TOPK_MW_STATE  256u
#define TOPK_MW_GT     260u
#define TOPK_MW_EQ     324u

// Init: Grid [rows, 1, 1], Local [256, 1, 1]
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void index_topk_mw_init(__global uint *scratch, uint rows) {
    const uint row = get_group_id(0);
    const uint tid = get_local_id(0);
    if (row >= rows) return;
    __global uint *s = scratch + (size_t)row * TOPK_MW_STRIDE;
    s[tid] = 0u;
    if (tid == 0u) {
        s[TOPK_MW_STATE + 0u] = 0u;
        s[TOPK_MW_STATE + 1u] = 512u;
        s[TOPK_MW_STATE + 2u] = 0u;
        s[TOPK_MW_STATE + 3u] = 0u;
    }
}

// Radix-Pass (pass = 0..3): Grid [P, rows, 1], Local [256, 1, 1]
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void index_topk_mw_pass(__global const float *scores, __global uint *scratch,
                                 uint first, uint stride, uint pass, uint parts) {
    const uint p = get_group_id(0);
    const uint row = get_group_id(1);
    const uint tid = get_local_id(0);
    const uint sg = tid >> 4u;
    const uint lane = tid & 15u;
    const uint n = (first + row + 1u) / 4u;
    if (n <= 512u || n > stride) return;

    __global uint *s = scratch + (size_t)row * TOPK_MW_STRIDE;
    if (pass > 0u && (s[TOPK_MW_STATE + 2u] || s[TOPK_MW_STATE + 3u])) return;

    scores += (size_t)row * (size_t)stride;
    const uint chunk = (((n + parts - 1u) / parts) + 15u) & ~15u;
    const uint lo = min(p * chunk, n);
    const uint hi = min(lo + chunk, n);
    if (lo >= hi) return;

    __local uint hist[16][256];
    #pragma unroll
    for (uint b = 0u; b < 256u; b += 16u) hist[sg][b + lane] = 0u;

    const uint shift = 24u - pass * 8u;
    const uint mask = (pass == 0u) ? 0u : (0xffffffffu << (shift + 8u));
    const uint thresh = (pass == 0u) ? 0u : s[TOPK_MW_STATE + 0u];
    uint bad = 0u;

    const uint hi4 = lo + ((hi - lo) & ~3u);
    for (uint i = lo + tid * 4u; i < hi4; i += 1024u) {
        const float4 v4 = vload4(0, scores + i);
        if (pass == 0u) {
            bad |= (!isfinite(v4.x)) | (!isfinite(v4.y)) | (!isfinite(v4.z)) | (!isfinite(v4.w));
        }
        const uint k0 = topk_ordered_key(v4.x);
        const uint k1 = topk_ordered_key(v4.y);
        const uint k2 = topk_ordered_key(v4.z);
        const uint k3 = topk_ordered_key(v4.w);
        if ((k0 & mask) == thresh) atomic_inc(&hist[sg][(k0 >> shift) & 0xffu]);
        if ((k1 & mask) == thresh) atomic_inc(&hist[sg][(k1 >> shift) & 0xffu]);
        if ((k2 & mask) == thresh) atomic_inc(&hist[sg][(k2 >> shift) & 0xffu]);
        if ((k3 & mask) == thresh) atomic_inc(&hist[sg][(k3 >> shift) & 0xffu]);
    }
    if (hi4 + tid < hi) {
        const float v = scores[hi4 + tid];
        if (pass == 0u) bad |= !isfinite(v);
        const uint k = topk_ordered_key(v);
        if ((k & mask) == thresh) atomic_inc(&hist[sg][(k >> shift) & 0xffu]);
    }
    if (pass == 0u && sub_group_reduce_add(bad) && lane == 0u) {
        atomic_or(&s[TOPK_MW_STATE + 2u], 1u);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint sum = 0u;
    #pragma unroll
    for (uint q = 0u; q < 16u; ++q) sum += hist[q][tid];
    if (sum > 0u) atomic_add(&s[tid], sum);
}

// Reduktion nach jedem Pass: findet bin, aktualisiert state und nullt hist[0..255] für den nächsten Pass!
// Grid [rows, 1, 1], Local [256, 1, 1]
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void index_topk_mw_reduce(__global uint *scratch, uint pass) {
    const uint row = get_group_id(0);
    const uint tid = get_local_id(0);
    const uint sg = tid >> 4u;
    const uint lane = tid & 15u;
    __global uint *s = scratch + (size_t)row * TOPK_MW_STRIDE;

    __local uint h[256];
    h[tid] = s[tid];
    s[tid] = 0u; // sofort für nächsten Pass nullen!
    barrier(CLK_LOCAL_MEM_FENCE);

    if (s[TOPK_MW_STATE + 2u] || s[TOPK_MW_STATE + 3u]) return;

    if (sg == 0u) {
        const uint shift = 24u - pass * 8u;
        const uint thresh = s[TOPK_MW_STATE + 0u];
        uint need = s[TOPK_MW_STATE + 1u];
        uint chosen = 0u;
        uint chosen_cnt = 0u;
        uint running = 0u;
        for (int hi = 240; hi >= 0; hi -= 16) {
            const uint bin = (uint)hi + (15u - lane);
            const uint c = h[bin];
            const uint block_sum = sub_group_reduce_add(c);
            if (running + block_sum >= need) {
                const uint incl = running + sub_group_scan_inclusive_add(c);
                const uint hit = (incl >= need) ? lane : 16u;
                const uint win_lane = sub_group_reduce_min(hit);
                chosen = (uint)hi + (15u - win_lane);
                chosen_cnt = sub_group_broadcast(c, win_lane);
                const uint excl = running + sub_group_scan_exclusive_add(c);
                const uint gt_count = sub_group_broadcast(excl, win_lane);
                need -= gt_count;
                break;
            }
            running += block_sum;
        }
        if (lane == 0u) {
            s[TOPK_MW_STATE + 0u] = thresh | (chosen << shift);
            s[TOPK_MW_STATE + 1u] = need;
            if (chosen_cnt == need) s[TOPK_MW_STATE + 3u] = 1u;
        }
    }
}

// Paralleles Zählen pro Partition für geordneten Multi-WG-Emit:
// Grid [P, rows, 1], Local [256, 1, 1]
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void index_topk_mw_count(__global const float *scores, __global uint *scratch,
                                  uint first, uint stride, uint parts) {
    const uint p = get_group_id(0);
    const uint row = get_group_id(1);
    const uint tid = get_local_id(0);
    const uint sg = tid >> 4u;
    const uint lane = tid & 15u;
    const uint n = (first + row + 1u) / 4u;
    __global uint *s = scratch + (size_t)row * TOPK_MW_STRIDE;
    if (n <= 512u || n > stride || s[TOPK_MW_STATE + 2u]) return;

    scores += (size_t)row * (size_t)stride;
    const uint chunk = (((n + parts - 1u) / parts) + 15u) & ~15u;
    const uint lo = min(p * chunk, n);
    const uint hi = min(lo + chunk, n);
    const uint thresh = s[TOPK_MW_STATE + 0u];
    const uint early = s[TOPK_MW_STATE + 3u];

    uint gt = 0u, eq = 0u;
    for (uint i = lo + tid; i < hi; i += 256u) {
        const uint k = topk_ordered_key(scores[i]);
        if (early) {
            gt += (k >= thresh);
        } else {
            gt += (k > thresh);
            eq += (k == thresh);
        }
    }
    __local uint l_gt[16];
    __local uint l_eq[16];
    const uint r_gt = sub_group_reduce_add(gt);
    const uint r_eq = sub_group_reduce_add(eq);
    if (lane == 0u) {
        l_gt[sg] = r_gt;
        l_eq[sg] = r_eq;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0u) {
        const uint tot_gt = sub_group_reduce_add(l_gt[lane]);
        const uint tot_eq = sub_group_reduce_add(l_eq[lane]);
        if (lane == 0u) {
            s[TOPK_MW_GT + p] = tot_gt;
            s[TOPK_MW_EQ + p] = tot_eq;
        }
    }
}

// Paralleler Emit pro Partition (exakte aufsteigende ID-Reihenfolge & Tie-Break):
// Grid [P, rows, 1], Local [256, 1, 1]
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void index_topk_mw_emit(__global const float *scores, __global uint *scratch,
                                 __global uint *ids, __global uint *counts,
                                 uint first, uint stride, uint parts) {
    const uint p = get_group_id(0);
    const uint row = get_group_id(1);
    const uint tid = get_local_id(0);
    const uint sg = tid >> 4u;
    const uint lane = tid & 15u;
    const uint n = (first + row + 1u) / 4u;
    ids += (size_t)row * 512ul;
    __global uint *s = scratch + (size_t)row * TOPK_MW_STRIDE;

    if (n <= 512u) {
        if (p == 0u) {
            for (uint i = tid; i < n; i += 256u) ids[i] = i;
            if (tid == 0u) counts[row] = n;
        }
        return;
    }
    if (n > stride || s[TOPK_MW_STATE + 2u]) {
        if (p == 0u && tid == 0u) counts[row] = 0xffffffffu;
        return;
    }

    // Berechne Prefix-Summen über parts (<= 64) direkt in SG 0 (nur 4×16 = 64 Reads aus L2!)
    __local uint l_part_dst;
    __local uint l_part_rem;
    __local uint l_part_has;
    if (sg == 0u) {
        uint ex_g = 0u, ex_e = 0u, tot_g = 0u, tot_e = 0u;
        uint my_g = 0u, my_e = 0u;
        for (uint b = 0u; b < parts; b += 16u) {
            const uint idx = b + lane;
            const uint g = (idx < parts) ? s[TOPK_MW_GT + idx] : 0u;
            const uint e = (idx < parts) ? s[TOPK_MW_EQ + idx] : 0u;
            const uint pre_g = tot_g + sub_group_scan_exclusive_add(g);
            const uint pre_e = tot_e + sub_group_scan_exclusive_add(e);
            if (idx == p) {
                ex_g = pre_g;
                ex_e = pre_e;
                my_g = g;
                my_e = e;
            }
            tot_g += sub_group_reduce_add(g);
            tot_e += sub_group_reduce_add(e);
        }
        const uint p_lane = p & 15u;
        ex_g = sub_group_broadcast(ex_g, p_lane);
        ex_e = sub_group_broadcast(ex_e, p_lane);
        my_g = sub_group_broadcast(my_g, p_lane);
        my_e = sub_group_broadcast(my_e, p_lane);
        if (lane == 0u) {
            const uint ties = (tot_g < 512u) ? (512u - tot_g) : 0u;
            const uint ties_before = min(ex_e, ties);
            const uint rem = (ties > ex_e) ? (ties - ex_e) : 0u;
            l_part_dst = ex_g + ties_before;
            l_part_rem = rem;
            l_part_has = (my_g > 0u) || (my_e > 0u && rem > 0u);
            if (p == 0u) {
                const uint tot_all = tot_g + min(tot_e, ties);
                counts[row] = (tot_all == 512u) ? 512u : 0xffffffffu;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!l_part_has) return;

    scores += (size_t)row * (size_t)stride;
    const uint chunk = (((n + parts - 1u) / parts) + 15u) & ~15u;
    const uint lo = min(p * chunk, n);
    const uint hi = min(lo + chunk, n);
    const uint thresh = s[TOPK_MW_STATE + 0u];
    const uint early = s[TOPK_MW_STATE + 3u];

    // 16-fach paralleler Emit innerhalb der Partition [lo, hi):
    const uint sub_chunk = ((((hi - lo) + 15u) >> 4u) + 15u) & ~15u;
    const uint s_lo = min(lo + sg * sub_chunk, hi);
    const uint s_hi = min(s_lo + sub_chunk, hi);

    uint my_gt = 0u, my_eq = 0u;
    for (uint i = s_lo + lane; i < s_hi; i += 16u) {
        const uint k = topk_ordered_key(scores[i]);
        if (early) {
            my_gt += (k >= thresh);
        } else {
            my_gt += (k > thresh);
            my_eq += (k == thresh);
        }
    }
    __local uint sg_gt[16];
    __local uint sg_eq[16];
    __local uint sg_dst[16];
    __local uint sg_rem[16];
    const uint r_gt = sub_group_reduce_add(my_gt);
    const uint r_eq = sub_group_reduce_add(my_eq);
    if (lane == 0u) {
        sg_gt[sg] = r_gt;
        sg_eq[sg] = r_eq;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0u) {
        const uint g = sg_gt[lane];
        const uint e = sg_eq[lane];
        const uint ex_g = sub_group_scan_exclusive_add(g);
        const uint ex_e = sub_group_scan_exclusive_add(e);
        const uint rem_all = l_part_rem;
        const uint tb = min(ex_e, rem_all);
        sg_dst[lane] = l_part_dst + ex_g + tb;
        sg_rem[lane] = (rem_all > ex_e) ? (rem_all - ex_e) : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint rem_ties = sg_rem[sg];
    if (sg_gt[sg] > 0u || (sg_eq[sg] > 0u && rem_ties > 0u)) {
        uint seen = 0u;
        uint written = sg_dst[sg];
        for (uint base = s_lo; base < s_hi; base += 16u) {
            const uint i = base + lane;
            const uint valid = (i < s_hi);
            const uint k = valid ? topk_ordered_key(scores[i]) : 0u;
            uint take;
            if (early) {
                take = valid && (k >= thresh);
            } else {
                const uint is_eq = valid && (k == thresh);
                const uint rank = seen + sub_group_scan_exclusive_add(is_eq);
                take = valid && ((k > thresh) || (is_eq && rank < rem_ties));
                seen += sub_group_reduce_add(is_eq);
            }
            const uint dst = written + sub_group_scan_exclusive_add(take);
            if (take && dst < 512u) ids[dst] = i;
            written += sub_group_reduce_add(take);
        }
    }
}

// ============================================================================
// Neon (Stufe 3b, #533): Batched Multi-Slot Top-512 (je Zeile eigenes `firsts[row]`).
// 0 ULP bitgleich zu `index_topk_wg256` / `index_topk_mw_*` bei `rows = 1`, plus
// Null-Padding `ids[n..512] = 0` für `n <= 512` (ersetzt `ik_groups_all` je Slot).
// `index_topk_mw_init` und `index_topk_mw_reduce` sind unverändert direkt nutzbar.
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void index_topk_wg256_batch(__global const float *scores, __global uint *ids,
                                     __global uint *counts, __global const uint *firsts, uint stride) {
    const uint row = get_group_id(0);
    const uint tid = get_local_id(0);
    const uint sg = tid >> 4u;
    const uint lane = tid & 15u;
    const uint n = (firsts[row] + 1u) / 4u;
    ids += (size_t)row * 512ul;

    if (n <= 512u) {
        for (uint i = tid; i < 512u; i += 256u) ids[i] = (i < n) ? i : 0u;
        if (tid == 0u) counts[row] = n;
        return;
    }
    if (n > stride) {
        if (tid == 0u) counts[row] = 0xffffffffu;
        return;
    }
    scores += (size_t)row * (size_t)stride;

    __local uint hist[16][256];
    __local uint sg_buf[16];
    __local uint sg_gt[16];
    __local uint sg_eq[16];
    __local uint sg_dst[16];
    __local uint sg_rem[16];
    __local uint l_thresh;
    __local uint l_need;
    __local uint l_bad;
    __local uint l_early;
    __local uint l_total;

    if (tid == 0u) {
        l_thresh = 0u;
        l_need = 512u;
        l_bad = 0u;
        l_early = 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint n4 = n & ~3u;
    for (uint pass = 0u; pass < 4u; ++pass) {
        if (l_early) break;
        const uint shift = 24u - pass * 8u;
        const uint mask = (pass == 0u) ? 0u : (0xffffffffu << (shift + 8u));
        const uint thresh = l_thresh;

        #pragma unroll
        for (uint b = 0u; b < 256u; b += 16u) hist[sg][b + lane] = 0u;
        uint bad = 0u;
        for (uint i = tid * 4u; i < n4; i += 1024u) {
            const float4 v4 = vload4(0, scores + i);
            if (pass == 0u) {
                bad |= (!isfinite(v4.x)) | (!isfinite(v4.y)) | (!isfinite(v4.z)) | (!isfinite(v4.w));
            }
            const uint k0 = topk_ordered_key(v4.x);
            const uint k1 = topk_ordered_key(v4.y);
            const uint k2 = topk_ordered_key(v4.z);
            const uint k3 = topk_ordered_key(v4.w);
            if ((k0 & mask) == thresh) atomic_inc(&hist[sg][(k0 >> shift) & 0xffu]);
            if ((k1 & mask) == thresh) atomic_inc(&hist[sg][(k1 >> shift) & 0xffu]);
            if ((k2 & mask) == thresh) atomic_inc(&hist[sg][(k2 >> shift) & 0xffu]);
            if ((k3 & mask) == thresh) atomic_inc(&hist[sg][(k3 >> shift) & 0xffu]);
        }
        if (n4 + tid < n) {
            const float v = scores[n4 + tid];
            if (pass == 0u) bad |= !isfinite(v);
            const uint k = topk_ordered_key(v);
            if ((k & mask) == thresh) atomic_inc(&hist[sg][(k >> shift) & 0xffu]);
        }
        if (pass == 0u) {
            const uint sbad = sub_group_reduce_add(bad);
            if (lane == 0u) sg_buf[sg] = sbad;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (pass == 0u) {
            if (sg == 0u) {
                const uint tot_bad = sub_group_reduce_add(sg_buf[lane]);
                if (lane == 0u) l_bad = tot_bad;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (l_bad) {
                if (tid == 0u) counts[row] = 0xffffffffu;
                return;
            }
        }

        uint sum = 0u;
        #pragma unroll
        for (uint s = 0u; s < 16u; ++s) sum += hist[s][tid];
        hist[0][tid] = sum;
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sg == 0u) {
            uint need = l_need;
            uint chosen = 0u;
            uint chosen_cnt = 0u;
            uint running = 0u;
            for (int hi = 240; hi >= 0; hi -= 16) {
                const uint bin = (uint)hi + (15u - lane);
                const uint c = hist[0][bin];
                const uint block_sum = sub_group_reduce_add(c);
                if (running + block_sum >= need) {
                    const uint incl = running + sub_group_scan_inclusive_add(c);
                    const uint hit = (incl >= need) ? lane : 16u;
                    const uint win_lane = sub_group_reduce_min(hit);
                    chosen = (uint)hi + (15u - win_lane);
                    chosen_cnt = sub_group_broadcast(c, win_lane);
                    const uint excl = running + sub_group_scan_exclusive_add(c);
                    const uint gt_count = sub_group_broadcast(excl, win_lane);
                    need -= gt_count;
                    break;
                }
                running += block_sum;
            }
            if (lane == 0u) {
                l_thresh = thresh | (chosen << shift);
                l_need = need;
                if (chosen_cnt == need) l_early = 1u;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint threshold = l_thresh;
    const uint early = l_early;

    const uint chunk = (((n + 15u) >> 4u) + 15u) & ~15u;
    const uint s_lo = min(sg * chunk, n);
    const uint s_hi = min(s_lo + chunk, n);

    uint my_gt = 0u;
    uint my_eq = 0u;
    for (uint i = s_lo + lane; i < s_hi; i += 16u) {
        const uint k = topk_ordered_key(scores[i]);
        if (early) {
            my_gt += (k >= threshold);
        } else {
            my_gt += (k > threshold);
            my_eq += (k == threshold);
        }
    }
    const uint r_gt = sub_group_reduce_add(my_gt);
    const uint r_eq = sub_group_reduce_add(my_eq);
    if (lane == 0u) {
        sg_gt[sg] = r_gt;
        sg_eq[sg] = r_eq;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0u) {
        const uint g = sg_gt[lane];
        const uint e = sg_eq[lane];
        const uint ex_g = sub_group_scan_exclusive_add(g);
        const uint tot_g = sub_group_reduce_add(g);
        const uint ex_e = sub_group_scan_exclusive_add(e);
        const uint tot_e = sub_group_reduce_add(e);
        const uint ties = (tot_g < 512u) ? (512u - tot_g) : 0u;
        const uint ties_before = min(ex_e, ties);
        sg_dst[lane] = ex_g + ties_before;
        sg_rem[lane] = (ties > ex_e) ? (ties - ex_e) : 0u;
        if (lane == 0u) l_total = tot_g + min(tot_e, ties);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint rem_ties = sg_rem[sg];
    if (sg_gt[sg] > 0u || (sg_eq[sg] > 0u && rem_ties > 0u)) {
        uint seen = 0u;
        uint written = sg_dst[sg];
        for (uint base = s_lo; base < s_hi; base += 16u) {
            const uint i = base + lane;
            const uint valid = (i < s_hi);
            const uint k = valid ? topk_ordered_key(scores[i]) : 0u;
            uint take;
            if (early) {
                take = valid && (k >= threshold);
            } else {
                const uint is_eq = valid && (k == threshold);
                const uint rank = seen + sub_group_scan_exclusive_add(is_eq);
                take = valid && ((k > threshold) || (is_eq && rank < rem_ties));
                seen += sub_group_reduce_add(is_eq);
            }
            const uint dst = written + sub_group_scan_exclusive_add(take);
            if (take && dst < 512u) ids[dst] = i;
            written += sub_group_reduce_add(take);
        }
    }
    if (tid == 0u) counts[row] = (l_total == 512u) ? 512u : 0xffffffffu;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void index_topk_mw_pass_batch(__global const float *scores, __global uint *scratch,
                                       __global const uint *firsts, uint stride, uint pass, uint parts) {
    const uint p = get_group_id(0);
    const uint row = get_group_id(1);
    const uint tid = get_local_id(0);
    const uint sg = tid >> 4u;
    const uint lane = tid & 15u;
    const uint n = (firsts[row] + 1u) / 4u;
    if (n <= 512u || n > stride) return;

    __global uint *s = scratch + (size_t)row * TOPK_MW_STRIDE;
    if (pass > 0u && (s[TOPK_MW_STATE + 2u] || s[TOPK_MW_STATE + 3u])) return;

    scores += (size_t)row * (size_t)stride;
    const uint chunk = (((n + parts - 1u) / parts) + 15u) & ~15u;
    const uint lo = min(p * chunk, n);
    const uint hi = min(lo + chunk, n);
    if (lo >= hi) return;

    __local uint hist[16][256];
    #pragma unroll
    for (uint b = 0u; b < 256u; b += 16u) hist[sg][b + lane] = 0u;

    const uint shift = 24u - pass * 8u;
    const uint mask = (pass == 0u) ? 0u : (0xffffffffu << (shift + 8u));
    const uint thresh = (pass == 0u) ? 0u : s[TOPK_MW_STATE + 0u];
    uint bad = 0u;

    const uint hi4 = lo + ((hi - lo) & ~3u);
    for (uint i = lo + tid * 4u; i < hi4; i += 1024u) {
        const float4 v4 = vload4(0, scores + i);
        if (pass == 0u) {
            bad |= (!isfinite(v4.x)) | (!isfinite(v4.y)) | (!isfinite(v4.z)) | (!isfinite(v4.w));
        }
        const uint k0 = topk_ordered_key(v4.x);
        const uint k1 = topk_ordered_key(v4.y);
        const uint k2 = topk_ordered_key(v4.z);
        const uint k3 = topk_ordered_key(v4.w);
        if ((k0 & mask) == thresh) atomic_inc(&hist[sg][(k0 >> shift) & 0xffu]);
        if ((k1 & mask) == thresh) atomic_inc(&hist[sg][(k1 >> shift) & 0xffu]);
        if ((k2 & mask) == thresh) atomic_inc(&hist[sg][(k2 >> shift) & 0xffu]);
        if ((k3 & mask) == thresh) atomic_inc(&hist[sg][(k3 >> shift) & 0xffu]);
    }
    if (hi4 + tid < hi) {
        const float v = scores[hi4 + tid];
        if (pass == 0u) bad |= !isfinite(v);
        const uint k = topk_ordered_key(v);
        if ((k & mask) == thresh) atomic_inc(&hist[sg][(k >> shift) & 0xffu]);
    }
    if (pass == 0u && sub_group_reduce_add(bad) && lane == 0u) {
        atomic_or(&s[TOPK_MW_STATE + 2u], 1u);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint sum = 0u;
    #pragma unroll
    for (uint q = 0u; q < 16u; ++q) sum += hist[q][tid];
    if (sum > 0u) atomic_add(&s[tid], sum);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void index_topk_mw_count_batch(__global const float *scores, __global uint *scratch,
                                        __global const uint *firsts, uint stride, uint parts) {
    const uint p = get_group_id(0);
    const uint row = get_group_id(1);
    const uint tid = get_local_id(0);
    const uint sg = tid >> 4u;
    const uint lane = tid & 15u;
    const uint n = (firsts[row] + 1u) / 4u;
    __global uint *s = scratch + (size_t)row * TOPK_MW_STRIDE;
    if (n <= 512u || n > stride || s[TOPK_MW_STATE + 2u]) return;

    scores += (size_t)row * (size_t)stride;
    const uint chunk = (((n + parts - 1u) / parts) + 15u) & ~15u;
    const uint lo = min(p * chunk, n);
    const uint hi = min(lo + chunk, n);
    const uint thresh = s[TOPK_MW_STATE + 0u];
    const uint early = s[TOPK_MW_STATE + 3u];

    uint gt = 0u, eq = 0u;
    for (uint i = lo + tid; i < hi; i += 256u) {
        const uint k = topk_ordered_key(scores[i]);
        if (early) {
            gt += (k >= thresh);
        } else {
            gt += (k > thresh);
            eq += (k == thresh);
        }
    }
    __local uint l_gt[16];
    __local uint l_eq[16];
    const uint r_gt = sub_group_reduce_add(gt);
    const uint r_eq = sub_group_reduce_add(eq);
    if (lane == 0u) {
        l_gt[sg] = r_gt;
        l_eq[sg] = r_eq;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0u) {
        const uint tot_gt = sub_group_reduce_add(l_gt[lane]);
        const uint tot_eq = sub_group_reduce_add(l_eq[lane]);
        if (lane == 0u) {
            s[TOPK_MW_GT + p] = tot_gt;
            s[TOPK_MW_EQ + p] = tot_eq;
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void index_topk_mw_emit_batch(__global const float *scores, __global uint *scratch,
                                       __global uint *ids, __global uint *counts,
                                       __global const uint *firsts, uint stride, uint parts) {
    const uint p = get_group_id(0);
    const uint row = get_group_id(1);
    const uint tid = get_local_id(0);
    const uint sg = tid >> 4u;
    const uint lane = tid & 15u;
    const uint n = (firsts[row] + 1u) / 4u;
    ids += (size_t)row * 512ul;
    __global uint *s = scratch + (size_t)row * TOPK_MW_STRIDE;

    if (n <= 512u) {
        if (p == 0u) {
            for (uint i = tid; i < 512u; i += 256u) ids[i] = (i < n) ? i : 0u;
            if (tid == 0u) counts[row] = n;
        }
        return;
    }
    if (n > stride || s[TOPK_MW_STATE + 2u]) {
        if (p == 0u && tid == 0u) counts[row] = 0xffffffffu;
        return;
    }

    __local uint l_part_dst;
    __local uint l_part_rem;
    __local uint l_part_has;
    if (sg == 0u) {
        uint ex_g = 0u, ex_e = 0u, tot_g = 0u, tot_e = 0u;
        uint my_g = 0u, my_e = 0u;
        for (uint b = 0u; b < parts; b += 16u) {
            const uint idx = b + lane;
            const uint g = (idx < parts) ? s[TOPK_MW_GT + idx] : 0u;
            const uint e = (idx < parts) ? s[TOPK_MW_EQ + idx] : 0u;
            const uint pre_g = tot_g + sub_group_scan_exclusive_add(g);
            const uint pre_e = tot_e + sub_group_scan_exclusive_add(e);
            if (idx == p) {
                ex_g = pre_g;
                ex_e = pre_e;
                my_g = g;
                my_e = e;
            }
            tot_g += sub_group_reduce_add(g);
            tot_e += sub_group_reduce_add(e);
        }
        const uint p_lane = p & 15u;
        ex_g = sub_group_broadcast(ex_g, p_lane);
        ex_e = sub_group_broadcast(ex_e, p_lane);
        my_g = sub_group_broadcast(my_g, p_lane);
        my_e = sub_group_broadcast(my_e, p_lane);
        if (lane == 0u) {
            const uint ties = (tot_g < 512u) ? (512u - tot_g) : 0u;
            const uint ties_before = min(ex_e, ties);
            const uint rem = (ties > ex_e) ? (ties - ex_e) : 0u;
            l_part_dst = ex_g + ties_before;
            l_part_rem = rem;
            l_part_has = (my_g > 0u) || (my_e > 0u && rem > 0u);
            if (p == 0u) {
                const uint tot_all = tot_g + min(tot_e, ties);
                counts[row] = (tot_all == 512u) ? 512u : 0xffffffffu;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!l_part_has) return;

    scores += (size_t)row * (size_t)stride;
    const uint chunk = (((n + parts - 1u) / parts) + 15u) & ~15u;
    const uint lo = min(p * chunk, n);
    const uint hi = min(lo + chunk, n);
    const uint thresh = s[TOPK_MW_STATE + 0u];
    const uint early = s[TOPK_MW_STATE + 3u];

    const uint sub_chunk = ((((hi - lo) + 15u) >> 4u) + 15u) & ~15u;
    const uint s_lo = min(lo + sg * sub_chunk, hi);
    const uint s_hi = min(s_lo + sub_chunk, hi);

    uint my_gt = 0u, my_eq = 0u;
    for (uint i = s_lo + lane; i < s_hi; i += 16u) {
        const uint k = topk_ordered_key(scores[i]);
        if (early) {
            my_gt += (k >= thresh);
        } else {
            my_gt += (k > thresh);
            my_eq += (k == thresh);
        }
    }
    __local uint sg_gt[16];
    __local uint sg_eq[16];
    __local uint sg_dst[16];
    __local uint sg_rem[16];
    const uint r_gt = sub_group_reduce_add(my_gt);
    const uint r_eq = sub_group_reduce_add(my_eq);
    if (lane == 0u) {
        sg_gt[sg] = r_gt;
        sg_eq[sg] = r_eq;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0u) {
        const uint g = sg_gt[lane];
        const uint e = sg_eq[lane];
        const uint ex_g = sub_group_scan_exclusive_add(g);
        const uint ex_e = sub_group_scan_exclusive_add(e);
        const uint rem_all = l_part_rem;
        const uint tb = min(ex_e, rem_all);
        sg_dst[lane] = l_part_dst + ex_g + tb;
        sg_rem[lane] = (rem_all > ex_e) ? (rem_all - ex_e) : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint rem_ties = sg_rem[sg];
    if (sg_gt[sg] > 0u || (sg_eq[sg] > 0u && rem_ties > 0u)) {
        uint seen = 0u;
        uint written = sg_dst[sg];
        for (uint base = s_lo; base < s_hi; base += 16u) {
            const uint i = base + lane;
            const uint valid = (i < s_hi);
            const uint k = valid ? topk_ordered_key(scores[i]) : 0u;
            uint take;
            if (early) {
                take = valid && (k >= thresh);
            } else {
                const uint is_eq = valid && (k == thresh);
                const uint rank = seen + sub_group_scan_exclusive_add(is_eq);
                take = valid && ((k > thresh) || (is_eq && rank < rem_ties));
                seen += sub_group_reduce_add(is_eq);
            }
            const uint dst = written + sub_group_scan_exclusive_add(take);
            if (take && dst < 512u) ids[dst] = i;
            written += sub_group_reduce_add(take);
        }
    }
}

// ============================================================================
// Neon Rang 2: 2-Pass 12-Bit SLM-Radix Top-512 (Seppia-Stil, 100% bitgleich zu index_topk_wg256!)
// - Pass 1 (1. DRAM-Lesen): 12-Bit-Histogramm (4096 Bins, 16 KiB SLM) ueber topk_ordered_key >> 20
//   -> loest Exponent + obere 3 Mantissenbits in EINEM Durchlauf!
// - Pass 2 (2. DRAM-Lesen, bei chosen_cnt <= 2048 = 99,99% aller Zeilen):
//   Sammelt > chosen_bin direkt in out_ids[512] und == chosen_bin in cand_k/cand_id[2048] (SLM),
//   loest Restbits (2x 10-Bit) + Tie-Break komplett in SLM (0 DRAM), Bitonic-Sort(512) -> ids[0..511].
// - Spart 4 von 6 DRAM-Passes (3x weniger Top-k-Speicherverkehr bei 16K-256K!).
// - Exakter Fallback fuer pathologische Zeilen (chosen_cnt > 2048, z. B. alle Scores == 0).
// Grid: [rows, 1, 1], Local: [256, 1, 1].
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void index_topk_wg256_fast(__global const float *scores, __global uint *ids,
                                    __global uint *counts, uint first, uint stride) {
    const uint row = get_group_id(0);
    const uint tid = get_local_id(0);
    const uint sg = tid >> 4u;
    const uint lane = tid & 15u;
    const uint n = (first + row + 1u) / 4u;
    ids += (size_t)row * 512ul;

    if (n <= 512u) {
        for (uint i = tid; i < n; i += 256u) ids[i] = i;
        if (tid == 0u) counts[row] = n;
        return;
    }
    if (n > stride) {
        if (tid == 0u) counts[row] = 0xffffffffu;
        return;
    }
    scores += (size_t)row * (size_t)stride;

    __local uint hist4k[4096];
    __local uint cand_k[2048];
    __local uint cand_id[2048];
    __local uint out_ids[512];
    __local uint sg_buf[16];
    __local uint sg_gt[16];
    __local uint sg_eq[16];
    __local uint sg_dst[16];
    __local uint sg_rem[16];
    __local uint l_bin;
    __local uint l_need;
    __local uint l_cnt;
    __local uint l_bad;
    __local uint l_out_cnt;
    __local uint l_cand_cnt;
    __local uint l_thresh;
    __local uint l_early;
    __local uint l_total;

    // Pass 1: 12-Bit Coarse Histogramm (4096 Bins) + NaN/Inf-Pruefung
    #pragma unroll
    for (uint b = 0u; b < 4096u; b += 256u) hist4k[b + tid] = 0u;
    if (tid == 0u) {
        l_bad = 0u;
        l_out_cnt = 0u;
        l_cand_cnt = 0u;
        l_early = 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint n4 = n & ~3u;
    uint bad = 0u;
    for (uint i = tid * 4u; i < n4; i += 1024u) {
        const float4 v4 = vload4(0, scores + i);
        bad |= (!isfinite(v4.x)) | (!isfinite(v4.y)) | (!isfinite(v4.z)) | (!isfinite(v4.w));
        atomic_inc(&hist4k[topk_ordered_key(v4.x) >> 20u]);
        atomic_inc(&hist4k[topk_ordered_key(v4.y) >> 20u]);
        atomic_inc(&hist4k[topk_ordered_key(v4.z) >> 20u]);
        atomic_inc(&hist4k[topk_ordered_key(v4.w) >> 20u]);
    }
    if (n4 + tid < n) {
        const float v = scores[n4 + tid];
        bad |= !isfinite(v);
        atomic_inc(&hist4k[topk_ordered_key(v) >> 20u]);
    }
    {
        const uint sbad = sub_group_reduce_add(bad);
        if (lane == 0u) sg_buf[sg] = sbad;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0u) {
        const uint tot_bad = sub_group_reduce_add(sg_buf[lane]);
        if (lane == 0u) l_bad = tot_bad;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l_bad) {
        if (tid == 0u) counts[row] = 0xffffffffu;
        return;
    }

    // Finde chosen_bin in [0..4095] von oben: 16 Subgruppen summieren je 256 Bins
    {
        uint bsum = 0u;
        const uint base = sg * 256u;
        #pragma unroll
        for (uint k = 0u; k < 256u; k += 16u) bsum += hist4k[base + k + lane];
        const uint ssum = sub_group_reduce_add(bsum);
        if (lane == 0u) sg_buf[sg] = ssum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0u) {
        const uint blk = 15u - lane;
        const uint bc = sg_buf[blk];
        const uint incl = sub_group_scan_inclusive_add(bc);
        const uint hit = (incl >= 512u) ? lane : 16u;
        const uint win_lane = sub_group_reduce_min(hit);
        const uint win_blk = 15u - win_lane;
        const uint excl = sub_group_scan_exclusive_add(bc);
        uint need = 512u - sub_group_broadcast(excl, win_lane);
        uint chosen = 0u;
        uint chosen_cnt = 0u;
        uint running = 0u;
        const uint bbase = win_blk * 256u;
        for (int hi = 240; hi >= 0; hi -= 16) {
            const uint bin = bbase + (uint)hi + (15u - lane);
            const uint c = hist4k[bin];
            const uint block_sum = sub_group_reduce_add(c);
            if (running + block_sum >= need) {
                const uint in2 = running + sub_group_scan_inclusive_add(c);
                const uint h2 = (in2 >= need) ? lane : 16u;
                const uint wl2 = sub_group_reduce_min(h2);
                chosen = bbase + (uint)hi + (15u - wl2);
                chosen_cnt = sub_group_broadcast(c, wl2);
                const uint ex2 = running + sub_group_scan_exclusive_add(c);
                need -= sub_group_broadcast(ex2, wl2);
                break;
            }
            running += block_sum;
        }
        if (lane == 0u) {
            l_bin = chosen;
            l_need = need;
            l_cnt = chosen_cnt;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint chosen_bin = l_bin;
    const uint chosen_cnt = l_cnt;

    if (chosen_cnt <= 2048u) {
        // ====================================================================
        // FAST PATH: nur 1 weiteres DRAM-Lesen + 0-DRAM SLM-Aufloesung!
        // ====================================================================
        const uint exact_hit = (chosen_cnt == l_need);
        for (uint i = tid * 4u; i < n4; i += 1024u) {
            const float4 v4 = vload4(0, scores + i);
            const uint ks[4] = {
                topk_ordered_key(v4.x), topk_ordered_key(v4.y),
                topk_ordered_key(v4.z), topk_ordered_key(v4.w)
            };
            #pragma unroll
            for (uint u = 0u; u < 4u; ++u) {
                const uint k = ks[u];
                const uint b = k >> 20u;
                if (b > chosen_bin || (exact_hit && b == chosen_bin)) {
                    const uint pos = atomic_inc(&l_out_cnt);
                    if (pos < 512u) out_ids[pos] = i + u;
                } else if (b == chosen_bin) {
                    const uint pos = atomic_inc(&l_cand_cnt);
                    if (pos < 2048u) { cand_k[pos] = k; cand_id[pos] = i + u; }
                }
            }
        }
        if (n4 + tid < n) {
            const uint idx = n4 + tid;
            const uint k = topk_ordered_key(scores[idx]);
            const uint b = k >> 20u;
            if (b > chosen_bin || (exact_hit && b == chosen_bin)) {
                const uint pos = atomic_inc(&l_out_cnt);
                if (pos < 512u) out_ids[pos] = idx;
            } else if (b == chosen_bin) {
                const uint pos = atomic_inc(&l_cand_cnt);
                if (pos < 2048u) { cand_k[pos] = k; cand_id[pos] = idx; }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (!exact_hit) {
            const uint cc = l_cand_cnt;
            // SLM-Radix Pass A: obere 10 Restbits (bits 19..10) in hist4k[0..1023]
            #pragma unroll
            for (uint b = 0u; b < 1024u; b += 256u) hist4k[b + tid] = 0u;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint p = tid; p < cc; p += 256u) {
                atomic_inc(&hist4k[(cand_k[p] >> 10u) & 0x3ffu]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            // 4 Subgruppen summieren je 256 Bins von hist4k[0..1023]
            if (sg < 4u) {
                uint s = 0u;
                const uint base = sg * 256u;
                #pragma unroll
                for (uint k = 0u; k < 256u; k += 16u) s += hist4k[base + k + lane];
                const uint ss = sub_group_reduce_add(s);
                if (lane == 0u) sg_buf[sg] = ss;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (sg == 0u) {
                uint need = l_need;
                uint win_blk = 0u;
                uint running = 0u;
                for (int blk = 3; blk >= 0; --blk) {
                    const uint bc = sg_buf[blk];
                    if (running + bc >= need) {
                        win_blk = (uint)blk;
                        need -= running;
                        break;
                    }
                    running += bc;
                }
                uint chosen10 = 0u;
                uint c10 = 0u;
                uint run2 = 0u;
                const uint bbase = win_blk * 256u;
                for (int hi = 240; hi >= 0; hi -= 16) {
                    const uint bin = bbase + (uint)hi + (15u - lane);
                    const uint c = hist4k[bin];
                    const uint bsum = sub_group_reduce_add(c);
                    if (run2 + bsum >= need) {
                        const uint in2 = run2 + sub_group_scan_inclusive_add(c);
                        const uint h2 = (in2 >= need) ? lane : 16u;
                        const uint wl2 = sub_group_reduce_min(h2);
                        chosen10 = bbase + (uint)hi + (15u - wl2);
                        c10 = sub_group_broadcast(c, wl2);
                        const uint ex2 = run2 + sub_group_scan_exclusive_add(c);
                        need -= sub_group_broadcast(ex2, wl2);
                        break;
                    }
                    run2 += bsum;
                }
                if (lane == 0u) {
                    l_thresh = (chosen_bin << 20u) | (chosen10 << 10u);
                    l_need = need;
                    l_early = (c10 == need) ? 1u : 0u;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (!l_early) {
                // SLM-Radix Pass B: untere 10 Restbits (bits 9..0) in hist4k[0..1023]
                const uint prefix = l_thresh;
                #pragma unroll
                for (uint b = 0u; b < 1024u; b += 256u) hist4k[b + tid] = 0u;
                barrier(CLK_LOCAL_MEM_FENCE);
                for (uint p = tid; p < cc; p += 256u) {
                    const uint k = cand_k[p];
                    if ((k & 0xfffffc00u) == prefix) atomic_inc(&hist4k[k & 0x3ffu]);
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                if (sg < 4u) {
                    uint s = 0u;
                    const uint base = sg * 256u;
                    #pragma unroll
                    for (uint k = 0u; k < 256u; k += 16u) s += hist4k[base + k + lane];
                    const uint ss = sub_group_reduce_add(s);
                    if (lane == 0u) sg_buf[sg] = ss;
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                if (sg == 0u) {
                    uint need = l_need;
                    uint win_blk = 0u;
                    uint running = 0u;
                    for (int blk = 3; blk >= 0; --blk) {
                        const uint bc = sg_buf[blk];
                        if (running + bc >= need) {
                            win_blk = (uint)blk;
                            need -= running;
                            break;
                        }
                        running += bc;
                    }
                    uint chosen0 = 0u;
                    uint c0 = 0u;
                    uint run2 = 0u;
                    const uint bbase = win_blk * 256u;
                    for (int hi = 240; hi >= 0; hi -= 16) {
                        const uint bin = bbase + (uint)hi + (15u - lane);
                        const uint c = hist4k[bin];
                        const uint bsum = sub_group_reduce_add(c);
                        if (run2 + bsum >= need) {
                            const uint in2 = run2 + sub_group_scan_inclusive_add(c);
                            const uint h2 = (in2 >= need) ? lane : 16u;
                            const uint wl2 = sub_group_reduce_min(h2);
                            chosen0 = bbase + (uint)hi + (15u - wl2);
                            c0 = sub_group_broadcast(c, wl2);
                            const uint ex2 = run2 + sub_group_scan_exclusive_add(c);
                            need -= sub_group_broadcast(ex2, wl2);
                            break;
                        }
                        run2 += bsum;
                    }
                    if (lane == 0u) {
                        l_thresh = prefix | chosen0;
                        l_need = need;
                        l_early = (c0 == need) ? 1u : 0u;
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }

            // Emit aus cand_k/cand_id in out_ids (mit exaktem Tie-Break nach kleinster ID!)
            const uint thresh = l_thresh;
            const uint early = l_early;
            if (tid == 0u) l_cnt = 0u; // Wiederverwendung fuer eq_cnt
            barrier(CLK_LOCAL_MEM_FENCE);

            for (uint p = tid; p < cc; p += 256u) {
                const uint k = cand_k[p];
                if (early) {
                    if (k >= thresh) {
                        const uint pos = atomic_inc(&l_out_cnt);
                        if (pos < 512u) out_ids[pos] = cand_id[p];
                    }
                } else if (k > thresh) {
                    const uint pos = atomic_inc(&l_out_cnt);
                    if (pos < 512u) out_ids[pos] = cand_id[p];
                } else if (k == thresh) {
                    const uint epos = atomic_inc(&l_cnt);
                    if (epos < 2048u) hist4k[epos] = cand_id[p];
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (!early) {
                const uint eq_cnt = l_cnt;
                const uint rem_ties = l_need;
                for (uint p = tid; p < eq_cnt; p += 256u) {
                    const uint my_id = hist4k[p];
                    uint rank = 0u;
                    for (uint q = 0u; q < eq_cnt; ++q) {
                        rank += (hist4k[q] < my_id);
                    }
                    if (rank < rem_ties) {
                        const uint pos = atomic_inc(&l_out_cnt);
                        if (pos < 512u) out_ids[pos] = my_id;
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }

        // Bitonic-Sort(512) in SLM (256 Threads -> 1 Paar pro Thread, 9 Stufen = ~1 us)
        for (uint k = 2u; k <= 512u; k <<= 1u) {
            for (uint j = k >> 1u; j > 0u; j >>= 1u) {
                const uint lo = tid & (j - 1u);
                const uint i = ((tid - lo) << 1u) + lo;
                const uint ixj = i | j;
                const uint a = out_ids[i];
                const uint b = out_ids[ixj];
                const uint asc = ((i & k) == 0u);
                if ((a > b) == asc) {
                    out_ids[i] = b;
                    out_ids[ixj] = a;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }

        ids[tid] = out_ids[tid];
        ids[tid + 256u] = out_ids[tid + 256u];
        if (tid == 0u) counts[row] = (l_out_cnt == 512u) ? 512u : 0xffffffffu;
        return;
    }

    // ========================================================================
    // FALLBACK (chosen_cnt > 2048, z. B. alle Scores == 0): exaktes 4-Pass Radix
    // (nutzt hist4k[4096] als hist[16][256], 100% identisch zu index_topk_wg256)
    // ========================================================================
    if (tid == 0u) {
        l_thresh = 0u;
        l_need = 512u;
        l_early = 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint pass = 0u; pass < 4u; ++pass) {
        if (l_early) break;
        const uint shift = 24u - pass * 8u;
        const uint mask = (pass == 0u) ? 0u : (0xffffffffu << (shift + 8u));
        const uint thresh = l_thresh;

        #pragma unroll
        for (uint b = 0u; b < 256u; b += 16u) hist4k[sg * 256u + b + lane] = 0u;
        for (uint i = tid * 4u; i < n4; i += 1024u) {
            const float4 v4 = vload4(0, scores + i);
            const uint k0 = topk_ordered_key(v4.x);
            const uint k1 = topk_ordered_key(v4.y);
            const uint k2 = topk_ordered_key(v4.z);
            const uint k3 = topk_ordered_key(v4.w);
            if ((k0 & mask) == thresh) atomic_inc(&hist4k[sg * 256u + ((k0 >> shift) & 0xffu)]);
            if ((k1 & mask) == thresh) atomic_inc(&hist4k[sg * 256u + ((k1 >> shift) & 0xffu)]);
            if ((k2 & mask) == thresh) atomic_inc(&hist4k[sg * 256u + ((k2 >> shift) & 0xffu)]);
            if ((k3 & mask) == thresh) atomic_inc(&hist4k[sg * 256u + ((k3 >> shift) & 0xffu)]);
        }
        if (n4 + tid < n) {
            const uint k = topk_ordered_key(scores[n4 + tid]);
            if ((k & mask) == thresh) atomic_inc(&hist4k[sg * 256u + ((k >> shift) & 0xffu)]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        uint sum = 0u;
        #pragma unroll
        for (uint s = 0u; s < 16u; ++s) sum += hist4k[s * 256u + tid];
        hist4k[tid] = sum;
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sg == 0u) {
            uint need = l_need;
            uint chosen = 0u;
            uint c_cnt = 0u;
            uint running = 0u;
            for (int hi = 240; hi >= 0; hi -= 16) {
                const uint bin = (uint)hi + (15u - lane);
                const uint c = hist4k[bin];
                const uint block_sum = sub_group_reduce_add(c);
                if (running + block_sum >= need) {
                    const uint incl = running + sub_group_scan_inclusive_add(c);
                    const uint hit = (incl >= need) ? lane : 16u;
                    const uint win_lane = sub_group_reduce_min(hit);
                    chosen = (uint)hi + (15u - win_lane);
                    c_cnt = sub_group_broadcast(c, win_lane);
                    const uint excl = running + sub_group_scan_exclusive_add(c);
                    need -= sub_group_broadcast(excl, win_lane);
                    break;
                }
                running += block_sum;
            }
            if (lane == 0u) {
                l_thresh = thresh | (chosen << shift);
                l_need = need;
                if (c_cnt == need) l_early = 1u;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint threshold = l_thresh;
    const uint early = l_early;
    const uint chunk = (((n + 15u) >> 4u) + 15u) & ~15u;
    const uint s_lo = min(sg * chunk, n);
    const uint s_hi = min(s_lo + chunk, n);

    uint my_gt = 0u;
    uint my_eq = 0u;
    for (uint i = s_lo + lane; i < s_hi; i += 16u) {
        const uint k = topk_ordered_key(scores[i]);
        if (early) {
            my_gt += (k >= threshold);
        } else {
            my_gt += (k > threshold);
            my_eq += (k == threshold);
        }
    }
    const uint r_gt = sub_group_reduce_add(my_gt);
    const uint r_eq = sub_group_reduce_add(my_eq);
    if (lane == 0u) { sg_gt[sg] = r_gt; sg_eq[sg] = r_eq; }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0u) {
        const uint g = sg_gt[lane];
        const uint e = sg_eq[lane];
        const uint ex_g = sub_group_scan_exclusive_add(g);
        const uint tot_g = sub_group_reduce_add(g);
        const uint ex_e = sub_group_scan_exclusive_add(e);
        const uint tot_e = sub_group_reduce_add(e);
        const uint ties = (tot_g < 512u) ? (512u - tot_g) : 0u;
        sg_dst[lane] = ex_g + min(ex_e, ties);
        sg_rem[lane] = (ties > ex_e) ? (ties - ex_e) : 0u;
        if (lane == 0u) l_total = tot_g + min(tot_e, ties);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint rem_ties = sg_rem[sg];
    if (sg_gt[sg] > 0u || (sg_eq[sg] > 0u && rem_ties > 0u)) {
        uint seen = 0u;
        uint written = sg_dst[sg];
        for (uint base = s_lo; base < s_hi; base += 16u) {
            const uint i = base + lane;
            const uint valid = (i < s_hi);
            const uint k = valid ? topk_ordered_key(scores[i]) : 0u;
            uint take;
            if (early) {
                take = valid && (k >= threshold);
            } else {
                const uint is_eq = valid && (k == threshold);
                const uint rank = seen + sub_group_scan_exclusive_add(is_eq);
                take = valid && ((k > threshold) || (is_eq && rank < rem_ties));
                seen += sub_group_reduce_add(is_eq);
            }
            const uint dst = written + sub_group_scan_exclusive_add(take);
            if (take && dst < 512u) ids[dst] = i;
            written += sub_group_reduce_add(take);
        }
    }
    if (tid == 0u) counts[row] = (l_total == 512u) ? 512u : 0xffffffffu;
}
#endif
