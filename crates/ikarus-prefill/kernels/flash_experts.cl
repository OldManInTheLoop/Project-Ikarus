// Qwen3.8-Flash-Next: Prefill auf XMX, FP16. Folgt in all.cl auf xmx.cl und nutzt dessen Entpacker.
// Anders als bei Qwen4 liegen die Experten in wechselnden Pool-Plätzen. Der Host hat die Router-IDs ohnehin und
// gibt darum fertige Kacheln vor, statt sie auf der Karte zu gruppieren:
//   tiles[t] = (Platz in 64 Byte, erster 8er-Block, Zeilen 1..FN_TILE_ROWS, 0)
//   slot[8*Block + r] = Zeile * TOP + Rang, ~0 für Fülleinträge
#ifdef FLASH_NEXT
#define FN_TOP 10u
#ifndef FN_TILE_ROWS
#define FN_TILE_ROWS 256 // wie TILE_ROWS in experts.rs
#endif
inline uint pair_nl(global const uchar *w, uint k0, uint lane) {
    global const uchar *bp = w + (size_t)(k0 >> 5u) * 18ul;
    const ushort q16 = ((global const ushort *)(bp + 2u))[lane & 7u];
    const uint sh = 4u * (lane >> 3u);
    const float2 v = (float2)((float)iq4_table[((q16 & 0xFFu) >> sh) & 15u], (float)iq4_table[((q16 >> 8u) >> sh) & 15u]);
    return as_uint(convert_half2_rte(v * xmx_f16(*((global const ushort *)bp))));
}
inline uint pair_q2(global const uchar *w, uint k0, uint lane) {
    global const uchar *bp = w + (size_t)(k0 >> 6u) * 18ul;
    const uint i = (k0 & 32u) + 2u * lane;
    const uint q = (uint)bp[2u + (i >> 2u)] >> (2u * (i & 3u));
    const float2 v = (float2)((float)(q & 3u) - 1.0f, (float)((q >> 2u) & 3u) - 1.0f);
    return as_uint(convert_half2_rte(v * xmx_f16(*((global const ushort *)bp))));
}
#define FN_IQ3S(W, K0) pair_iq((W), (K0), 110u, lut, lane)
#define FN_NL(W, K0) pair_nl((W), (K0), lane)
#define FN_Q2(W, K0) pair_q2((W), (K0), lane)

// Dichte Gewichte in das B-Format von prefill_gemm_f16_*, wie DEQUANT_PACK, mit Tabelle.
#define FN_DEQUANT(NAME, NB, NE, PAIR) \
 SG8 kernel void prefill_dequant_##NAME(global const uchar *w, global uint *b_packed, uint n, uint k, global const uchar *lut) { \
    __local uint T_slm[16][17]; \
    const uint tid = get_local_id(0), sg = tid >> 4u, lane = tid & 15u; \
    const uint nt = get_group_id(0), k_base = get_group_id(1) * 256u, k_tiles = k >> 4u; \
    const size_t row_bytes = (size_t)(k / (NE)) * (NB); \
    for (uint k0 = k_base; k0 < min(k, k_base + 256u); k0 += 32u) { \
        _Pragma("unroll") \
        for (uint t = 0u; t < 2u; ++t) { \
            const uint r = sg * 2u + t, col = nt * 16u + r; \
            T_slm[lane][r] = (col < n) ? PAIR(w + (size_t)col * row_bytes, k0) : 0u; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        const size_t o = ((size_t)nt * k_tiles + (k0 >> 4u)) * 128ul + sg * 16u + lane; \
        b_packed[o] = T_slm[sg][lane]; \
        b_packed[o + 128ul] = T_slm[8u + sg][lane]; \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
 }
FN_DEQUANT(iq3s, 110, 256, FN_IQ3S)
FN_DEQUANT(iq4nl, 18, 32, FN_NL)
FN_DEQUANT(q2_0, 18, 64, FN_Q2)

// Eingabezeilen je Kachel ins A-Format, Fülleinträge 0.
SG8 kernel void prefill_pack_tiles(global const float *x, global ushort *a_packed, global const uint *slot, uint k, uint blocks) {
    const uint tid = get_local_id(0), sg = tid >> 4u, lane = tid & 15u;
    const uint kt = get_group_id(0), t8 = get_group_id(1) * 8u + sg;
    if (t8 >= blocks) return;
    ushort8 h8;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const uint s = slot[t8 * 8u + r];
        h8[r] = s == ~0u ? (ushort)0 : as_ushort(convert_half_rte(x[(size_t)(s / FN_TOP) * k + kt * 16u + lane]));
    }
    intel_sub_group_block_write_us8(a_packed + ((size_t)t8 * (k >> 4u) + kt) * 128ul, h8);
}

// Untergruppen je Kachel: je zwei rechnen 16 Zeilen, alle zusammen entpacken 64 Spalten.
#define FN_SG (FN_TILE_ROWS / 8u)
#define FN_COLS_SG (64u / FN_SG)
#define FN_WG __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(FN_TILE_ROWS * 2, 1, 1)))
#define FN_HEAD \
    const uint tid = get_local_id(0), sg = tid >> 4u, lane = tid & 15u; \
    const uint n0 = get_group_id(0) * 64u; \
    const uint4 tile = tiles[get_group_id(1)]; \
    const uint k_tiles = k >> 4u, sg_m = sg >> 1u, sg_n = sg & 1u; \
    const uint t8 = tile.y + sg_m * 2u; \
    const uint r0 = sg_m * 16u < tile.z, r1 = sg_m * 16u + 8u < tile.z; \
    global const ushort *a0 = a_packed + (size_t)t8 * k_tiles * 128ul, *a1 = a0 + (size_t)k_tiles * 128ul; \
    const size_t place = (size_t)tile.x * 64ul
#define FN_COLS(B, W0, W1) \
    int8 W0, W1; \
    _Pragma("unroll") \
    for (uint p = 0u; p < 8u; ++p) { \
        W0[p] = (int)B[ks * 8u + p][sg_n * 32u + lane]; \
        W1[p] = (int)B[ks * 8u + p][sg_n * 32u + 16u + lane]; \
    }
#define FN_MAD(U, W, C) C = intel_sub_group_f16_f16_matrix_mad_k16(U, W, C)

// gate + up + SwiGLU, Ausgabe gleich im A-Format für down.
#define FN_GU(NAME, NB, LUT_OFF, LUT_U32) \
 FN_WG kernel void prefill_tiles_gu_##NAME(global const ushort *a_packed, global const uchar *gate, global const uchar *up, \
    global ushort *mid, global const uint4 *tiles, global const uchar *lut, uint k, uint n) { \
    __local uint B_slm[16][65]; \
    __local uint U_slm[16][65]; \
    __local ushort grid_slm[(LUT_U32) * 2]; \
    __local uchar sign_slm[128]; \
    FN_HEAD; \
    LOAD_LUT_SLM(LUT_OFF, LUT_U32); \
    const size_t row_bytes = (size_t)(k >> 8u) * (NB); \
    gate += place; up += place; \
    float8 a00 = 0, a01 = 0, a10 = 0, a11 = 0, b00 = 0, b01 = 0, b10 = 0, b11 = 0; \
    for (uint k0 = 0u; k0 < k; k0 += 32u) { \
        const uint g = (k0 >> 5u) & 7u; \
        _Pragma("unroll") \
        for (uint t = 0u; t < FN_COLS_SG; ++t) { \
            const uint c = sg * FN_COLS_SG + t; \
            const size_t o = (size_t)(n0 + c) * row_bytes + (size_t)(k0 >> 8u) * (NB); \
            B_slm[lane][c] = pair_iq_slm(gate + o, g, (NB), grid_slm, sign_slm, lut, lane); \
            U_slm[lane][c] = pair_iq_slm(up + o, g, (NB), grid_slm, sign_slm, lut, lane); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (r0) { \
            _Pragma("unroll") \
            for (uint ks = 0u; ks < 2u; ++ks) { \
                const size_t ko = (size_t)((k0 >> 4u) + ks) * 128ul; \
                const short8 u0 = as_short8(intel_sub_group_block_read_us8(a0 + ko)); \
                FN_COLS(B_slm, w0, w1) \
                FN_COLS(U_slm, z0, z1) \
                FN_MAD(u0, w0, a00); FN_MAD(u0, w1, a01); FN_MAD(u0, z0, b00); FN_MAD(u0, z1, b01); \
                if (r1) { \
                    const short8 u1 = as_short8(intel_sub_group_block_read_us8(a1 + ko)); \
                    FN_MAD(u1, w0, a10); FN_MAD(u1, w1, a11); FN_MAD(u1, z0, b10); FN_MAD(u1, z1, b11); \
                } \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    if (!r0) return; \
    /* Füllzeilen haben die Eingabe 0 und bleiben 0. */ \
    global ushort *m = mid + ((size_t)t8 * (n >> 4u) + (n0 >> 4u) + sg_n * 2u) * 128ul; \
    intel_sub_group_block_write_us8(m, as_ushort8(convert_half8_rte(a00 * (1.0f / (1.0f + exp(-a00))) * b00))); \
    intel_sub_group_block_write_us8(m + 128, as_ushort8(convert_half8_rte(a01 * (1.0f / (1.0f + exp(-a01))) * b01))); \
    if (r1) { \
        m += (size_t)(n >> 4u) * 128ul; \
        intel_sub_group_block_write_us8(m, as_ushort8(convert_half8_rte(a10 * (1.0f / (1.0f + exp(-a10))) * b10))); \
        intel_sub_group_block_write_us8(m + 128, as_ushort8(convert_half8_rte(a11 * (1.0f / (1.0f + exp(-a11))) * b11))); \
    } \
 }
FN_GU(iq3s, 110, 15488, 512)
FN_GU(iq2xxs, 66, 128, 512)
FN_GU(iq2s, 82, 6272, 2048)
FN_GU(iq2xs, 74, 2176, 1024)
FN_GU(iq3xxs, 98, 14464, 256)

// down, Ausgabe out[slot][n].
#define FN_DN(NAME, NB, NE, PAIR) \
 FN_WG kernel void prefill_tiles_dn_##NAME(global const ushort *a_packed, global const uchar *w, global float *out, \
    global const uint4 *tiles, global const uint *slot, uint k, uint n) { \
    __local uint B_slm[16][65]; \
    FN_HEAD; \
    const size_t row_bytes = (size_t)(k / (NE)) * (NB); \
    w += place; \
    float8 a00 = 0, a01 = 0, a10 = 0, a11 = 0; \
    for (uint k0 = 0u; k0 < k; k0 += 32u) { \
        _Pragma("unroll") \
        for (uint t = 0u; t < FN_COLS_SG; ++t) { \
            const uint c = sg * FN_COLS_SG + t; \
            B_slm[lane][c] = PAIR(w + (size_t)(n0 + c) * row_bytes, k0); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (r0) { \
            _Pragma("unroll") \
            for (uint ks = 0u; ks < 2u; ++ks) { \
                const size_t ko = (size_t)((k0 >> 4u) + ks) * 128ul; \
                const short8 u0 = as_short8(intel_sub_group_block_read_us8(a0 + ko)); \
                FN_COLS(B_slm, w0, w1) \
                FN_MAD(u0, w0, a00); FN_MAD(u0, w1, a01); \
                if (r1) { \
                    const short8 u1 = as_short8(intel_sub_group_block_read_us8(a1 + ko)); \
                    FN_MAD(u1, w0, a10); FN_MAD(u1, w1, a11); \
                } \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    if (!r0) return; \
    const uint col = n0 + sg_n * 32u + lane; \
    _Pragma("unroll") \
    for (uint r = 0u; r < 16u; ++r) { \
        if (sg_m * 16u + r < tile.z) { \
            global float *o = out + (size_t)slot[t8 * 8u + r] * n + col; \
            o[0] = r < 8u ? a00[r] : a10[r - 8u]; \
            o[16] = r < 8u ? a01[r] : a11[r - 8u]; \
        } \
    } \
 }
FN_DN(iq4nl, 18, 32, FN_NL)
FN_DN(q2_0, 18, 64, FN_Q2)
#endif
