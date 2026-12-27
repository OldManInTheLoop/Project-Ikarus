// Compiled after the GGUF unpackers from dense.cl.
// SIMD16: lane d owns input k=d, B contains 8 adjacent half pairs for column d.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define SG8 __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(128,1,1)))
#define ARGS global const uchar *gate, global const uchar *up, global const float *x, global float *out, global const uint *offset, global const uint *perm, global const uchar *lut, uint rows,uint k,uint n
// floor(offset[e]/16)+e has room for ceil(count[e]/16) without a host read.
inline uint find_expert(global const uint *offset,uint tile){
    uint e=0;
    for(uint d=128;d;d/=2)if(offset[e+d]/16+e+d<=tile)e+=d;
    return e;
}
#define SETUP(GROUPED,GATE,NB,NE) \
    uint lane=get_local_id(0)%16,col=get_global_id(0); \
    uint tile=get_group_id(1),e=0,start=tile*16,end=rows; \
    if(GROUPED){e=find_expert(offset,tile);uint lo=offset[e];start=lo+(tile-e-lo/16)*16;end=offset[e+1];} \
    if(start>=end || col-lane>=n)return; \
    uint src[16],dst[16]; \
    _Pragma("unroll") for(uint r=0;r<16;r++){uint j=min(start+r,end-1); \
      uint p=GROUPED?perm[j]:j;src[r]=GATE?p/8:j;dst[r]=GATE?j:p;} \
    size_t addr=((size_t)e*n+min(col,n-1))*(k/NE)*NB; \
    gate+=addr;if(GATE)up+=addr; \
    float8 a0=0,a1=0,b0=0,b1=0
#define STORE(GATE) \
    if(col<n){_Pragma("unroll") for(uint r=0;r<16;r++) if(start+r<end){ \
       float g=r<8?a0[r]:a1[r-8]; \
       if(GATE)g=g*(1.0f/(1.0f+exp(-g)))*(r<8?b0[r]:b1[r-8]); \
       out[(size_t)dst[r]*n+col]=g;}}
#define FP(NAME,GROUPED,GATE,NB,NE,VAL) \
 SG8 kernel void prefill_##NAME(ARGS){ \
    SETUP(GROUPED,GATE,NB,NE); \
    for(uint i=0;i<k;i+=16){ \
       half8 u,v;half16 w,z; \
       _Pragma("unroll") for(uint j=0;j<8;j++){ \
         u[j]=convert_half_rte(x[(size_t)src[j]*k+i+lane]); \
         v[j]=convert_half_rte(x[(size_t)src[j+8]*k+i+lane]);} \
       w=VAL(gate,i);if(GATE)z=VAL(up,i); \
       a0=intel_sub_group_f16_f16_matrix_mad_k16(as_short8(u),as_int8(w),a0); \
       a1=intel_sub_group_f16_f16_matrix_mad_k16(as_short8(v),as_int8(w),a1); \
       if(GATE){b0=intel_sub_group_f16_f16_matrix_mad_k16(as_short8(u),as_int8(z),b0); \
               b1=intel_sub_group_f16_f16_matrix_mad_k16(as_short8(v),as_int8(z),b1);} \
    }STORE(GATE)}
#define IQ(W,I) iqx16(W,I,BYTES,lut)
#define VEC(NAME,VAL) inline half16 NAME(global const uchar *p,uint i){ \
  half16 res;_Pragma("unroll") for(uint j=0;j<16;j++)res[j]=convert_half_rte(VAL(p,i+j));return res;}
VEC(v_q6,q6)
VEC(v_iq4,iq4)
VEC(v_bf16,bf16)
VEC(v_fp32,fp32)
#define v_q4(W,I) k45x16(W,I,0)
#define v_q5(W,I) k45x16(W,I,1)
inline half16 v_q8(global const uchar *p,uint i){
 p+=34*(i/32);
 return convert_half16_rte(convert_float16(as_char16(vload16(0,p+2+i%32)))*fp16le(p));
}
// floor(offset[e]/32)+e has room for ceil(count[e]/32) without a host read (Neon-2).
inline uint find_expert32(global const uint *offset, uint tile) {
    uint e = 0u;
    for (uint d = 128u; d; d >>= 1u) {
        if ((offset[e + d] >> 5u) + e + d <= tile) e += d;
    }
    return e;
}
inline float xmx_f16(ushort h) {
    return vload_half(0, (const __private half *)&h);
}
// Koaleszierte IQ-Paar-Entpacker (16 Lanes -> 32 benachbarte Gewichte derselben Expertenzeile, Neon-2).
inline uint pair_iq(global const uchar *w, uint k0, uint nb, global const uchar *lut, uint lane) {
    global const uchar *bp = w + (size_t)(k0 >> 8u) * (ulong)nb;
    const uint g = (k0 >> 5u) & 7u;
    const uint j = lane >> 2u;    // 0..3 (8er-Untergruppe innerhalb der 32 Gewichte)
    const uint p = lane & 3u;     // 0..3 (Paar 2*p, 2*p+1 innerhalb der 8 Gewichte)
    const uint s = g * 4u + j;
    if (nb == 56u) {
        const ulong sc64 = *((global const ulong *)(bp + 48u));
        const ushort sc0 = (ushort)(sc64 & 0xFFFFul);
        const ushort sc1 = (ushort)((sc64 >> 16u) & 0xFFFFul);
        const ushort sc2 = (ushort)((sc64 >> 32u) & 0xFFFFul);
        const ushort sc3 = (ushort)(sc64 >> 48u);
        const ushort d_bits = (ushort)((sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u) | ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u));
        const float d = xmx_f16(d_bits);
        const ushort sc_w = (ushort)((sc64 >> ((g >> 1u) * 16u)) & 0xFFFFul);
        const uint sh = 6u * (g & 1u) + ((j >= 2u) ? 3u : 0u);
        const float dl = d * (float)(2u * ((sc_w >> sh) & 7u) + 1u);
        const uint high = iq_nibble(bp + 32u, s);
        const uint idx = (uint)bp[s] + 256u * (high & 7u);
        const float delta = (high & 8u) ? -0.125f : 0.125f;
        const float v0 = ((float)as_char(lut[17536u + idx * 8u + 2u * p]) + delta) * dl;
        const float v1 = ((float)as_char(lut[17536u + idx * 8u + 2u * p + 1u]) + delta) * dl;
        return as_uint(convert_half2_rte((float2)(v0, v1)));
    }
    float scale = xmx_f16(*((global const ushort *)bp));
    uint sign_b, m0, m1;
    if (nb == 110u) {
        const uint half4 = p >> 1u, pair4 = p & 1u;
        const uint u = 2u * s + half4;
        const uint code = (uint)bp[2u + u] | ((((uint)bp[66u + g] >> (u & 7u)) & 1u) << 8u);
        sign_b = (uint)bp[74u + s];
        m0 = (uint)lut[15488u + 4u * code + 2u * pair4];
        m1 = (uint)lut[15488u + 4u * code + 2u * pair4 + 1u];
        scale *= (float)(1u + 2u * iq_nibble(bp + 106u, g));
    } else if (nb == 66u) {
        global const ushort *p16 = (global const ushort *)(bp + 6u + 8u * g);
        const uint bits = (uint)p16[0] | ((uint)p16[1] << 16u);
        sign_b = (uint)lut[(bits >> (7u * j)) & 127u];
        scale *= (0.5f + (float)(bits >> 28u)) * 0.25f;
        const uint idx = (uint)bp[2u + 8u * g + j];
        m0 = (uint)lut[128u + 8u * idx + 2u * p];
        m1 = (uint)lut[128u + 8u * idx + 2u * p + 1u];
    } else if (nb == 82u) {
        const uint idx = (uint)bp[2u + s] | ((((uint)bp[66u + g] >> (2u * j)) & 3u) << 8u);
        sign_b = (uint)bp[34u + s];
        m0 = (uint)lut[6272u + 8u * idx + 2u * p];
        m1 = (uint)lut[6272u + 8u * idx + 2u * p + 1u];
        scale *= (0.5f + (float)iq_nibble(bp + 74u, g * 2u + (j >> 1u))) * 0.25f;
    } else if (nb == 74u) {
        const ushort q16 = *((global const ushort *)(bp + 2u + 2u * s));
        sign_b = (uint)lut[q16 >> 9u];
        const uint idx = (uint)(q16 & 511u);
        m0 = (uint)lut[2176u + 8u * idx + 2u * p];
        m1 = (uint)lut[2176u + 8u * idx + 2u * p + 1u];
        scale *= (0.5f + (float)iq_nibble(bp + 66u, g * 2u + (j >> 1u))) * 0.25f;
    } else { // nb == 98u (IQ3_XXS)
        global const ushort *p16 = (global const ushort *)(bp + 66u + 4u * g);
        const uint bits = (uint)p16[0] | ((uint)p16[1] << 16u);
        sign_b = (uint)lut[(bits >> (7u * j)) & 127u];
        scale *= (0.5f + (float)(bits >> 28u)) * 0.5f;
        const uint half4 = p >> 1u, pair4 = p & 1u;
        const uint idx = (uint)bp[2u + 2u * s + half4];
        m0 = (uint)lut[14464u + 4u * idx + 2u * pair4];
        m1 = (uint)lut[14464u + 4u * idx + 2u * pair4 + 1u];
    }
    const float v0 = (((sign_b >> (2u * p)) & 1u) ? -scale : scale) * (float)m0;
    const float v1 = (((sign_b >> (2u * p + 1u)) & 1u) ? -scale : scale) * (float)m1;
    return as_uint(convert_half2_rte((float2)(v0, v1)));
}

// 32x64x32 SLM-Tiled Grouped MoE Expert Kernel (8 SG16 = 2x4 Gitter, 6,4 KB SLM, 0 Scatter, Neon-2).
#define EXPERT_SLM(NAME, GATE, NB) \
 SG8 kernel void prefill_##NAME(ARGS) { \
    __local half A_slm[32][34]; \
    __local uint B_slm[16][65]; \
    const uint tid = get_local_id(0); \
    const uint sg = tid >> 4u, lane = tid & 15u; \
    const uint n0 = get_group_id(0) * 64u; \
    const uint tile = get_group_id(1); \
    const uint e = find_expert32(offset, tile); \
    const uint lo = offset[e]; \
    const uint start = lo + (tile - e - (lo >> 5u)) * 32u; \
    const uint end = offset[e + 1u]; \
    if (start >= end || n0 >= n) return; \
    const uint m_cnt = min(32u, end - start); \
    const size_t row_bytes = (size_t)(k >> 8u) * (NB); \
    const size_t exp_off = (size_t)e * (size_t)n * row_bytes; \
    gate += exp_off; \
    if (GATE) up += exp_off; \
    const uint sg_m = sg >> 2u, sg_n = sg & 3u; \
    float8 a0 = 0, a1 = 0, b0 = 0, b1 = 0; \
    for (uint k0 = 0u; k0 < k; k0 += 32u) { \
        _Pragma("unroll") \
        for (uint t = 0u; t < 4u; ++t) { \
            const uint r_m = sg * 4u + t; \
            half2 h2 = (half2)(0); \
            if (r_m < m_cnt) { \
                const uint j = start + r_m; \
                const uint src_row = (GATE) ? (perm[j] >> 3u) : j; \
                h2 = convert_half2_rte(vload2(0, x + (size_t)src_row * k + k0 + 2u * lane)); \
            } \
            A_slm[r_m][2u * lane] = h2.x; \
            A_slm[r_m][2u * lane + 1u] = h2.y; \
        } \
        _Pragma("unroll") \
        for (uint t = 0u; t < 8u; ++t) { \
            const uint r_n = sg * 8u + t; \
            const uint col = n0 + r_n; \
            B_slm[lane][r_n] = (col < n) ? pair_iq(gate + (size_t)col * row_bytes, k0, (NB), lut, lane) : 0u; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        _Pragma("unroll") \
        for (uint ks = 0u; ks < 2u; ++ks) { \
            half8 u, v; \
            int8 w; \
            _Pragma("unroll") \
            for (uint r = 0u; r < 8u; ++r) { \
                u[r] = A_slm[sg_m * 16u + r][ks * 16u + lane]; \
                v[r] = A_slm[sg_m * 16u + 8u + r][ks * 16u + lane]; \
            } \
            _Pragma("unroll") \
            for (uint p = 0u; p < 8u; ++p) w[p] = (int)B_slm[ks * 8u + p][sg_n * 16u + lane]; \
            a0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(u), w, a0); \
            a1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(v), w, a1); \
        } \
        if (GATE) { \
            barrier(CLK_LOCAL_MEM_FENCE); \
            _Pragma("unroll") \
            for (uint t = 0u; t < 8u; ++t) { \
                const uint r_n = sg * 8u + t; \
                const uint col = n0 + r_n; \
                B_slm[lane][r_n] = (col < n) ? pair_iq(up + (size_t)col * row_bytes, k0, (NB), lut, lane) : 0u; \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            _Pragma("unroll") \
            for (uint ks = 0u; ks < 2u; ++ks) { \
                half8 u, v; \
                int8 z; \
                _Pragma("unroll") \
                for (uint r = 0u; r < 8u; ++r) { \
                    u[r] = A_slm[sg_m * 16u + r][ks * 16u + lane]; \
                    v[r] = A_slm[sg_m * 16u + 8u + r][ks * 16u + lane]; \
                } \
                _Pragma("unroll") \
                for (uint p = 0u; p < 8u; ++p) z[p] = (int)B_slm[ks * 8u + p][sg_n * 16u + lane]; \
                b0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(u), z, b0); \
                b1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(v), z, b1); \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    const uint col = n0 + sg_n * 16u + lane; \
    if (col < n) { \
        _Pragma("unroll") \
        for (uint r = 0u; r < 16u; ++r) { \
            const uint r_m = sg_m * 16u + r; \
            if (r_m < m_cnt) { \
                const uint j = start + r_m; \
                const uint dst = (GATE) ? j : perm[j]; \
                float g = (r < 8u) ? a0[r] : a1[r - 8u]; \
                if (GATE) g = g * (1.0f / (1.0f + exp(-g))) * ((r < 8u) ? b0[r] : b1[r - 8u]); \
                out[(size_t)dst * n + col] = g; \
            } \
        } \
    } \
 }
#define PAIR_SLM(T, B) EXPERT_SLM(gu_##T, 1, B) EXPERT_SLM(dn_##T, 0, B)
PAIR_SLM(iq3s, 110)
PAIR_SLM(iq2xxs, 66)
PAIR_SLM(iq2s, 82)
PAIR_SLM(iq2xs, 74)
PAIR_SLM(iq3xxs, 98)
PAIR_SLM(iq1m, 56)
// Neon-2: Koaleszierte 128x64x32 SLM-Kacheln für dichte XMX-Projektionen (mm_*).
// Jede Subgroup liest eine Gewichtszeile koalesziert (16 Lanes -> 32 Gewichte) und
// schreibt gepackte half2-Paare direkt in B_slm[16][65] (0 Bankkonflikte, 0 Scatter).
// 128 Zeilen je WG -> 8x weniger Gewichtstransfer & Entpacken gegenüber 16x128!
inline uint pair_q8(global const uchar *w, uint k0, uint k, uint lane) {
    global const uchar *bp = w + (size_t)(k0 >> 5u) * 34ul;
    const float d = xmx_f16(*((global const ushort *)bp));
    const ushort q16 = ((global const ushort *)(bp + 2u))[lane];
    const float2 v = (float2)((float)(char)(q16 & 0xFFu), (float)(char)(q16 >> 8u)) * d;
    return as_uint(convert_half2_rte(v));
}
inline uint pair_q45(global const uchar *w, uint k0, uint k, uint lane, uint hi) {
    global const uchar *bp = w + (size_t)(k0 >> 8u) * (144ul + (ulong)hi * 32ul);
    const uint g = (k0 >> 5u) & 7u;
    const uint4 hdr = *((global const uint4 *)bp);
    const float d = xmx_f16((ushort)(hdr.s0 & 0xFFFFu));
    const float dmin = xmx_f16((ushort)(hdr.s0 >> 16u));
    const uchar s[12] = {
        (uchar)(hdr.s1 & 0xFFu), (uchar)((hdr.s1 >> 8u) & 0xFFu),
        (uchar)((hdr.s1 >> 16u) & 0xFFu), (uchar)(hdr.s1 >> 24u),
        (uchar)(hdr.s2 & 0xFFu), (uchar)((hdr.s2 >> 8u) & 0xFFu),
        (uchar)((hdr.s2 >> 16u) & 0xFFu), (uchar)(hdr.s2 >> 24u),
        (uchar)(hdr.s3 & 0xFFu), (uchar)((hdr.s3 >> 8u) & 0xFFu),
        (uchar)((hdr.s3 >> 16u) & 0xFFu), (uchar)(hdr.s3 >> 24u)
    };
    const uint a = g < 4u ? (uint)(s[g] & 63u) : ((uint)(s[4u + g] & 15u) | (((uint)(s[g - 4u] >> 6u)) << 4u));
    const uint b = g < 4u ? (uint)(s[g + 4u] & 63u) : ((uint)(s[4u + g] >> 4u) | (((uint)(s[g] >> 6u)) << 4u));
    const ushort q16 = ((global const ushort *)(bp + 16u + hi * 32u + 32u * (g >> 1u)))[lane];
    const uint sh = 4u * (g & 1u);
    uint c0 = ((q16 & 0xFFu) >> sh) & 15u;
    uint c1 = ((q16 >> 8u) >> sh) & 15u;
    if (hi) {
        const ushort h16 = ((global const ushort *)(bp + 16u))[lane];
        c0 |= (((h16 & 0xFFu) >> g) & 1u) << 4u;
        c1 |= (((h16 >> 8u) >> g) & 1u) << 4u;
    }
    const float2 v = (float2)((float)c0, (float)c1) * (d * (float)a) - (dmin * (float)b);
    return as_uint(convert_half2_rte(v));
}
inline uint pair_q4(global const uchar *w, uint k0, uint k, uint lane) { return pair_q45(w, k0, k, lane, 0u); }
inline uint pair_q5(global const uchar *w, uint k0, uint k, uint lane) { return pair_q45(w, k0, k, lane, 1u); }
inline uint pair_q6(global const uchar *w, uint k0, uint k, uint lane) {
    global const uchar *bp = w + (size_t)(k0 >> 8u) * 210ul;
    const uint sub = (k0 >> 5u) & 7u;
    const uint h = sub >> 2u, g = sub & 3u;
    const ushort ql16 = ((global const ushort *)(bp + h * 64u + (g & 1u) * 32u))[lane];
    const ushort qh16 = ((global const ushort *)(bp + 128u + h * 32u))[lane];
    const uint lsh = 4u * (g >> 1u), hsh = 2u * g;
    const int c0 = (int)((((ql16 & 0xFFu) >> lsh) & 15u) | ((((qh16 & 0xFFu) >> hsh) & 3u) << 4u)) - 32;
    const int c1 = (int)((((ql16 >> 8u) >> lsh) & 15u) | ((((qh16 >> 8u) >> hsh) & 3u) << 4u)) - 32;
    const float sc = (float)as_char(bp[192u + sub * 2u + (lane >> 3u)]) * xmx_f16(*((global const ushort *)(bp + 208u)));
    return as_uint(convert_half2_rte((float2)((float)c0, (float)c1) * sc));
}
inline uint pair_iq4(global const uchar *w, uint k0, uint k, uint lane) {
    global const uchar *bp = w + (size_t)(k0 >> 8u) * 136ul;
    const uint g = (k0 >> 5u) & 7u;
    const uint2 hdr = *((global const uint2 *)bp);
    const float d = xmx_f16((ushort)(hdr.s0 & 0xFFFFu));
    const uint sc_h = hdr.s0 >> 16u;
    const uint sc_lb = (hdr.s1 >> (8u * (g >> 1u))) & 0xFFu;
    const uint lo = (sc_lb >> (4u * (g & 1u))) & 15u;
    const uint hi = (sc_h >> (2u * g)) & 3u;
    const float dl = d * (float)((int)(lo | (hi << 4u)) - 32);
    const ushort q16 = ((global const ushort *)(bp + 8u + g * 16u))[lane & 7u];
    const uint sh = 4u * (lane >> 3u);
    const uint c0 = ((q16 & 0xFFu) >> sh) & 15u;
    const uint c1 = ((q16 >> 8u) >> sh) & 15u;
    return as_uint(convert_half2_rte((float2)((float)iq4_table[c0], (float)iq4_table[c1]) * dl));
}
inline uint pair_bf16(global const uchar *w, uint k0, uint k, uint lane) {
    if (k0 + 2u * lane >= k) return 0u;
    const uint raw = ((global const uint *)(w + (size_t)k0 * 2ul))[lane];
    const float2 v = (float2)(as_float((raw & 0xFFFFu) << 16u), as_float(raw & 0xFFFF0000u));
    return as_uint(convert_half2_rte(v));
}
inline uint pair_fp32(global const uchar *w, uint k0, uint k, uint lane) {
    if (k0 + 2u * lane >= k) return 0u;
    const float2 v = vload2(0, (global const float *)w + k0 + 2u * lane);
    return as_uint(convert_half2_rte(v));
}

// 64x64x32 SLM-Tiled Dense XMX Fallback (für rows < 64 oder lm_head > 64 MiB, Neon-2).
#define DENSE_SLM(NAME, NB, NE, PAIR_FN) \
 SG8 kernel void prefill_##NAME(ARGS) { \
    __local half A_slm[64][34]; \
    __local uint B_slm[16][65]; \
    const uint tid = get_local_id(0); \
    const uint sg = tid >> 4u, lane = tid & 15u; \
    const uint n0 = get_group_id(0) * 64u; \
    const uint m0 = get_group_id(1) * 64u; \
    if (m0 >= rows || n0 >= n) return; \
    const size_t row_bytes = (size_t)(k / (NE)) * (NB); \
    const uint sg_m = sg >> 1u, sg_n = sg & 1u; \
    float8 c00 = 0, c01 = 0, c10 = 0, c11 = 0; \
    for (uint k0 = 0u; k0 < k; k0 += 32u) { \
        _Pragma("unroll") \
        for (uint t = 0u; t < 8u; ++t) { \
            const uint r_m = sg * 8u + t; \
            const uint row = m0 + r_m; \
            half2 h2 = (half2)(0); \
            if (row < rows && k0 + 2u * lane < k) { \
                h2 = convert_half2_rte(vload2(0, x + (size_t)row * k + k0 + 2u * lane)); \
            } \
            A_slm[r_m][2u * lane] = h2.x; \
            A_slm[r_m][2u * lane + 1u] = h2.y; \
        } \
        _Pragma("unroll") \
        for (uint t = 0u; t < 8u; ++t) { \
            const uint r_n = sg * 8u + t; \
            const uint col = n0 + r_n; \
            uint packed = 0u; \
            if (col < n) { \
                packed = PAIR_FN(gate + (size_t)col * row_bytes, k0, k, lane); \
            } \
            B_slm[lane][r_n] = packed; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        _Pragma("unroll") \
        for (uint ks = 0u; ks < 2u; ++ks) { \
            half8 u, v; \
            int8 w0, w1; \
            _Pragma("unroll") \
            for (uint r = 0u; r < 8u; ++r) { \
                u[r] = A_slm[sg_m * 16u + r][ks * 16u + lane]; \
                v[r] = A_slm[sg_m * 16u + 8u + r][ks * 16u + lane]; \
            } \
            _Pragma("unroll") \
            for (uint p = 0u; p < 8u; ++p) { \
                w0[p] = (int)B_slm[ks * 8u + p][sg_n * 32u + lane]; \
                w1[p] = (int)B_slm[ks * 8u + p][sg_n * 32u + 16u + lane]; \
            } \
            c00 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(u), w0, c00); \
            c01 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(u), w1, c01); \
            c10 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(v), w0, c10); \
            c11 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(v), w1, c11); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    const uint col0 = n0 + sg_n * 32u + lane; \
    const uint col1 = col0 + 16u; \
    _Pragma("unroll") \
    for (uint r = 0u; r < 8u; ++r) { \
        const uint r0 = m0 + sg_m * 16u + r; \
        if (r0 < rows) { \
            if (col0 < n) out[(size_t)r0 * n + col0] = c00[r]; \
            if (col1 < n) out[(size_t)r0 * n + col1] = c01[r]; \
        } \
        const uint r1 = r0 + 8u; \
        if (r1 < rows) { \
            if (col0 < n) out[(size_t)r1 * n + col0] = c10[r]; \
            if (col1 < n) out[(size_t)r1 * n + col1] = c11[r]; \
        } \
    } \
 }

// -----------------------------------------------------------------------------
// Neon-2: 2-Step Pre-Packed DPAS Dequant + ZERO-SLM ZERO-BARRIER Dual Block-Read FP16 XMX GEMM
// 1. prefill_cast_f16: x [rows, k] f32 -> x_f16 [rows, k] half (für Experten)
// 2. prefill_pack_a_f16: x [rows, k] f32 -> A_packed [ceil(rows/8), k/16, 8, 16] ushort
// 3. prefill_dequant_<ty>: W [n, k] -> B_packed [ceil(n/16), k/16, 8, 16] uint
// 4. prefill_gemm_f16_{64,128}: 0 SLM, 0 Barrieren, reine intel_sub_group_block_read + DPAS!
// -----------------------------------------------------------------------------
SG8 kernel void prefill_cast_f16(
    global const float *x,
    global half *x_f16,
    uint total_f4
) {
    const uint idx = get_global_id(0);
    if (idx < total_f4) {
        vstore4(convert_half4_rte(vload4(idx, x)), idx, x_f16);
    }
}

SG8 kernel void prefill_pack_a_f16(
    global const float *x,
    global ushort *a_packed,
    uint rows,
    uint k
) {
    const uint tid = get_local_id(0);
    const uint sg = tid >> 4u, lane = tid & 15u;
    const uint kt = get_group_id(0);
    const uint mt = get_group_id(1) * 8u + sg;
    const uint m_tiles = (rows + 7u) >> 3u;
    if (mt >= m_tiles) return;
    const uint k_tiles = k >> 4u;
    const size_t dst_base = ((size_t)mt * k_tiles + kt) * 128ul;
    const uint k_off = kt * 16u + lane;
    // Neon-2: 1x Hardware-Block-Write (256 B) statt 8x 32-B-Scalar-Stores!
    ushort8 h8;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const uint row = mt * 8u + r;
        h8[r] = (row < rows) ? as_ushort(convert_half_rte(x[(size_t)row * k + k_off])) : (ushort)0;
    }
    intel_sub_group_block_write_us8(a_packed + dst_base, h8);
}

// Neon-2: k=256 Superblock-Dequant (8x weniger WGs, 1x Superblock im L1-Cache, T_slm nur 1 KB).
#define DEQUANT_PACK(NAME, NB, NE, PAIR_FN) \
 SG8 kernel void prefill_dequant_##NAME( \
    global const uchar *w, \
    global uint *b_packed, \
    uint n, \
    uint k \
 ) { \
    __local uint T_slm[16][17]; \
    const uint tid = get_local_id(0); \
    const uint sg = tid >> 4u, lane = tid & 15u; \
    const uint nt = get_group_id(0); \
    const uint k_base = get_group_id(1) * 256u; \
    const uint k_tiles = k >> 4u; \
    const size_t row_bytes = (size_t)(k / (NE)) * (NB); \
    for (uint sub = 0u; sub < 8u; ++sub) { \
        const uint k0 = k_base + sub * 32u; \
        if (k0 >= k) break; \
        const uint kt0 = k0 >> 4u; \
        _Pragma("unroll") \
        for (uint t = 0u; t < 2u; ++t) { \
            const uint r = sg * 2u + t; \
            const uint col = nt * 16u + r; \
            T_slm[lane][r] = (col < n) ? PAIR_FN(w + (size_t)col * row_bytes, k0, k, lane) : 0u; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        b_packed[((size_t)nt * k_tiles + kt0) * 128ul + sg * 16u + lane] = T_slm[sg][lane]; \
        if (kt0 + 1u < k_tiles) { \
            b_packed[((size_t)nt * k_tiles + kt0 + 1u) * 128ul + sg * 16u + lane] = T_slm[8u + sg][lane]; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
 }
DEQUANT_PACK(q8, 34, 32, pair_q8)
DEQUANT_PACK(q5, 176, 256, pair_q5)
DEQUANT_PACK(q4, 144, 256, pair_q4)
DEQUANT_PACK(q6, 210, 256, pair_q6)
DEQUANT_PACK(iq4, 136, 256, pair_iq4)
DEQUANT_PACK(bf16, 2, 1, pair_bf16)
DEQUANT_PACK(fp32, 4, 1, pair_fp32)

// Pure FP16 XMX GEMM 64x64 (0 SLM, 0 Barrieren, Dual Block-Read, adaptiver M/N L2-Swizzle für N < 512)
SG8 kernel void prefill_gemm_f16_64(
    global const ushort *a_packed,
    global const uint *b_packed,
    global float *out,
    uint rows,
    uint k,
    uint n
) {
    const uint tid = get_local_id(0);
    const uint sg = tid >> 4u, lane = tid & 15u;
    // Neon-2: M-fast wenn B > A (n > rows), sonst N-fast damit die größere Matrix im 18-MB-L2 bleibt.
    const uint m_fast = (n > rows) ? 1u : 0u;
    const uint m0 = (m_fast ? get_group_id(0) : get_group_id(1)) * 64u;
    const uint n0 = (m_fast ? get_group_id(1) : get_group_id(0)) * 64u;
    if (m0 >= rows || n0 >= n) return;
    const uint m_tiles = (rows + 7u) >> 3u;
    const uint n_tiles = (n + 15u) >> 4u;
    const uint k_tiles = k >> 4u;
    const uint sg_m = sg >> 1u, sg_n = sg & 1u;
    const uint mt0 = (m0 >> 3u) + sg_m * 2u;
    const uint mt1 = mt0 + 1u;
    const uint nt0 = (n0 >> 4u) + sg_n * 2u;
    const uint nt1 = nt0 + 1u;
    float8 c00 = 0, c01 = 0, c10 = 0, c11 = 0;

    const size_t a0_base = (size_t)mt0 * k_tiles * 128ul;
    const size_t a1_base = (size_t)mt1 * k_tiles * 128ul;
    const size_t b0_base = (size_t)nt0 * k_tiles * 128ul;
    const size_t b1_base = (size_t)nt1 * k_tiles * 128ul;

    for (uint kt = 0u; kt < k_tiles; ++kt) {
        const size_t k_off = (size_t)kt * 128ul;
        const int8 w0 = (nt0 < n_tiles) ? as_int8(intel_sub_group_block_read8(b_packed + b0_base + k_off)) : (int8)(0);
        const int8 w1 = (nt1 < n_tiles) ? as_int8(intel_sub_group_block_read8(b_packed + b1_base + k_off)) : (int8)(0);
        const short8 u0 = (mt0 < m_tiles) ? as_short8(intel_sub_group_block_read_us8(a_packed + a0_base + k_off)) : (short8)(0);
        c00 = intel_sub_group_f16_f16_matrix_mad_k16(u0, w0, c00);
        c01 = intel_sub_group_f16_f16_matrix_mad_k16(u0, w1, c01);
        const short8 u1 = (mt1 < m_tiles) ? as_short8(intel_sub_group_block_read_us8(a_packed + a1_base + k_off)) : (short8)(0);
        c10 = intel_sub_group_f16_f16_matrix_mad_k16(u1, w0, c10);
        c11 = intel_sub_group_f16_f16_matrix_mad_k16(u1, w1, c11);
    }
    const uint col0 = n0 + sg_n * 32u + lane;
    const uint col1 = col0 + 16u;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const uint r0 = m0 + sg_m * 16u + r;
        if (r0 < rows) {
            if (col0 < n) out[(size_t)r0 * n + col0] = c00[r];
            if (col1 < n) out[(size_t)r0 * n + col1] = c01[r];
        }
        const uint r1 = r0 + 8u;
        if (r1 < rows) {
            if (col0 < n) out[(size_t)r1 * n + col0] = c10[r];
            if (col1 < n) out[(size_t)r1 * n + col1] = c11[r];
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16,1,1))) kernel void prefill_pair_8x16(
    global const ushort *a_packed, global const uint *b_packed,
    global float *out, uint rows, uint k, uint n
) {
    // One independent subgroup per output tile. K16 and FP32 sum order match the 64x64 path.
    const uint mt = get_group_id(0), nt = get_group_id(1);
    const uint col = nt * 16u + get_local_id(0);
    const uint kt_count = k >> 4u;
    float8 acc = 0;
    for (uint kt = 0; kt < kt_count; ++kt) {
        const int8 w = as_int8(intel_sub_group_block_read8(b_packed + ((size_t)nt * kt_count + kt) * 128ul));
        const short8 x = as_short8(intel_sub_group_block_read_us8(a_packed + ((size_t)mt * kt_count + kt) * 128ul));
        acc = intel_sub_group_f16_f16_matrix_mad_k16(x, w, acc);
    }
    if (col < n) {
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            const uint row = mt * 8u + j;
            if (row < rows) out[(size_t)row * n + col] = acc[j];
        }
    }
}

// Pure FP16 XMX GEMM 64x64 mit FP16-Ausgabe (spart 50% Output-Bandbreite, #159 für Opus)
SG8 kernel void prefill_gemm_f16_64_out_f16(
    global const ushort *a_packed,
    global const uint *b_packed,
    global half *out,
    uint rows,
    uint k,
    uint n
) {
    const uint tid = get_local_id(0);
    const uint sg = tid >> 4u, lane = tid & 15u;
    const uint m_fast = (n > rows) ? 1u : 0u;
    const uint m0 = (m_fast ? get_group_id(0) : get_group_id(1)) * 64u;
    const uint n0 = (m_fast ? get_group_id(1) : get_group_id(0)) * 64u;
    if (m0 >= rows || n0 >= n) return;
    const uint m_tiles = (rows + 7u) >> 3u;
    const uint n_tiles = (n + 15u) >> 4u;
    const uint k_tiles = k >> 4u;
    const uint sg_m = sg >> 1u, sg_n = sg & 1u;
    const uint mt0 = (m0 >> 3u) + sg_m * 2u;
    const uint mt1 = mt0 + 1u;
    const uint nt0 = (n0 >> 4u) + sg_n * 2u;
    const uint nt1 = nt0 + 1u;
    float8 c00 = 0, c01 = 0, c10 = 0, c11 = 0;

    const size_t a0_base = (size_t)mt0 * k_tiles * 128ul;
    const size_t a1_base = (size_t)mt1 * k_tiles * 128ul;
    const size_t b0_base = (size_t)nt0 * k_tiles * 128ul;
    const size_t b1_base = (size_t)nt1 * k_tiles * 128ul;

    for (uint kt = 0u; kt < k_tiles; ++kt) {
        const size_t k_off = (size_t)kt * 128ul;
        const int8 w0 = (nt0 < n_tiles) ? as_int8(intel_sub_group_block_read8(b_packed + b0_base + k_off)) : (int8)(0);
        const int8 w1 = (nt1 < n_tiles) ? as_int8(intel_sub_group_block_read8(b_packed + b1_base + k_off)) : (int8)(0);
        const short8 u0 = (mt0 < m_tiles) ? as_short8(intel_sub_group_block_read_us8(a_packed + a0_base + k_off)) : (short8)(0);
        c00 = intel_sub_group_f16_f16_matrix_mad_k16(u0, w0, c00);
        c01 = intel_sub_group_f16_f16_matrix_mad_k16(u0, w1, c01);
        const short8 u1 = (mt1 < m_tiles) ? as_short8(intel_sub_group_block_read_us8(a_packed + a1_base + k_off)) : (short8)(0);
        c10 = intel_sub_group_f16_f16_matrix_mad_k16(u1, w0, c10);
        c11 = intel_sub_group_f16_f16_matrix_mad_k16(u1, w1, c11);
    }
    const uint col0 = n0 + sg_n * 32u + lane;
    const uint col1 = col0 + 16u;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const uint r0 = m0 + sg_m * 16u + r;
        if (r0 < rows) {
            if (col0 < n) out[(size_t)r0 * n + col0] = convert_half_rte(c00[r]);
            if (col1 < n) out[(size_t)r0 * n + col1] = convert_half_rte(c01[r]);
        }
        const uint r1 = r0 + 8u;
        if (r1 < rows) {
            if (col0 < n) out[(size_t)r1 * n + col0] = convert_half_rte(c10[r]);
            if (col1 < n) out[(size_t)r1 * n + col1] = convert_half_rte(c11[r]);
        }
    }
}

// Pure FP16 XMX GEMM 128x64 (0 SLM, 0 Barrieren, Dual Block-Read, adaptiver M/N L2-Swizzle für N >= 512)
SG8 kernel void prefill_gemm_f16_128(
    global const ushort *a_packed,
    global const uint *b_packed,
    global float *out,
    uint rows,
    uint k,
    uint n
) {
    const uint tid = get_local_id(0);
    const uint sg = tid >> 4u, lane = tid & 15u;
    // Neon-2: M-fast wenn B > A (n > rows), sonst N-fast (z.B. hc_down N=512, rows=2048 -> A bleibt im L2!).
    const uint m_fast = (n > rows) ? 1u : 0u;
    const uint m0 = (m_fast ? get_group_id(0) : get_group_id(1)) * 128u;
    const uint n0 = (m_fast ? get_group_id(1) : get_group_id(0)) * 64u;
    if (m0 >= rows || n0 >= n) return;
    const uint m_tiles = (rows + 7u) >> 3u;
    const uint n_tiles = (n + 15u) >> 4u;
    const uint k_tiles = k >> 4u;
    const uint sg_m = sg >> 1u, sg_n = sg & 1u;
    const uint mt0 = (m0 >> 3u) + sg_m * 4u;
    const uint nt0 = (n0 >> 4u) + sg_n * 2u;
    const uint nt1 = nt0 + 1u;
    float8 c00 = 0, c01 = 0, c10 = 0, c11 = 0, c20 = 0, c21 = 0, c30 = 0, c31 = 0;

    const size_t a0_base = (size_t)mt0 * k_tiles * 128ul;
    const size_t a1_base = (size_t)(mt0 + 1u) * k_tiles * 128ul;
    const size_t a2_base = (size_t)(mt0 + 2u) * k_tiles * 128ul;
    const size_t a3_base = (size_t)(mt0 + 3u) * k_tiles * 128ul;
    const size_t b0_base = (size_t)nt0 * k_tiles * 128ul;
    const size_t b1_base = (size_t)nt1 * k_tiles * 128ul;

    for (uint kt = 0u; kt < k_tiles; ++kt) {
        const size_t k_off = (size_t)kt * 128ul;
        const int8 w0 = (nt0 < n_tiles) ? as_int8(intel_sub_group_block_read8(b_packed + b0_base + k_off)) : (int8)(0);
        const int8 w1 = (nt1 < n_tiles) ? as_int8(intel_sub_group_block_read8(b_packed + b1_base + k_off)) : (int8)(0);
        const short8 u0 = (mt0 < m_tiles) ? as_short8(intel_sub_group_block_read_us8(a_packed + a0_base + k_off)) : (short8)(0);
        c00 = intel_sub_group_f16_f16_matrix_mad_k16(u0, w0, c00);
        c01 = intel_sub_group_f16_f16_matrix_mad_k16(u0, w1, c01);
        const short8 u1 = (mt0 + 1u < m_tiles) ? as_short8(intel_sub_group_block_read_us8(a_packed + a1_base + k_off)) : (short8)(0);
        c10 = intel_sub_group_f16_f16_matrix_mad_k16(u1, w0, c10);
        c11 = intel_sub_group_f16_f16_matrix_mad_k16(u1, w1, c11);
        const short8 u2 = (mt0 + 2u < m_tiles) ? as_short8(intel_sub_group_block_read_us8(a_packed + a2_base + k_off)) : (short8)(0);
        c20 = intel_sub_group_f16_f16_matrix_mad_k16(u2, w0, c20);
        c21 = intel_sub_group_f16_f16_matrix_mad_k16(u2, w1, c21);
        const short8 u3 = (mt0 + 3u < m_tiles) ? as_short8(intel_sub_group_block_read_us8(a_packed + a3_base + k_off)) : (short8)(0);
        c30 = intel_sub_group_f16_f16_matrix_mad_k16(u3, w0, c30);
        c31 = intel_sub_group_f16_f16_matrix_mad_k16(u3, w1, c31);
    }
    const uint col0 = n0 + sg_n * 32u + lane;
    const uint col1 = col0 + 16u;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const uint r0 = m0 + sg_m * 32u + r;
        if (r0 < rows) {
            if (col0 < n) out[(size_t)r0 * n + col0] = c00[r];
            if (col1 < n) out[(size_t)r0 * n + col1] = c01[r];
        }
        const uint r1 = r0 + 8u;
        if (r1 < rows) {
            if (col0 < n) out[(size_t)r1 * n + col0] = c10[r];
            if (col1 < n) out[(size_t)r1 * n + col1] = c11[r];
        }
        const uint r2 = r0 + 16u;
        if (r2 < rows) {
            if (col0 < n) out[(size_t)r2 * n + col0] = c20[r];
            if (col1 < n) out[(size_t)r2 * n + col1] = c21[r];
        }
        const uint r3 = r0 + 24u;
        if (r3 < rows) {
            if (col0 < n) out[(size_t)r3 * n + col0] = c30[r];
            if (col1 < n) out[(size_t)r3 * n + col1] = c31[r];
        }
    }
}

// Pure FP16 XMX GEMM 128x64 mit FP16-Ausgabe (spart 64 MiB bei hc_up, #159 für Opus)
SG8 kernel void prefill_gemm_f16_128_out_f16(
    global const ushort *a_packed,
    global const uint *b_packed,
    global half *out,
    uint rows,
    uint k,
    uint n
) {
    const uint tid = get_local_id(0);
    const uint sg = tid >> 4u, lane = tid & 15u;
    const uint m_fast = (n > rows) ? 1u : 0u;
    const uint m0 = (m_fast ? get_group_id(0) : get_group_id(1)) * 128u;
    const uint n0 = (m_fast ? get_group_id(1) : get_group_id(0)) * 64u;
    if (m0 >= rows || n0 >= n) return;
    const uint m_tiles = (rows + 7u) >> 3u;
    const uint n_tiles = (n + 15u) >> 4u;
    const uint k_tiles = k >> 4u;
    const uint sg_m = sg >> 1u, sg_n = sg & 1u;
    const uint mt0 = (m0 >> 3u) + sg_m * 4u;
    const uint nt0 = (n0 >> 4u) + sg_n * 2u;
    const uint nt1 = nt0 + 1u;
    float8 c00 = 0, c01 = 0, c10 = 0, c11 = 0, c20 = 0, c21 = 0, c30 = 0, c31 = 0;

    const size_t a0_base = (size_t)mt0 * k_tiles * 128ul;
    const size_t a1_base = (size_t)(mt0 + 1u) * k_tiles * 128ul;
    const size_t a2_base = (size_t)(mt0 + 2u) * k_tiles * 128ul;
    const size_t a3_base = (size_t)(mt0 + 3u) * k_tiles * 128ul;
    const size_t b0_base = (size_t)nt0 * k_tiles * 128ul;
    const size_t b1_base = (size_t)nt1 * k_tiles * 128ul;

    for (uint kt = 0u; kt < k_tiles; ++kt) {
        const size_t k_off = (size_t)kt * 128ul;
        const int8 w0 = (nt0 < n_tiles) ? as_int8(intel_sub_group_block_read8(b_packed + b0_base + k_off)) : (int8)(0);
        const int8 w1 = (nt1 < n_tiles) ? as_int8(intel_sub_group_block_read8(b_packed + b1_base + k_off)) : (int8)(0);
        const short8 u0 = (mt0 < m_tiles) ? as_short8(intel_sub_group_block_read_us8(a_packed + a0_base + k_off)) : (short8)(0);
        c00 = intel_sub_group_f16_f16_matrix_mad_k16(u0, w0, c00);
        c01 = intel_sub_group_f16_f16_matrix_mad_k16(u0, w1, c01);
        const short8 u1 = (mt0 + 1u < m_tiles) ? as_short8(intel_sub_group_block_read_us8(a_packed + a1_base + k_off)) : (short8)(0);
        c10 = intel_sub_group_f16_f16_matrix_mad_k16(u1, w0, c10);
        c11 = intel_sub_group_f16_f16_matrix_mad_k16(u1, w1, c11);
        const short8 u2 = (mt0 + 2u < m_tiles) ? as_short8(intel_sub_group_block_read_us8(a_packed + a2_base + k_off)) : (short8)(0);
        c20 = intel_sub_group_f16_f16_matrix_mad_k16(u2, w0, c20);
        c21 = intel_sub_group_f16_f16_matrix_mad_k16(u2, w1, c21);
        const short8 u3 = (mt0 + 3u < m_tiles) ? as_short8(intel_sub_group_block_read_us8(a_packed + a3_base + k_off)) : (short8)(0);
        c30 = intel_sub_group_f16_f16_matrix_mad_k16(u3, w0, c30);
        c31 = intel_sub_group_f16_f16_matrix_mad_k16(u3, w1, c31);
    }
    const uint col0 = n0 + sg_n * 32u + lane;
    const uint col1 = col0 + 16u;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const uint r0 = m0 + sg_m * 32u + r;
        if (r0 < rows) {
            if (col0 < n) out[(size_t)r0 * n + col0] = convert_half_rte(c00[r]);
            if (col1 < n) out[(size_t)r0 * n + col1] = convert_half_rte(c01[r]);
        }
        const uint r1 = r0 + 8u;
        if (r1 < rows) {
            if (col0 < n) out[(size_t)r1 * n + col0] = convert_half_rte(c10[r]);
            if (col1 < n) out[(size_t)r1 * n + col1] = convert_half_rte(c11[r]);
        }
        const uint r2 = r0 + 16u;
        if (r2 < rows) {
            if (col0 < n) out[(size_t)r2 * n + col0] = convert_half_rte(c20[r]);
            if (col1 < n) out[(size_t)r2 * n + col1] = convert_half_rte(c21[r]);
        }
        const uint r3 = r0 + 24u;
        if (r3 < rows) {
            if (col0 < n) out[(size_t)r3 * n + col0] = convert_half_rte(c30[r]);
            if (col1 < n) out[(size_t)r3 * n + col1] = convert_half_rte(c31[r]);
        }
    }
}

// -----------------------------------------------------------------------------
// Neon-2: 2-Step Pre-Packed DPAS Dequant + ZERO-SLM ZERO-BARRIER Grouped MoE Expert GEMM
// 1. prefill_pack_expert_a_f16: sammelt x[perm[j]/8] (Gate) bzw. x[j] (Down) in
//    Experten-ausgerichtete 8x16-Kacheln A_packed [t8, k/16, 8, 16] ushort (0 SLM, 0 Barrieren).
// 2. prefill_dequant_iq_<ty>: entpackt nur aktive Experten in [256, n/16, k/16, 8, 16] uint.
// 3. prefill_expert_{gu,dn}_f16: 64x64 Pure FP16 XMX GEMM mit Dual Block-Read (0 SLM, 0 Barrieren!).
// -----------------------------------------------------------------------------
inline uint find_expert8(global const uint *offset, uint t8) {
    uint e = 0u;
    for (uint d = 128u; d; d >>= 1u) {
        if ((offset[e + d] >> 3u) + e + d <= t8) e += d;
    }
    return e;
}
inline uint find_expert64(global const uint *offset, uint tile) {
    uint e = 0u;
    for (uint d = 128u; d; d >>= 1u) {
        if ((offset[e + d] >> 6u) + e + d <= tile) e += d;
    }
    return e;
}

SG8 kernel void prefill_pack_expert_a_f16(
    global const float *x,
    global ushort *a_packed,
    global const uint *offset,
    global const uint *perm,
    uint k,
    uint total_t8,
    uint is_gate
) {
    const uint tid = get_local_id(0);
    const uint sg = tid >> 4u, lane = tid & 15u;
    const uint kt = get_group_id(0);
    const uint t8 = get_group_id(1) * 8u + sg;
    if (t8 >= total_t8) return;
    const uint e = find_expert8(offset, t8);
    const uint lo = offset[e];
    const uint start = lo + (t8 - e - (lo >> 3u)) * 8u;
    const uint end = offset[e + 1u];
    if (start >= end) return;
    const uint k_tiles = k >> 4u;
    const size_t dst_base = ((size_t)t8 * k_tiles + kt) * 128ul;
    const uint k_off = kt * 16u + lane;
    // Neon-2: 1x Hardware-Block-Write (256 B) statt 8x 32-B-Scalar-Stores!
    ushort8 h8;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        ushort h = (ushort)0;
        if (start + r < end) {
            const uint j = start + r;
            const uint src_row = is_gate ? (perm[j] >> 3u) : j;
            h = as_ushort(convert_half_rte(x[(size_t)src_row * k + k_off]));
        }
        h8[r] = h;
    }
    intel_sub_group_block_write_us8(a_packed + dst_base, h8);
}

#define DEQUANT_IQ_PACK(NAME, NB) \
 SG8 kernel void prefill_dequant_iq_##NAME( \
    global const uchar *w, \
    global uint *b_packed, \
    global const uint *offset, \
    global const uchar *lut, \
    uint n, \
    uint k \
 ) { \
    const uint e = get_group_id(2); \
    if (offset[e] == offset[e + 1u]) return; \
    __local uint T_slm[16][17]; \
    const uint tid = get_local_id(0); \
    const uint sg = tid >> 4u, lane = tid & 15u; \
    const uint nt = get_group_id(0); \
    const uint k0 = get_group_id(1) * 32u; \
    const uint n_tiles = n >> 4u; \
    const uint k_tiles = k >> 4u; \
    const uint kt0 = k0 >> 4u; \
    const size_t row_bytes = (size_t)(k >> 8u) * (NB); \
    global const uchar *we = w + (size_t)e * (size_t)n * row_bytes; \
    _Pragma("unroll") \
    for (uint t = 0u; t < 2u; ++t) { \
        const uint r = sg * 2u + t; \
        const uint col = nt * 16u + r; \
        T_slm[lane][r] = pair_iq(we + (size_t)col * row_bytes, k0, (NB), lut, lane); \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    const size_t e_base = ((size_t)e * n_tiles + nt) * k_tiles; \
    b_packed[(e_base + kt0) * 128ul + sg * 16u + lane] = T_slm[sg][lane]; \
    b_packed[(e_base + kt0 + 1u) * 128ul + sg * 16u + lane] = T_slm[8u + sg][lane]; \
 }
DEQUANT_IQ_PACK(iq3s, 110)
DEQUANT_IQ_PACK(iq2xxs, 66)
DEQUANT_IQ_PACK(iq2s, 82)
DEQUANT_IQ_PACK(iq2xs, 74)
DEQUANT_IQ_PACK(iq3xxs, 98)
DEQUANT_IQ_PACK(iq1m, 56)

// Pure FP16 Grouped Expert GEMM 64x64 (0 SLM, 0 Barrieren, Dual Block-Read!)
#define EXPERT_GEMM_F16(NAME, GATE) \
 SG8 kernel void prefill_##NAME( \
    global const ushort *a_packed, \
    global const uint *gate_packed, \
    global const uint *up_packed, \
    global float *out, \
    global const uint *offset, \
    global const uint *perm, \
    uint k, \
    uint n \
 ) { \
    const uint tid = get_local_id(0); \
    const uint sg = tid >> 4u, lane = tid & 15u; \
    const uint n0 = get_group_id(0) * 64u; \
    const uint tile = get_group_id(1); \
    const uint e = find_expert64(offset, tile); \
    const uint lo = offset[e]; \
    const uint m_tile_idx = tile - e - (lo >> 6u); \
    const uint start = lo + m_tile_idx * 64u; \
    const uint end = offset[e + 1u]; \
    if (start >= end || n0 >= n) return; \
    const uint m_cnt = min(64u, end - start); \
    const uint n_tiles = n >> 4u; \
    const uint k_tiles = k >> 4u; \
    const uint sg_m = sg >> 1u, sg_n = sg & 1u; \
    const uint t8_0 = (lo >> 3u) + e + m_tile_idx * 8u + sg_m * 2u; \
    const uint t8_1 = t8_0 + 1u; \
    const uint has_r0 = (sg_m * 16u < m_cnt) ? 1u : 0u; \
    const uint has_r1 = (sg_m * 16u + 8u < m_cnt) ? 1u : 0u; \
    const size_t a0_base = (size_t)t8_0 * k_tiles * 128ul; \
    const size_t a1_base = (size_t)t8_1 * k_tiles * 128ul; \
    const size_t e_nt0 = ((size_t)e * n_tiles + (n0 >> 4u) + sg_n * 2u) * k_tiles * 128ul; \
    const size_t e_nt1 = e_nt0 + (size_t)k_tiles * 128ul; \
    float8 a00 = 0, a01 = 0, a10 = 0, a11 = 0; \
    float8 b00 = 0, b01 = 0, b10 = 0, b11 = 0; \
    for (uint kt = 0u; kt < k_tiles; ++kt) { \
        const size_t k_off = (size_t)kt * 128ul; \
        const short8 u0 = has_r0 ? as_short8(intel_sub_group_block_read_us8(a_packed + a0_base + k_off)) : (short8)(0); \
        const short8 u1 = has_r1 ? as_short8(intel_sub_group_block_read_us8(a_packed + a1_base + k_off)) : (short8)(0); \
        const int8 w0 = as_int8(intel_sub_group_block_read8(gate_packed + e_nt0 + k_off)); \
        const int8 w1 = as_int8(intel_sub_group_block_read8(gate_packed + e_nt1 + k_off)); \
        a00 = intel_sub_group_f16_f16_matrix_mad_k16(u0, w0, a00); \
        a01 = intel_sub_group_f16_f16_matrix_mad_k16(u0, w1, a01); \
        a10 = intel_sub_group_f16_f16_matrix_mad_k16(u1, w0, a10); \
        a11 = intel_sub_group_f16_f16_matrix_mad_k16(u1, w1, a11); \
        if (GATE) { \
            const int8 z0 = as_int8(intel_sub_group_block_read8(up_packed + e_nt0 + k_off)); \
            const int8 z1 = as_int8(intel_sub_group_block_read8(up_packed + e_nt1 + k_off)); \
            b00 = intel_sub_group_f16_f16_matrix_mad_k16(u0, z0, b00); \
            b01 = intel_sub_group_f16_f16_matrix_mad_k16(u0, z1, b01); \
            b10 = intel_sub_group_f16_f16_matrix_mad_k16(u1, z0, b10); \
            b11 = intel_sub_group_f16_f16_matrix_mad_k16(u1, z1, b11); \
        } \
    } \
    const uint col0 = n0 + sg_n * 32u + lane; \
    const uint col1 = col0 + 16u; \
    _Pragma("unroll") \
    for (uint r = 0u; r < 8u; ++r) { \
        const uint r0 = sg_m * 16u + r; \
        if (r0 < m_cnt) { \
            const uint j = start + r0; \
            const uint dst = (GATE) ? j : perm[j]; \
            float g0 = a00[r], g1 = a01[r]; \
            if (GATE) { \
                g0 = g0 * (1.0f / (1.0f + exp(-g0))) * b00[r]; \
                g1 = g1 * (1.0f / (1.0f + exp(-g1))) * b01[r]; \
            } \
            out[(size_t)dst * n + col0] = g0; \
            out[(size_t)dst * n + col1] = g1; \
        } \
        const uint r1 = r0 + 8u; \
        if (r1 < m_cnt) { \
            const uint j = start + r1; \
            const uint dst = (GATE) ? j : perm[j]; \
            float g0 = a10[r], g1 = a11[r]; \
            if (GATE) { \
                g0 = g0 * (1.0f / (1.0f + exp(-g0))) * b10[r]; \
                g1 = g1 * (1.0f / (1.0f + exp(-g1))) * b11[r]; \
            } \
            out[(size_t)dst * n + col0] = g0; \
            out[(size_t)dst * n + col1] = g1; \
        } \
    } \
 }
EXPERT_GEMM_F16(expert_gu_f16, 1)
EXPERT_GEMM_F16(expert_dn_f16, 0)

// -----------------------------------------------------------------------------
// Neon-2: 2-Step Pre-Packed INT8-DPAS Dequant + ZERO-SLM ZERO-BARRIER Grouped MoE Expert GEMM
// Halbiert B_packed von 512 MiB auf 256 MiB (+32 MiB FP32-Scales) -> ~26 GiB weniger VRAM-Traffic
// über 40 Layer und nutzt 367 TOPS INT8-DPAS (intel_sub_group_i8_i8_matrix_mad_k32).
// IQ3_S/IQ2_XXS/IQ3_XXS nutzen exakte native GGUF-Int8-Codes; IQ2_S/IQ2_XS/IQ1_M nutzen
// dynamische per-32-Quantisierung in char2 (0.4% Stufung, volle FP32-Dynamik).
// -----------------------------------------------------------------------------
inline ushort pair_iq_i8(
    global const uchar *w,
    uint k0,
    uint nb,
    global const uchar *lut,
    uint lane,
    float *out_scale
) {
    global const uchar *bp = w + (size_t)(k0 >> 8u) * (ulong)nb;
    const uint g = (k0 >> 5u) & 7u;
    const uint j = lane >> 2u;    // 0..3 (8er-Untergruppe innerhalb der 32 Gewichte)
    const uint p = lane & 3u;     // 0..3 (Paar 2*p, 2*p+1 innerhalb der 8 Gewichte)
    const uint s = g * 4u + j;
    if (nb == 110u || nb == 66u || nb == 98u) {
        float scale = xmx_f16(*((global const ushort *)bp));
        uint sign_b, m0, m1;
        if (nb == 110u) {
            const uint half4 = p >> 1u, pair4 = p & 1u;
            const uint u = 2u * s + half4;
            const uint code = (uint)bp[2u + u] | ((((uint)bp[66u + g] >> (u & 7u)) & 1u) << 8u);
            sign_b = (uint)bp[74u + s];
            m0 = (uint)lut[15488u + 4u * code + 2u * pair4];
            m1 = (uint)lut[15488u + 4u * code + 2u * pair4 + 1u];
            scale *= (float)(1u + 2u * iq_nibble(bp + 106u, g));
        } else if (nb == 66u) {
            global const ushort *p16 = (global const ushort *)(bp + 6u + 8u * g);
            const uint bits = (uint)p16[0] | ((uint)p16[1] << 16u);
            sign_b = (uint)lut[(bits >> (7u * j)) & 127u];
            scale *= (0.5f + (float)(bits >> 28u)) * 0.25f;
            const uint idx = (uint)bp[2u + 8u * g + j];
            m0 = (uint)lut[128u + 8u * idx + 2u * p];
            m1 = (uint)lut[128u + 8u * idx + 2u * p + 1u];
        } else { // nb == 98u (IQ3_XXS)
            global const ushort *p16 = (global const ushort *)(bp + 66u + 4u * g);
            const uint bits = (uint)p16[0] | ((uint)p16[1] << 16u);
            sign_b = (uint)lut[(bits >> (7u * j)) & 127u];
            scale *= (0.5f + (float)(bits >> 28u)) * 0.5f;
            const uint half4 = p >> 1u, pair4 = p & 1u;
            const uint idx = (uint)bp[2u + 2u * s + half4];
            m0 = (uint)lut[14464u + 4u * idx + 2u * pair4];
            m1 = (uint)lut[14464u + 4u * idx + 2u * pair4 + 1u];
        }
        *out_scale = scale;
        const char c0 = (char)(((sign_b >> (2u * p)) & 1u) ? -(int)m0 : (int)m0);
        const char c1 = (char)(((sign_b >> (2u * p + 1u)) & 1u) ? -(int)m1 : (int)m1);
        return as_ushort((char2)(c0, c1));
    }
    // 2-Subscale-Formate (IQ1_M, IQ2_S, IQ2_XS): exakt entpacken und per-32 in int8 skalieren
    float v0, v1;
    if (nb == 56u) {
        const ulong sc64 = *((global const ulong *)(bp + 48u));
        const ushort sc0 = (ushort)(sc64 & 0xFFFFul);
        const ushort sc1 = (ushort)((sc64 >> 16u) & 0xFFFFul);
        const ushort sc2 = (ushort)((sc64 >> 32u) & 0xFFFFul);
        const ushort sc3 = (ushort)(sc64 >> 48u);
        const ushort d_bits = (ushort)((sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u) | ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u));
        const float d = xmx_f16(d_bits);
        const ushort sc_w = (ushort)((sc64 >> ((g >> 1u) * 16u)) & 0xFFFFul);
        const uint sh = 6u * (g & 1u) + ((j >= 2u) ? 3u : 0u);
        const float dl = d * (float)(2u * ((sc_w >> sh) & 7u) + 1u);
        const uint high = iq_nibble(bp + 32u, s);
        const uint idx = (uint)bp[s] + 256u * (high & 7u);
        const float delta = (high & 8u) ? -0.125f : 0.125f;
        v0 = ((float)as_char(lut[17536u + idx * 8u + 2u * p]) + delta) * dl;
        v1 = ((float)as_char(lut[17536u + idx * 8u + 2u * p + 1u]) + delta) * dl;
    } else {
        float scale = xmx_f16(*((global const ushort *)bp));
        uint sign_b, m0, m1;
        if (nb == 82u) {
            const uint idx = (uint)bp[2u + s] | ((((uint)bp[66u + g] >> (2u * j)) & 3u) << 8u);
            sign_b = (uint)bp[34u + s];
            m0 = (uint)lut[6272u + 8u * idx + 2u * p];
            m1 = (uint)lut[6272u + 8u * idx + 2u * p + 1u];
            scale *= (0.5f + (float)iq_nibble(bp + 74u, g * 2u + (j >> 1u))) * 0.25f;
        } else { // nb == 74u (IQ2_XS)
            const ushort q16 = *((global const ushort *)(bp + 2u + 2u * s));
            sign_b = (uint)lut[q16 >> 9u];
            const uint idx = (uint)(q16 & 511u);
            m0 = (uint)lut[2176u + 8u * idx + 2u * p];
            m1 = (uint)lut[2176u + 8u * idx + 2u * p + 1u];
            scale *= (0.5f + (float)iq_nibble(bp + 66u, g * 2u + (j >> 1u))) * 0.25f;
        }
        v0 = (((sign_b >> (2u * p)) & 1u) ? -scale : scale) * (float)m0;
        v1 = (((sign_b >> (2u * p + 1u)) & 1u) ? -scale : scale) * (float)m1;
    }
    const float peak = sub_group_reduce_max(fmax(fabs(v0), fabs(v1)));
    const float sc = peak / 127.0f;
    *out_scale = sc;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    return as_ushort(convert_char2_sat_rte((float2)(v0 * inv, v1 * inv)));
}

SG8 kernel void prefill_pack_expert_a_i8(
    global const float *x,
    global ushort *a_packed,
    global float *a_scale,
    global const uint *offset,
    global const uint *perm,
    uint k,
    uint total_t8,
    uint is_gate
) {
    const uint tid = get_local_id(0);
    const uint sg = tid >> 4u, lane = tid & 15u;
    const uint kt = get_group_id(0);
    const uint t8 = get_group_id(1) * 8u + sg;
    if (t8 >= total_t8) return;
    const uint e = find_expert8(offset, t8);
    const uint lo = offset[e];
    const uint start = lo + (t8 - e - (lo >> 3u)) * 8u;
    const uint end = offset[e + 1u];
    if (start >= end) return;
    const uint k_tiles = k >> 5u;
    const size_t tile_idx = (size_t)t8 * k_tiles + kt;
    const size_t dst_base = tile_idx * 128ul;
    const size_t sc_base = tile_idx * 8ul;
    const uint k_off = kt * 32u + 2u * lane;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        ushort pair = (ushort)0;
        float sc = 0.0f;
        if (start + r < end) {
            const uint j = start + r;
            const uint src_row = is_gate ? (perm[j] >> 3u) : j;
            const float2 x2 = vload2(0, x + (size_t)src_row * k + k_off);
            const float peak = sub_group_reduce_max(fmax(fabs(x2.x), fabs(x2.y)));
            sc = peak / 127.0f;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            pair = as_ushort(convert_char2_sat_rte(x2 * inv));
        }
        a_packed[dst_base + r * 16u + lane] = pair;
        if (lane == 0u) a_scale[sc_base + r] = sc;
    }
}

#define DEQUANT_IQ_I8_PACK(NAME, NB) \
 SG8 kernel void prefill_dequant_iq_i8_##NAME( \
    global const uchar *w, \
    global uint *b_packed, \
    global float *b_scale, \
    global const uint *offset, \
    global const uchar *lut, \
    uint n, \
    uint k \
 ) { \
    const uint e = get_group_id(2); \
    if (offset[e] == offset[e + 1u]) return; \
    __local uint T_slm[8][17]; \
    __local float S_slm[16]; \
    const uint tid = get_local_id(0); \
    const uint sg = tid >> 4u, lane = tid & 15u; \
    const uint nt = get_group_id(0); \
    const uint kt = get_group_id(1); \
    const uint k0 = kt * 32u; \
    const uint n_tiles = n >> 4u; \
    const uint k_tiles = k >> 5u; \
    const size_t row_bytes = (size_t)(k >> 8u) * (NB); \
    global const uchar *we = w + (size_t)e * (size_t)n * row_bytes; \
    _Pragma("unroll") \
    for (uint t = 0u; t < 2u; ++t) { \
        const uint r = sg * 2u + t; \
        const uint col = nt * 16u + r; \
        float sc = 0.0f; \
        const ushort pair = pair_iq_i8(we + (size_t)col * row_bytes, k0, (NB), lut, lane, &sc); \
        ((__local ushort *)&T_slm[lane >> 1u][r])[lane & 1u] = pair; \
        if (lane == 0u) S_slm[r] = sc; \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    const size_t e_base = ((size_t)e * n_tiles + nt) * k_tiles + kt; \
    b_packed[e_base * 128ul + sg * 16u + lane] = T_slm[sg][lane]; \
    if (sg == 0u) b_scale[e_base * 16ul + lane] = S_slm[lane]; \
 }
DEQUANT_IQ_I8_PACK(iq3s, 110)
DEQUANT_IQ_I8_PACK(iq2xxs, 66)
DEQUANT_IQ_I8_PACK(iq2s, 82)
DEQUANT_IQ_I8_PACK(iq2xs, 74)
DEQUANT_IQ_I8_PACK(iq3xxs, 98)
DEQUANT_IQ_I8_PACK(iq1m, 56)

// Pure INT8 Grouped Expert GEMM 64x64 (0 SLM, 0 Barrieren, Dual Block-Read, 367 TOPS INT8-DPAS!)
#define EXPERT_GEMM_I8(NAME, GATE) \
 SG8 kernel void prefill_##NAME( \
    global const ushort *a_packed, \
    global const float *a_scale, \
    global const uint *gate_packed, \
    global const float *gate_scale, \
    global const uint *up_packed, \
    global const float *up_scale, \
    global float *out, \
    global const uint *offset, \
    global const uint *perm, \
    uint k, \
    uint n \
 ) { \
    const uint tid = get_local_id(0); \
    const uint sg = tid >> 4u, lane = tid & 15u; \
    const uint n0 = get_group_id(0) * 64u; \
    const uint tile = get_group_id(1); \
    const uint e = find_expert64(offset, tile); \
    const uint lo = offset[e]; \
    const uint m_tile_idx = tile - e - (lo >> 6u); \
    const uint start = lo + m_tile_idx * 64u; \
    const uint end = offset[e + 1u]; \
    if (start >= end || n0 >= n) return; \
    const uint m_cnt = min(64u, end - start); \
    const uint n_tiles = n >> 4u; \
    const uint k_tiles = k >> 5u; \
    const uint sg_m = sg >> 1u, sg_n = sg & 1u; \
    const uint t8_0 = (lo >> 3u) + e + m_tile_idx * 8u + sg_m * 2u; \
    const uint t8_1 = t8_0 + 1u; \
    const uint has_r0 = (sg_m * 16u < m_cnt) ? 1u : 0u; \
    const uint has_r1 = (sg_m * 16u + 8u < m_cnt) ? 1u : 0u; \
    const size_t a0_base = (size_t)t8_0 * k_tiles * 128ul; \
    const size_t a1_base = (size_t)t8_1 * k_tiles * 128ul; \
    const size_t s0_base = (size_t)t8_0 * k_tiles * 8ul; \
    const size_t s1_base = (size_t)t8_1 * k_tiles * 8ul; \
    const size_t e_nt0_idx = ((size_t)e * n_tiles + (n0 >> 4u) + sg_n * 2u) * k_tiles; \
    const size_t e_nt1_idx = e_nt0_idx + (size_t)k_tiles; \
    float8 a00 = 0, a01 = 0, a10 = 0, a11 = 0; \
    float8 b00 = 0, b01 = 0, b10 = 0, b11 = 0; \
    for (uint kt = 0u; kt < k_tiles; ++kt) { \
        const size_t k_off = (size_t)kt * 128ul; \
        const short8 u0 = has_r0 ? as_short8(intel_sub_group_block_read_us8(a_packed + a0_base + k_off)) : (short8)(0); \
        const short8 u1 = has_r1 ? as_short8(intel_sub_group_block_read_us8(a_packed + a1_base + k_off)) : (short8)(0); \
        const float8 su0 = has_r0 ? vload8(0, a_scale + s0_base + (size_t)kt * 8ul) : (float8)(0); \
        const float8 su1 = has_r1 ? vload8(0, a_scale + s1_base + (size_t)kt * 8ul) : (float8)(0); \
        const int8 w0 = as_int8(intel_sub_group_block_read8(gate_packed + (e_nt0_idx + kt) * 128ul)); \
        const int8 w1 = as_int8(intel_sub_group_block_read8(gate_packed + (e_nt1_idx + kt) * 128ul)); \
        const float sw0 = gate_scale[(e_nt0_idx + kt) * 16ul + lane]; \
        const float sw1 = gate_scale[(e_nt1_idx + kt) * 16ul + lane]; \
        a00 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(u0, w0, (int8)0)), su0 * sw0, a00); \
        a01 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(u0, w1, (int8)0)), su0 * sw1, a01); \
        a10 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(u1, w0, (int8)0)), su1 * sw0, a10); \
        a11 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(u1, w1, (int8)0)), su1 * sw1, a11); \
        if (GATE) { \
            const int8 z0 = as_int8(intel_sub_group_block_read8(up_packed + (e_nt0_idx + kt) * 128ul)); \
            const int8 z1 = as_int8(intel_sub_group_block_read8(up_packed + (e_nt1_idx + kt) * 128ul)); \
            const float sz0 = up_scale[(e_nt0_idx + kt) * 16ul + lane]; \
            const float sz1 = up_scale[(e_nt1_idx + kt) * 16ul + lane]; \
            b00 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(u0, z0, (int8)0)), su0 * sz0, b00); \
            b01 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(u0, z1, (int8)0)), su0 * sz1, b01); \
            b10 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(u1, z0, (int8)0)), su1 * sz0, b10); \
            b11 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(u1, z1, (int8)0)), su1 * sz1, b11); \
        } \
    } \
    const uint col0 = n0 + sg_n * 32u + lane; \
    const uint col1 = col0 + 16u; \
    _Pragma("unroll") \
    for (uint r = 0u; r < 8u; ++r) { \
        const uint r0 = sg_m * 16u + r; \
        if (r0 < m_cnt) { \
            const uint j = start + r0; \
            const uint dst = (GATE) ? j : perm[j]; \
            float g0 = a00[r], g1 = a01[r]; \
            if (GATE) { \
                g0 = g0 * (1.0f / (1.0f + exp(-g0))) * b00[r]; \
                g1 = g1 * (1.0f / (1.0f + exp(-g1))) * b01[r]; \
            } \
            out[(size_t)dst * n + col0] = g0; \
            out[(size_t)dst * n + col1] = g1; \
        } \
        const uint r1 = r0 + 8u; \
        if (r1 < m_cnt) { \
            const uint j = start + r1; \
            const uint dst = (GATE) ? j : perm[j]; \
            float g0 = a10[r], g1 = a11[r]; \
            if (GATE) { \
                g0 = g0 * (1.0f / (1.0f + exp(-g0))) * b10[r]; \
                g1 = g1 * (1.0f / (1.0f + exp(-g1))) * b11[r]; \
            } \
            out[(size_t)dst * n + col0] = g0; \
            out[(size_t)dst * n + col1] = g1; \
        } \
    } \
 }
EXPERT_GEMM_I8(expert_gu_i8, 1)
EXPERT_GEMM_I8(expert_dn_i8, 0)

// -----------------------------------------------------------------------------
// Neon-2: Fused 128x64 A-Prepacked + On-The-Fly B_slm/U_slm + SLM-LUT Grouped MoE Expert GEMM (256 Threads = 16 SG16).
// 16 SGs entpacken 4 Spalten/SG, cachen das IQ-Grid-LUT einmalig im SLM (0 globale LUT-Gathers!),
// und nutzen 1x ushort-SLM-Read pro Gewichtspaar + k256-Superblock-Hoisting für d.
// -----------------------------------------------------------------------------
#define SG16 __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(256,1,1)))
inline uint find_expert128(global const uint *offset, uint tile) {
    uint e = 0u;
    for (uint d = 128u; d; d >>= 1u) {
        if ((offset[e + d] >> 7u) + e + d <= tile) e += d;
    }
    return e;
}
// Schneller SLM-LUT-Entpacker für IQ3_S/IQ3_XXS/IQ2_XXS/IQ2_XS/IQ2_S (1 ushort-SLM-Read statt 2 globalen Byte-Gathers!)
inline uint pair_iq_slm(
    global const uchar *bp,
    uint g,
    uint nb,
    __local const ushort *grid_slm,
    __local const uchar *sign_slm,
    global const uchar *lut_global,
    uint lane
) {
    const uint j = lane >> 2u;    // 0..3
    const uint p = lane & 3u;     // 0..3
    const uint s = g * 4u + j;
    if (nb == 56u) {
        const ulong sc64 = *((global const ulong *)(bp + 48u));
        const ushort sc0 = (ushort)(sc64 & 0xFFFFul);
        const ushort sc1 = (ushort)((sc64 >> 16u) & 0xFFFFul);
        const ushort sc2 = (ushort)((sc64 >> 32u) & 0xFFFFul);
        const ushort sc3 = (ushort)(sc64 >> 48u);
        const ushort d_bits = (ushort)((sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u) | ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u));
        const float d = xmx_f16(d_bits);
        const ushort sc_w = (ushort)((sc64 >> ((g >> 1u) * 16u)) & 0xFFFFul);
        const uint sh = 6u * (g & 1u) + ((j >= 2u) ? 3u : 0u);
        const float dl = d * (float)(2u * ((sc_w >> sh) & 7u) + 1u);
        const uint high = iq_nibble(bp + 32u, s);
        const uint idx = (uint)bp[s] + 256u * (high & 7u);
        const float delta = (high & 8u) ? -0.125f : 0.125f;
        const ushort m01 = ((global const ushort *)(lut_global + 17536u))[idx * 4u + p];
        const float v0 = ((float)(char)(m01 & 0xFFu) + delta) * dl;
        const float v1 = ((float)(char)(m01 >> 8u) + delta) * dl;
        return as_uint(convert_half2_rte((float2)(v0, v1)));
    }
    float scale = xmx_f16(*((global const ushort *)bp));
    uint sign_b;
    ushort m01;
    if (nb == 110u) {
        const uint half4 = p >> 1u, pair4 = p & 1u;
        const uint u = 2u * s + half4;
        const uint code = (uint)bp[2u + u] | ((((uint)bp[66u + g] >> (u & 7u)) & 1u) << 8u);
        sign_b = (uint)bp[74u + s];
        m01 = grid_slm[2u * code + pair4];
        scale *= (float)(1u + 2u * iq_nibble(bp + 106u, g));
    } else if (nb == 66u) {
        global const ushort *p16 = (global const ushort *)(bp + 6u + 8u * g);
        const uint bits = (uint)p16[0] | ((uint)p16[1] << 16u);
        sign_b = (uint)sign_slm[(bits >> (7u * j)) & 127u];
        scale *= (0.5f + (float)(bits >> 28u)) * 0.25f;
        const uint idx = (uint)bp[2u + 8u * g + j];
        m01 = grid_slm[4u * idx + p];
    } else if (nb == 82u) {
        const uint idx = (uint)bp[2u + s] | ((((uint)bp[66u + g] >> (2u * j)) & 3u) << 8u);
        sign_b = (uint)bp[34u + s];
        m01 = grid_slm[4u * idx + p];
        scale *= (0.5f + (float)iq_nibble(bp + 74u, g * 2u + (j >> 1u))) * 0.25f;
    } else if (nb == 74u) {
        const ushort q16 = *((global const ushort *)(bp + 2u + 2u * s));
        sign_b = (uint)sign_slm[q16 >> 9u];
        const uint idx = (uint)(q16 & 511u);
        m01 = grid_slm[4u * idx + p];
        scale *= (0.5f + (float)iq_nibble(bp + 66u, g * 2u + (j >> 1u))) * 0.25f;
    } else { // nb == 98u (IQ3_XXS)
        global const ushort *p16 = (global const ushort *)(bp + 66u + 4u * g);
        const uint bits = (uint)p16[0] | ((uint)p16[1] << 16u);
        sign_b = (uint)sign_slm[(bits >> (7u * j)) & 127u];
        scale *= (0.5f + (float)(bits >> 28u)) * 0.5f;
        const uint half4 = p >> 1u, pair4 = p & 1u;
        const uint idx = (uint)bp[2u + 2u * s + half4];
        m01 = grid_slm[2u * idx + pair4];
    }
    const uint m0 = (uint)(m01 & 0xFFu);
    const uint m1 = (uint)(m01 >> 8u);
    const float v0 = (((sign_b >> (2u * p)) & 1u) ? -scale : scale) * (float)m0;
    const float v1 = (((sign_b >> (2u * p + 1u)) & 1u) ? -scale : scale) * (float)m1;
    return as_uint(convert_half2_rte((float2)(v0, v1)));
}

#define LOAD_LUT_SLM(LUT_OFF, LUT_U32) \
    if (tid < 128u) sign_slm[tid] = lut[tid]; \
    for (uint li = tid; li < (LUT_U32); li += 256u) { \
        ((__local uint *)grid_slm)[li] = ((global const uint *)(lut + (LUT_OFF)))[li]; \
    } \
    barrier(CLK_LOCAL_MEM_FENCE)

#define EXPERT_FUSED_GU(NAME, NB, LUT_OFF, LUT_U32) \
 SG16 kernel void prefill_expert_fused_gu_##NAME( \
    global const ushort *a_packed, \
    global const uchar *gate, \
    global const uchar *up, \
    global float *out, \
    global ushort *mid_packed, \
    global const uint *offset, \
    global const uint *perm, \
    global const uchar *lut, \
    uint k, \
    uint n, \
    uint write_f32 \
 ) { \
    __local uint B_slm[16][65]; \
    __local uint U_slm[16][65]; \
    __local ushort grid_slm[(LUT_U32) > 0 ? (LUT_U32) * 2 : 2]; \
    __local uchar sign_slm[128]; \
    const uint tid = get_local_id(0); \
    const uint sg = tid >> 4u, lane = tid & 15u; \
    const uint n0 = get_group_id(0) * 64u; \
    const uint tile = get_group_id(1); \
    const uint e = find_expert128(offset, tile); \
    const uint lo = offset[e]; \
    const uint m_tile_idx = tile - e - (lo >> 7u); \
    const uint start = lo + m_tile_idx * 128u; \
    const uint end = offset[e + 1u]; \
    if (start >= end || n0 >= n) return; \
    LOAD_LUT_SLM(LUT_OFF, LUT_U32); \
    const uint m_cnt = min(128u, end - start); \
    const uint k_tiles = k >> 4u; \
    const uint sg_m = sg >> 1u, sg_n = sg & 1u; \
    const uint t8_0 = (lo >> 3u) + e + m_tile_idx * 16u + sg_m * 2u; \
    const uint t8_1 = t8_0 + 1u; \
    const uint has_r0 = (sg_m * 16u < m_cnt) ? 1u : 0u; \
    const uint has_r1 = (sg_m * 16u + 8u < m_cnt) ? 1u : 0u; \
    const size_t a0_base = (size_t)t8_0 * k_tiles * 128ul; \
    const size_t a1_base = (size_t)t8_1 * k_tiles * 128ul; \
    const size_t row_bytes = (size_t)(k >> 8u) * (NB); \
    const size_t exp_off = (size_t)e * (size_t)n * row_bytes; \
    gate += exp_off; \
    up += exp_off; \
    float8 a00 = 0, a01 = 0, a10 = 0, a11 = 0; \
    float8 b00 = 0, b01 = 0, b10 = 0, b11 = 0; \
    for (uint k0 = 0u; k0 < k; k0 += 32u) { \
        const size_t sb_off = (size_t)(k0 >> 8u) * (NB); \
        const uint g = (k0 >> 5u) & 7u; \
        _Pragma("unroll") \
        for (uint t = 0u; t < 4u; ++t) { \
            const uint r_n = sg * 4u + t; \
            const size_t col_off = (size_t)(n0 + r_n) * row_bytes + sb_off; \
            B_slm[lane][r_n] = pair_iq_slm(gate + col_off, g, (NB), grid_slm, sign_slm, lut, lane); \
            U_slm[lane][r_n] = pair_iq_slm(up + col_off, g, (NB), grid_slm, sign_slm, lut, lane); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (has_r0) { \
            _Pragma("unroll") \
            for (uint ks = 0u; ks < 2u; ++ks) { \
                const size_t k_off = (size_t)((k0 >> 4u) + ks) * 128ul; \
                const short8 u0 = as_short8(intel_sub_group_block_read_us8(a_packed + a0_base + k_off)); \
                int8 w0, w1, z0, z1; \
                _Pragma("unroll") \
                for (uint p = 0u; p < 8u; ++p) { \
                    w0[p] = (int)B_slm[ks * 8u + p][sg_n * 32u + lane]; \
                    w1[p] = (int)B_slm[ks * 8u + p][sg_n * 32u + 16u + lane]; \
                    z0[p] = (int)U_slm[ks * 8u + p][sg_n * 32u + lane]; \
                    z1[p] = (int)U_slm[ks * 8u + p][sg_n * 32u + 16u + lane]; \
                } \
                a00 = intel_sub_group_f16_f16_matrix_mad_k16(u0, w0, a00); \
                a01 = intel_sub_group_f16_f16_matrix_mad_k16(u0, w1, a01); \
                b00 = intel_sub_group_f16_f16_matrix_mad_k16(u0, z0, b00); \
                b01 = intel_sub_group_f16_f16_matrix_mad_k16(u0, z1, b01); \
                if (has_r1) { \
                    const short8 u1 = as_short8(intel_sub_group_block_read_us8(a_packed + a1_base + k_off)); \
                    a10 = intel_sub_group_f16_f16_matrix_mad_k16(u1, w0, a10); \
                    a11 = intel_sub_group_f16_f16_matrix_mad_k16(u1, w1, a11); \
                    b10 = intel_sub_group_f16_f16_matrix_mad_k16(u1, z0, b10); \
                    b11 = intel_sub_group_f16_f16_matrix_mad_k16(u1, z1, b11); \
                } \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    if (!has_r0) return; \
    const uint col0 = n0 + sg_n * 32u + lane; \
    const uint col1 = col0 + 16u; \
    /* Neon-2: Direktes Schreiben ins gepackte DPAS-A-Layout (mid_packed) für down -> spart pack_expert_a_f16! */ \
    ushort8 h00, h01, h10, h11; \
    _Pragma("unroll") \
    for (uint r = 0u; r < 8u; ++r) { \
        const uint r0 = sg_m * 16u + r; \
        if (r0 < m_cnt) { \
            const float g0 = a00[r] * (1.0f / (1.0f + exp(-a00[r]))) * b00[r]; \
            const float g1 = a01[r] * (1.0f / (1.0f + exp(-a01[r]))) * b01[r]; \
            h00[r] = as_ushort(convert_half_rte(g0)); \
            h01[r] = as_ushort(convert_half_rte(g1)); \
            if (write_f32) { \
                const uint dst = start + r0; \
                out[(size_t)dst * n + col0] = g0; \
                out[(size_t)dst * n + col1] = g1; \
            } \
        } else { \
            h00[r] = (ushort)0; \
            h01[r] = (ushort)0; \
        } \
        const uint r1 = r0 + 8u; \
        if (r1 < m_cnt) { \
            const float g0 = a10[r] * (1.0f / (1.0f + exp(-a10[r]))) * b10[r]; \
            const float g1 = a11[r] * (1.0f / (1.0f + exp(-a11[r]))) * b11[r]; \
            h10[r] = as_ushort(convert_half_rte(g0)); \
            h11[r] = as_ushort(convert_half_rte(g1)); \
            if (write_f32) { \
                const uint dst = start + r1; \
                out[(size_t)dst * n + col0] = g0; \
                out[(size_t)dst * n + col1] = g1; \
            } \
        } else { \
            h10[r] = (ushort)0; \
            h11[r] = (ushort)0; \
        } \
    } \
    const uint out_kt = n >> 4u; \
    const uint kt0 = (n0 >> 4u) + sg_n * 2u; \
    intel_sub_group_block_write_us8(mid_packed + ((size_t)t8_0 * out_kt + kt0) * 128ul, h00); \
    intel_sub_group_block_write_us8(mid_packed + ((size_t)t8_0 * out_kt + kt0 + 1u) * 128ul, h01); \
    if (has_r1) { \
        intel_sub_group_block_write_us8(mid_packed + ((size_t)t8_1 * out_kt + kt0) * 128ul, h10); \
        intel_sub_group_block_write_us8(mid_packed + ((size_t)t8_1 * out_kt + kt0 + 1u) * 128ul, h11); \
    } \
 }
#define EXPERT_FUSED_DN(NAME, NB, LUT_OFF, LUT_U32) \
 SG16 kernel void prefill_expert_fused_dn_##NAME( \
    global const ushort *a_packed, \
    global const uchar *gate, \
    global const uchar *up, \
    global float *out, \
    global const uint *offset, \
    global const uint *perm, \
    global const uchar *lut, \
    uint k, \
    uint n \
 ) { \
    __local uint B_slm[16][65]; \
    __local ushort grid_slm[(LUT_U32) > 0 ? (LUT_U32) * 2 : 2]; \
    __local uchar sign_slm[128]; \
    const uint tid = get_local_id(0); \
    const uint sg = tid >> 4u, lane = tid & 15u; \
    const uint n0 = get_group_id(0) * 64u; \
    const uint tile = get_group_id(1); \
    const uint e = find_expert128(offset, tile); \
    const uint lo = offset[e]; \
    const uint m_tile_idx = tile - e - (lo >> 7u); \
    const uint start = lo + m_tile_idx * 128u; \
    const uint end = offset[e + 1u]; \
    if (start >= end || n0 >= n) return; \
    LOAD_LUT_SLM(LUT_OFF, LUT_U32); \
    const uint m_cnt = min(128u, end - start); \
    const uint k_tiles = k >> 4u; \
    const uint sg_m = sg >> 1u, sg_n = sg & 1u; \
    const uint t8_0 = (lo >> 3u) + e + m_tile_idx * 16u + sg_m * 2u; \
    const uint t8_1 = t8_0 + 1u; \
    const uint has_r0 = (sg_m * 16u < m_cnt) ? 1u : 0u; \
    const uint has_r1 = (sg_m * 16u + 8u < m_cnt) ? 1u : 0u; \
    const size_t a0_base = (size_t)t8_0 * k_tiles * 128ul; \
    const size_t a1_base = (size_t)t8_1 * k_tiles * 128ul; \
    const size_t row_bytes = (size_t)(k >> 8u) * (NB); \
    const size_t exp_off = (size_t)e * (size_t)n * row_bytes; \
    gate += exp_off; \
    float8 a00 = 0, a01 = 0, a10 = 0, a11 = 0; \
    for (uint k0 = 0u; k0 < k; k0 += 32u) { \
        const size_t sb_off = (size_t)(k0 >> 8u) * (NB); \
        const uint g = (k0 >> 5u) & 7u; \
        _Pragma("unroll") \
        for (uint t = 0u; t < 4u; ++t) { \
            const uint r_n = sg * 4u + t; \
            B_slm[lane][r_n] = pair_iq_slm(gate + (size_t)(n0 + r_n) * row_bytes + sb_off, g, (NB), grid_slm, sign_slm, lut, lane); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (has_r0) { \
            _Pragma("unroll") \
            for (uint ks = 0u; ks < 2u; ++ks) { \
                const size_t k_off = (size_t)((k0 >> 4u) + ks) * 128ul; \
                const short8 u0 = as_short8(intel_sub_group_block_read_us8(a_packed + a0_base + k_off)); \
                int8 w0, w1; \
                _Pragma("unroll") \
                for (uint p = 0u; p < 8u; ++p) { \
                    w0[p] = (int)B_slm[ks * 8u + p][sg_n * 32u + lane]; \
                    w1[p] = (int)B_slm[ks * 8u + p][sg_n * 32u + 16u + lane]; \
                } \
                a00 = intel_sub_group_f16_f16_matrix_mad_k16(u0, w0, a00); \
                a01 = intel_sub_group_f16_f16_matrix_mad_k16(u0, w1, a01); \
                if (has_r1) { \
                    const short8 u1 = as_short8(intel_sub_group_block_read_us8(a_packed + a1_base + k_off)); \
                    a10 = intel_sub_group_f16_f16_matrix_mad_k16(u1, w0, a10); \
                    a11 = intel_sub_group_f16_f16_matrix_mad_k16(u1, w1, a11); \
                } \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    if (!has_r0) return; \
    const uint col0 = n0 + sg_n * 32u + lane; \
    const uint col1 = col0 + 16u; \
    _Pragma("unroll") \
    for (uint r = 0u; r < 8u; ++r) { \
        const uint r0 = sg_m * 16u + r; \
        if (r0 < m_cnt) { \
            const uint dst = perm[start + r0]; \
            out[(size_t)dst * n + col0] = a00[r]; \
            out[(size_t)dst * n + col1] = a01[r]; \
        } \
        const uint r1 = r0 + 8u; \
        if (r1 < m_cnt) { \
            const uint dst = perm[start + r1]; \
            out[(size_t)dst * n + col0] = a10[r]; \
            out[(size_t)dst * n + col1] = a11[r]; \
        } \
    } \
 }
#define EXPERT_FUSED_DN_F16(NAME, NB, LUT_OFF, LUT_U32) \
 SG16 kernel void prefill_expert_fused_dn_f16_##NAME( \
    global const ushort *a_packed, \
    global const uchar *gate, \
    global const uchar *up, \
    global half *out, \
    global const uint *offset, \
    global const uint *perm, \
    global const uchar *lut, \
    uint k, \
    uint n \
 ) { \
    __local uint B_slm[16][65]; \
    __local ushort grid_slm[(LUT_U32) > 0 ? (LUT_U32) * 2 : 2]; \
    __local uchar sign_slm[128]; \
    const uint tid = get_local_id(0); \
    const uint sg = tid >> 4u, lane = tid & 15u; \
    const uint n0 = get_group_id(0) * 64u; \
    const uint tile = get_group_id(1); \
    const uint e = find_expert128(offset, tile); \
    const uint lo = offset[e]; \
    const uint m_tile_idx = tile - e - (lo >> 7u); \
    const uint start = lo + m_tile_idx * 128u; \
    const uint end = offset[e + 1u]; \
    if (start >= end || n0 >= n) return; \
    LOAD_LUT_SLM(LUT_OFF, LUT_U32); \
    const uint m_cnt = min(128u, end - start); \
    const uint k_tiles = k >> 4u; \
    const uint sg_m = sg >> 1u, sg_n = sg & 1u; \
    const uint t8_0 = (lo >> 3u) + e + m_tile_idx * 16u + sg_m * 2u; \
    const uint t8_1 = t8_0 + 1u; \
    const uint has_r0 = (sg_m * 16u < m_cnt) ? 1u : 0u; \
    const uint has_r1 = (sg_m * 16u + 8u < m_cnt) ? 1u : 0u; \
    const size_t a0_base = (size_t)t8_0 * k_tiles * 128ul; \
    const size_t a1_base = (size_t)t8_1 * k_tiles * 128ul; \
    const size_t row_bytes = (size_t)(k >> 8u) * (NB); \
    const size_t exp_off = (size_t)e * (size_t)n * row_bytes; \
    gate += exp_off; \
    float8 a00 = 0, a01 = 0, a10 = 0, a11 = 0; \
    for (uint k0 = 0u; k0 < k; k0 += 32u) { \
        const size_t sb_off = (size_t)(k0 >> 8u) * (NB); \
        const uint g = (k0 >> 5u) & 7u; \
        _Pragma("unroll") \
        for (uint t = 0u; t < 4u; ++t) { \
            const uint r_n = sg * 4u + t; \
            B_slm[lane][r_n] = pair_iq_slm(gate + (size_t)(n0 + r_n) * row_bytes + sb_off, g, (NB), grid_slm, sign_slm, lut, lane); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (has_r0) { \
            _Pragma("unroll") \
            for (uint ks = 0u; ks < 2u; ++ks) { \
                const size_t k_off = (size_t)((k0 >> 4u) + ks) * 128ul; \
                const short8 u0 = as_short8(intel_sub_group_block_read_us8(a_packed + a0_base + k_off)); \
                int8 w0, w1; \
                _Pragma("unroll") \
                for (uint p = 0u; p < 8u; ++p) { \
                    w0[p] = (int)B_slm[ks * 8u + p][sg_n * 32u + lane]; \
                    w1[p] = (int)B_slm[ks * 8u + p][sg_n * 32u + 16u + lane]; \
                } \
                a00 = intel_sub_group_f16_f16_matrix_mad_k16(u0, w0, a00); \
                a01 = intel_sub_group_f16_f16_matrix_mad_k16(u0, w1, a01); \
                if (has_r1) { \
                    const short8 u1 = as_short8(intel_sub_group_block_read_us8(a_packed + a1_base + k_off)); \
                    a10 = intel_sub_group_f16_f16_matrix_mad_k16(u1, w0, a10); \
                    a11 = intel_sub_group_f16_f16_matrix_mad_k16(u1, w1, a11); \
                } \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    if (!has_r0) return; \
    const uint col0 = n0 + sg_n * 32u + lane; \
    const uint col1 = col0 + 16u; \
    _Pragma("unroll") \
    for (uint r = 0u; r < 8u; ++r) { \
        const uint r0 = sg_m * 16u + r; \
        if (r0 < m_cnt) { \
            const uint dst = perm[start + r0]; \
            out[(size_t)dst * n + col0] = convert_half_rte(a00[r]); \
            out[(size_t)dst * n + col1] = convert_half_rte(a01[r]); \
        } \
        const uint r1 = r0 + 8u; \
        if (r1 < m_cnt) { \
            const uint dst = perm[start + r1]; \
            out[(size_t)dst * n + col0] = convert_half_rte(a10[r]); \
            out[(size_t)dst * n + col1] = convert_half_rte(a11[r]); \
        } \
    } \
 }
#define EXPERT_FUSED_PAIR(T, B, LO, LU) EXPERT_FUSED_GU(T, B, LO, LU) EXPERT_FUSED_DN(T, B, LO, LU) EXPERT_FUSED_DN_F16(T, B, LO, LU)
EXPERT_FUSED_PAIR(iq3s, 110, 15488, 512)
EXPERT_FUSED_PAIR(iq2xxs, 66, 128, 512)
EXPERT_FUSED_PAIR(iq2s, 82, 6272, 2048)
EXPERT_FUSED_PAIR(iq2xs, 74, 2176, 1024)
EXPERT_FUSED_PAIR(iq3xxs, 98, 14464, 256)
EXPERT_FUSED_PAIR(iq1m, 56, 0, 0)
DENSE_SLM(mm_q8, 34, 32, pair_q8)
DENSE_SLM(mm_q5, 176, 256, pair_q5)
DENSE_SLM(mm_q4, 144, 256, pair_q4)
DENSE_SLM(mm_q6, 210, 256, pair_q6)
DENSE_SLM(mm_iq4, 136, 256, pair_iq4)
DENSE_SLM(mm_bf16, 2, 1, pair_bf16)
DENSE_SLM(mm_fp32, 4, 1, pair_fp32)

// INT8 activation path: one dynamic scale per 32 components. Weight codes
// remain the original signed GGUF magnitudes, with their native group scale.
inline float iqscale(global const uchar *w,uint i,uint b){
    if(b==34)return fp16le(w+(i/32)*34);
    w+=(i/256)*b;
    uint g=(i/32)%8;
    if(b==110)return fp16le(w)*(1+2*iq_nibble(w+106,g));
    return fp16le(w)*(0.5f+(float)(w[9+8*g]>>4))*0.25f;
}
inline char iqcode(global const uchar *w,uint i,uint b,global const uchar *lut){
    if(b==34)return as_char(w[(i/32)*34+2+i%32]);
    w+=(i/256)*b;
    uint g=i/32%8,s=i/8%32,j=s%4;
    uint sign,mag;
    if(b==110){
        uint u=i/4%64;
        uint code=w[2+u]+256*((w[66+g]>>(u%8))&1);
        sign=w[74+s];mag=lut[15488+4*code+i%4];
    }else{
        uint p=6+8*g;
        uint bits=u16le(w+p)|(u16le(w+p+2)<<16);
        sign=lut[(bits>>(7*j))&127];
        mag=lut[128+8*w[2+8*g+j]+i%8];
    }
    return (char)(((sign>>(i%8))&1)?-(int)mag:(int)mag);
}
#define INT(NAME,GROUPED,GATE,NB,NE) \
 SG8 kernel void prefill_##NAME(ARGS){ \
    SETUP(GROUPED,GATE,NB,NE); \
    for(uint i=0;i<k;i+=32){ \
       short8 u,v;float8 su,sv;int8 w,z; \
       _Pragma("unroll") for(uint j=0;j<16;j++){ \
         float2 x2=vload2(0,x+(size_t)src[j]*k+i+2*lane); \
         float peak=sub_group_reduce_max(fmax(fabs(x2.x),fabs(x2.y))); \
         float scale=peak/127.0f;short pair=as_short(convert_char2_sat_rte(x2/(scale>0?scale:1.0f))); \
         if(j<8){su[j]=scale;u[j]=pair;}else{sv[j-8]=scale;v[j-8]=pair;}} \
       _Pragma("unroll") for(uint j=0;j<8;j++){char4 c,d; \
         _Pragma("unroll") for(uint a=0;a<4;a++){c[a]=iqcode(gate,i+4*j+a,NB,lut);if(GATE)d[a]=iqcode(up,i+4*j+a,NB,lut);} \
         w[j]=as_int(c);if(GATE)z[j]=as_int(d);} \
       float sc=iqscale(gate,i,NB); \
       a0+=convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(u,w,(int8)0))*su*sc; \
       a1+=convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(v,w,(int8)0))*sv*sc; \
       if(GATE){sc=iqscale(up,i,NB);b0+=convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(u,z,(int8)0))*su*sc; \
               b1+=convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(v,z,(int8)0))*sv*sc;} \
    }STORE(GATE)}
INT(gu_iq3s_i8,1,1,110,256)
INT(dn_iq3s_i8,1,0,110,256)
INT(gu_iq2xxs_i8,1,1,66,256)
INT(dn_iq2xxs_i8,1,0,66,256)
INT(mm_q8_i8,0,0,34,32)

// FP32 control. Match dense.cl's reduction order with one subgroup per column.
#define CONTROL(NAME,GATE,NB) \
 SG8 kernel void prefill_##NAME##_f32(ARGS){ \
    uint lane=get_sub_group_local_id(),col=get_global_id(0)/16; \
    uint tile=get_group_id(1),e=find_expert(offset,tile),lo=offset[e]; \
    uint first=lo+16*(tile-e-lo/16),end=min(first+16,offset[e+1]); \
    if(first>=end)return; \
    size_t addr=((size_t)e*n+col)*(k/256)*NB; \
    gate+=addr;if(GATE)up+=addr; \
    for(uint start=first;start<end;start+=8){ \
        uint len=min(8u,end-start),src[8];float a[8]={0},b[8]={0}; \
        for(uint j=0;j<len;j++)src[j]=GATE?perm[start+j]/8:start+j; \
        for(uint i=lane;i<k;i+=16){ \
            float w=expert_value(gate,i,lut,NB),z=GATE?expert_value(up,i,lut,NB):0; \
            _Pragma("unroll") for(uint j=0;j<8;j++)if(j<len){ \
                float v=x[src[j]*k+i];a[j]=fma(w,v,a[j]);if(GATE)b[j]=fma(z,v,b[j]);}} \
        for(uint j=0;j<len;j++){ \
            float g=sub_group_reduce_add(a[j]); \
            if(GATE)g=g*(1.0f/(1.0f+exp(-g)))*sub_group_reduce_add(b[j]); \
            if(!lane)out[(GATE?start+j:perm[start+j])*n+col]=g;} \
    }}
#define CONTROLS(T,B) CONTROL(gu_##T,1,B) CONTROL(dn_##T,0,B)
CONTROLS(iq3s,110)
CONTROLS(iq2xxs,66)
CONTROLS(iq2s,82)
CONTROLS(iq2xs,74)
CONTROLS(iq3xxs,98)
CONTROLS(iq1m,56)

// -----------------------------------------------------------------------------
// Neon-2: Load-Time 4-Bit DPAS-B Repacking + Per-32 INT8 Activation Packer
//         für native Level-Zero-ESIMD-W4A8-Experten (367 TOPS INT8-DPAS).
// -----------------------------------------------------------------------------
// Packt FP32 x[rows, K] (über Routing-Tabelle perm/offset) in das exakte DPAS-A-Layout:
//   a_i8[t8, kt, 8][32] char   (256 B pro 8x32-Tile)
//   a_sc[t8, kt, 16]    float  ([0..7] = Scale, [8..15] = sum(a_i8) für natives u4x8 DPAS!)
// Grid: gx = K / 32, gy = total_t8 (= 256 + rows), Local: [16, 1, 1].
#define SG16_ONE __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16,1,1)))
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void prefill_pack_expert_a_w4a8(
    global const float *x,
    global char *a_i8,
    global float *a_sc,
    global const uint *offset,
    global const uint *perm,
    uint k
) {
    __local uint s_meta[10]; // [0..7]=src_row, [8]=valid_cnt (0..8), [9]=active
    const uint lane = get_sub_group_local_id();
    const uint sg_id = get_sub_group_id();
    const uint k_tiles = k >> 5u;
    const uint kt = get_group_id(0) * 16u + sg_id;
    const uint t8 = get_group_id(1);
    if (sg_id == 0u) {
        if (lane == 0u) {
            const uint e = find_expert8(offset, t8);
            const uint lo = offset[e];
            const uint start = lo + (t8 - e - (lo >> 3u)) * 8u;
            const uint end = offset[e + 1u];
            s_meta[9] = (start < end) ? 1u : 0u;
            const uint cnt = (start < end) ? min(end - start, 8u) : 0u;
            s_meta[8] = cnt;
            for (uint r = 0u; r < cnt; ++r) {
                s_meta[r] = perm[start + r] >> 3u;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s_meta[9] == 0u || kt >= k_tiles) return;
    const uint cnt = s_meta[8];
    const uint k0 = kt * 32u;
    global char *dst_i8 = a_i8 + ((size_t)t8 * k_tiles + kt) * 256ul;
    global float *dst_sc = a_sc + ((size_t)t8 * k_tiles + kt) * 16ul;
    _Pragma("unroll")
    for (uint r = 0u; r < 8u; ++r) {
        if (r < cnt) {
            const uint src_row = s_meta[r];
            const float2 v = vload2(0, x + (size_t)src_row * k + k0 + lane * 2u);
            const float mx = sub_group_reduce_max(fmax(fabs(v.x), fabs(v.y)));
            const float sc = mx * (1.0f / 127.0f);
            const float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
            const char2 q = convert_char2_sat_rte(v * inv);
            vstore2(q, 0, dst_i8 + r * 32u + lane * 2u);
            const int qsum = sub_group_reduce_add((int)q.x + (int)q.y);
            if (lane == 0u) {
                dst_sc[r] = sc;
                dst_sc[r + 8u] = (float)qsum;
            }
        } else {
            vstore2((char2)(0, 0), 0, dst_i8 + r * 32u + lane * 2u);
            if (lane == 0u) {
                dst_sc[r] = 0.0f;
                dst_sc[r + 8u] = 0.0f;
            }
        }
    }
}

// Dasselbe Ergebnis wie prefill_pack_expert_a_w4a8 in zwei Schritten: Jede Zeile von x wird einmal quantisiert statt einmal je
// gewaehltem Experten. Bei 4096 Zeilen sind das 10 MB statt 33 MB, die Gather-Lesezugriffe treffen damit den L2.
//   xq[rows, K] char, xs[rows, K/256, 16] float: [0..7] = Scale der acht 32er-Bloecke, [8..15] = ihre Quersumme.
// Gitter: (1, rows); K = 2048.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void prefill_quant_x_w4a8(global const float *x, global char *xq, global float *xs, uint k) {
    const uint lane = get_sub_group_local_id(), g = get_sub_group_id();
    if (g * 256u >= k) return;
    const size_t at = (size_t)get_group_id(1) * k + g * 256u;
    float meta = 0.0f;
    _Pragma("unroll")
    for (uint q = 0u; q < 8u; ++q) {
        const float2 v = as_float2(intel_sub_group_block_read2((global const uint *)(x + at + q * 32u)));
        const float mx = sub_group_reduce_max(fmax(fabs(v.x), fabs(v.y)));
        const float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
        const char2 c = convert_char2_sat_rte(v * inv);
        intel_sub_group_block_write_uc2((global uchar *)(xq + at + q * 32u), as_uchar2(c));
        const int sum = sub_group_reduce_add((int)c.x + (int)c.y);
        if (lane == q) meta = mx * (1.0f / 127.0f);
        if (lane == q + 8u) meta = (float)sum;
    }
    intel_sub_group_block_write((global uint *)(xs + (at >> 4u)), as_uint(meta));
}

// Verteilt xq/xs auf die 8-Zeilen-Kacheln der Experten (Layout wie prefill_pack_expert_a_w4a8). Gitter: (1, 256 + rows).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void prefill_gather_expert_a_w4a8(global const char *xq, global const float *xs, global char *a_i8, global float *a_sc,
                                         global const uint *offset, global const uint *perm, uint k) {
    const uint lane = get_sub_group_local_id(), g = get_sub_group_id(), t8 = get_group_id(1);
    if (g * 256u >= k) return;
    __local uint s_meta[9];
    if (g == 0u && lane == 0u) {
        const uint e = find_expert8(offset, t8);
        const uint lo = offset[e], start = lo + (t8 - e - (lo >> 3u)) * 8u, end = offset[e + 1u];
        const uint cnt = (start < end) ? min(end - start, 8u) : 0u;
        s_meta[8] = cnt;
        for (uint r = 0u; r < cnt; ++r) s_meta[r] = perm[start + r] >> 3u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint cnt = s_meta[8];
    if (cnt == 0u) return;
    const size_t tile = (size_t)t8 * (k >> 5u) + g * 8u;
    uint4 v[8];
    _Pragma("unroll")
    for (uint r = 0u; r < 8u; ++r) {
        float m = 0.0f;
        v[r] = (uint4)(0u);
        if (r < cnt) {
            const size_t at = (size_t)s_meta[r] * k + g * 256u;
            v[r] = intel_sub_group_block_read4((global const uint *)(xq + at));
            m = as_float(intel_sub_group_block_read((global const uint *)(xs + (at >> 4u))));
        }
        a_sc[(tile + (lane & 7u)) * 16u + r + (lane & 8u)] = m;
    }
    const uint lo = lane & 7u, hi = lo + 8u;
    global uint *dst = (global uint *)(a_i8 + tile * 256u);
#define KACHELN(c, q)                                                                                                         \
    {                                                                                                                         \
        uint4 a, b;                                                                                                           \
        _Pragma("unroll") for (uint j = 0u; j < 4u; ++j) {                                                                    \
            const uint p = v[2u * j].c, n = v[2u * j + 1u].c;                                                                 \
            a[j] = lane < 8u ? p : intel_sub_group_shuffle(n, lo);                                                            \
            b[j] = lane < 8u ? intel_sub_group_shuffle(p, hi) : n;                                                            \
        }                                                                                                                     \
        intel_sub_group_block_write4(dst + (q) * 128u, a);                                                                    \
        intel_sub_group_block_write4(dst + (q) * 128u + 64u, b);                                                              \
    }
    KACHELN(x, 0u) KACHELN(y, 1u) KACHELN(z, 2u) KACHELN(w, 3u)
#undef KACHELN
}

// GPU-Load-Time-Repacker: wandelt GGUF-Expertengewicht [E, N, K] einmalig in das
// B70-native 4-Bit-DPAS-B-VNNI-Layout um:
//   b_w4[e, nt, kt, 4, 16] uint   (256 B pro 16x32-Tile, low nibble=k 0..15, high=k 16..31)
//   b_sc[e, nt, kt, 16]    ushort (half, 1 Scale pro Spalte & 32er-K-Block)
// Grid: gx = K / 32, gy = N / 16, gz = E, Local: [16, 1, 1].
#define REPACK_W4_DPASB(NAME, NB, IS_ODD4) \
 SG16_ONE kernel void prefill_repack_w4_dpasb_##NAME( \
    global const uchar *w, \
    global const uchar *lut, \
    global uint *b_w4, \
    global ushort *b_sc, \
    uint n, \
    uint k, \
    uint suche \
 ) { \
    const uint col = get_sub_group_local_id(); \
    const uint kt = get_group_id(0); \
    const uint nt = get_group_id(1); \
    const uint e = get_group_id(2); \
    const uint n_idx = nt * 16u + col; \
    if (n_idx >= n) return; \
    const uint k_tiles = k >> 5u; \
    const uint n_tiles = n >> 4u; \
    const size_t row_bytes = (size_t)(k >> 8u) * (NB); \
    global const uchar *row = w + ((size_t)e * n + n_idx) * row_bytes; \
    const uint k0 = kt * 32u; \
    uchar q[32]; \
    float out_sc; \
    if ((NB) == 110u) { \
        /* IQ3_S: 100% verlustfrei in odd4 (w = 2*q - 15 in {-15,-13,...,+15}) */ \
        out_sc = iqscale(row, k0, 110u); \
        _Pragma("unroll") \
        for (uint i = 0u; i < 32u; ++i) { \
            int v = (int)iqcode(row, k0 + i, 110u, lut); \
            q[i] = (uchar)clamp((v + 15) >> 1, 0, 15); \
        } \
    } else if ((NB) == 66u) { \
        /* IQ2_XXS: Werte {+-8, +-25, +-43} -> odd4 {+-1, +-3, +-5} * 8.5 */ \
        out_sc = iqscale(row, k0, 66u) * 8.5f; \
        _Pragma("unroll") \
        for (uint i = 0u; i < 32u; ++i) { \
            int v = (int)iqcode(row, k0 + i, 66u, lut); \
            int av = abs(v); \
            int o = (av > 34) ? 5 : ((av > 16) ? 3 : 1); \
            if (v < 0) o = -o; \
            q[i] = (uchar)((o + 15) >> 1); \
        } \
    } else { \
        /* IQ3_XXS, IQ2_S, IQ2_XS (odd4) sowie IQ1_M (s4): exakt entpacken & optimal auf 4 Bit runden */ \
        float fv[32]; \
        float mx = 0.0f; \
        _Pragma("unroll") \
        for (uint i = 0u; i < 32u; ++i) { \
            fv[i] = expert_value(row, k0 + i, lut, (NB)); \
            mx = fmax(mx, fabs(fv[i])); \
        } \
        if (IS_ODD4) { \
            out_sc = mx * (1.0f / 15.0f); \
            float inv = (mx > 1e-12f) ? (15.0f / mx) : 0.0f; \
            _Pragma("unroll") \
            for (uint i = 0u; i < 32u; ++i) { \
                int qi = (int)rint((fv[i] * inv + 15.0f) * 0.5f); \
                q[i] = (uchar)clamp(qi, 0, 15); \
            } \
        } else { \
            out_sc = mx * (1.0f / 7.0f); \
            float inv = (mx > 1e-12f) ? (7.0f / mx) : 0.0f; \
            _Pragma("unroll") \
            for (uint i = 0u; i < 32u; ++i) { \
                int qi = (int)rint(fv[i] * inv) + 8; \
                q[i] = (uchar)clamp(qi, 1, 15); \
            } \
        } \
    } \
    /* Skala mit dem kleinsten quadratischen Fehler suchen statt max/15 bzw. max/7 (gleiches Format). */ \
    if (suche && (NB) != 110u) { \
        float fv[32]; \
        float mx = 0.0f, best = 0.0f; \
        for (uint i = 0u; i < 32u; ++i) { \
            fv[i] = expert_value(row, k0 + i, lut, (NB)); \
            mx = fmax(mx, fabs(fv[i])); \
            const float d = fv[i] - ((IS_ODD4) ? (float)(2 * (int)q[i] - 15) : (float)((int)q[i] - 8)) * out_sc; \
            best += d * d; \
        } \
        const float s0 = mx * ((IS_ODD4) ? (1.0f / 15.0f) : (1.0f / 7.0f)); \
        for (uint c = 0u; mx > 1e-12f && c < 97u; ++c) { \
            const float si = 1.0f / (s0 * (0.6f + (float)c * (1.6f / 96.0f))); \
            float qw = 0.0f, qq = 0.0f, err = 0.0f; \
            for (uint i = 0u; i < 32u; ++i) { \
                const float w4 = (IS_ODD4) ? 2.0f * clamp(rint((fv[i] * si + 15.0f) * 0.5f), 0.0f, 15.0f) - 15.0f : clamp(rint(fv[i] * si), -7.0f, 7.0f); \
                qw += w4 * fv[i]; qq += w4 * w4; \
            } \
            if (qq <= 0.0f || qw <= 0.0f) continue; \
            const float s2 = convert_float(convert_half_rte(qw / qq)); \
            for (uint i = 0u; i < 32u; ++i) { \
                const float w4 = (IS_ODD4) ? 2.0f * clamp(rint((fv[i] * si + 15.0f) * 0.5f), 0.0f, 15.0f) - 15.0f : clamp(rint(fv[i] * si), -7.0f, 7.0f); \
                const float d = fv[i] - w4 * s2; \
                err += d * d; \
            } \
            if (err < best) { \
                best = err; out_sc = s2; \
                for (uint i = 0u; i < 32u; ++i) \
                    q[i] = (IS_ODD4) ? (uchar)clamp((int)rint((fv[i] * si + 15.0f) * 0.5f), 0, 15) : (uchar)(clamp((int)rint(fv[i] * si), -7, 7) + 8); \
            } \
        } \
    } \
    /* Natives Xe2 u4-DPAS-B-VNNI-Layout: [4 p-Schritte][16 n-Spalten] uint (8 Nibbles = 8 konsekutive K) */ \
    const size_t tile_base = (((size_t)e * n_tiles + nt) * k_tiles + kt) * 64ul; \
    _Pragma("unroll") \
    for (uint p = 0u; p < 4u; ++p) { \
        uint word = 0u; \
        _Pragma("unroll") \
        for (uint j = 0u; j < 8u; ++j) { \
            word |= ((uint)q[8u * p + j] & 15u) << (4u * j); \
        } \
        b_w4[tile_base + p * 16u + col] = word; \
    } \
    b_sc[(((size_t)e * n_tiles + nt) * k_tiles + kt) * 16ul + col] = as_ushort(convert_half_rte(out_sc)); \
 }
REPACK_W4_DPASB(iq3s, 110u, 1)
REPACK_W4_DPASB(iq3xxs, 98u, 1)
REPACK_W4_DPASB(iq2s, 82u, 1)
REPACK_W4_DPASB(iq2xs, 74u, 1)
REPACK_W4_DPASB(iq2xxs, 66u, 1)
REPACK_W4_DPASB(iq1m, 56u, 0)

// -----------------------------------------------------------------------------
// Neon-2: Load-Time 8-Bit DPAS-B Repacking + Dense Per-128 INT8 Activation Packer
//         für native Level-Zero-ESIMD-W8A8-Dense-GEMM v2 (32x32-Tile, sc=128, 367 TOPS).
// -----------------------------------------------------------------------------
// Packt FP32 x[rows, k] in das exakte DPAS-A-Layout (sc = 128 -> 4x weniger Scales & WGs):
//   a_i8[mt, kt, 8][32] char  (256 B pro 8x32-Tile, kt = sg*4 .. sg*4+3)
//   a_sc[mt, sg, 8]     float (1 Scale pro Zeile & 128er-K-Block)
// Grid: gx = k / 128, gy = ceil(rows / 8), Local: [128, 1, 1].
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void prefill_pack_dense_a_w8a8(
    global const float *x,
    global char *a_i8,
    global float *a_sc,
    uint rows,
    uint k
) {
    const uint lane = get_sub_group_local_id();
    const uint sg = get_group_id(0) * 8u + get_sub_group_id();
    const uint mt = get_group_id(1);
    const uint k_tiles = k >> 5u;
    const uint sc_k = k >> 7u;
    if (sg >= sc_k) return;
    const uint k0 = sg * 128u;
    // Lane l in 0..15 liest zwei 4er-Blöcke: sub_a = l>>3 (0..1), sub_b = 2+(l>>3) (2..3), off = (l&7)*4.
    const uint sub_lo = lane >> 3u;
    const uint sub_hi = sub_lo + 2u;
    const uint in_sub = (lane & 7u) * 4u;
    global char *dst0 = a_i8 + ((size_t)mt * k_tiles + sg * 4u + sub_lo) * 256ul;
    global char *dst1 = a_i8 + ((size_t)mt * k_tiles + sg * 4u + sub_hi) * 256ul;
    global float *dst_sc = a_sc + ((size_t)mt * sc_k + sg) * 8ul;
    _Pragma("unroll")
    for (uint r = 0u; r < 8u; ++r) {
        const uint row = mt * 8u + r;
        if (row < rows) {
            global const float *xr = x + (size_t)row * k + k0;
            const float4 v0 = vload4(0, xr + sub_lo * 32u + in_sub);
            const float4 v1 = vload4(0, xr + sub_hi * 32u + in_sub);
            const float4 am = fmax(fabs(v0), fabs(v1));
            const float lmx = fmax(fmax(am.x, am.y), fmax(am.z, am.w));
            const float mx = sub_group_reduce_max(lmx);
            const float sc = mx * (1.0f / 127.0f);
            const float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
            vstore4(convert_char4_sat_rte(v0 * inv), 0, dst0 + r * 32u + in_sub);
            vstore4(convert_char4_sat_rte(v1 * inv), 0, dst1 + r * 32u + in_sub);
            if (lane == 0u) dst_sc[r] = sc;
        } else {
            vstore4((char4)(0, 0, 0, 0), 0, dst0 + r * 32u + in_sub);
            vstore4((char4)(0, 0, 0, 0), 0, dst1 + r * 32u + in_sub);
            if (lane == 0u) dst_sc[r] = 0.0f;
        }
    }
}

// GPU-Load-Time-Repacker für dichte GGUF-Gewichte [n, k] -> B70-natives W8-DPAS-B-VNNI-Layout (sc=128):
//   b_w8[nt, kt, 8, 16] uint   (512 B pro 16x32-Tile, direkt für xmx::dpas<8,8,i32,i8,i8>)
//   b_sc[nt, sg, 16]    ushort (half, 1 Scale pro Spalte & 128er-K-Block)
// Grid: gx = k / 128, gy = ceil(n / 16), Local: [16, 1, 1].
#define REPACK_W8_DPASB(NAME, NB, NE, PAIR_FN, IS_Q8) \
 SG16_ONE kernel void prefill_repack_w8_dpasb_##NAME( \
    global const uchar *w, \
    global uint *b_w8, \
    global ushort *b_sc, \
    uint n, \
    uint k \
 ) { \
    const uint col = get_sub_group_local_id(); \
    const uint sg = get_group_id(0); \
    const uint nt = get_group_id(1); \
    const uint k_tiles = k >> 5u; \
    const uint sc_k = k >> 7u; \
    const uint n_idx = nt * 16u + col; \
    const size_t sc_idx = ((size_t)nt * sc_k + sg) * 16ul + col; \
    if (n_idx >= n) { \
        for (uint sub = 0u; sub < 4u; ++sub) { \
            const size_t tile_base = ((size_t)nt * k_tiles + sg * 4u + sub) * 128ul; \
            _Pragma("unroll") \
            for (uint q = 0u; q < 8u; ++q) b_w8[tile_base + q * 16u + col] = 0u; \
        } \
        b_sc[sc_idx] = (ushort)0; \
        return; \
    } \
    const size_t row_bytes = (size_t)(k / (NE)) * (NB); \
    global const uchar *row = w + (size_t)n_idx * row_bytes; \
    float fv[128]; \
    float mx = 0.0f; \
    for (uint sub = 0u; sub < 4u; ++sub) { \
        const uint k0 = (sg * 4u + sub) * 32u; \
        _Pragma("unroll") \
        for (uint l = 0u; l < 16u; ++l) { \
            float2 f2 = convert_float2(as_half2(PAIR_FN(row, k0, k, l))); \
            fv[sub * 32u + 2u * l] = f2.x; \
            fv[sub * 32u + 2u * l + 1u] = f2.y; \
            mx = fmax(mx, fmax(fabs(f2.x), fabs(f2.y))); \
        } \
    } \
    const float sc = mx * (1.0f / 127.0f); \
    const float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f; \
    b_sc[sc_idx] = as_ushort(convert_half_rte(sc)); \
    for (uint sub = 0u; sub < 4u; ++sub) { \
        const size_t tile_base = ((size_t)nt * k_tiles + sg * 4u + sub) * 128ul; \
        _Pragma("unroll") \
        for (uint q = 0u; q < 8u; ++q) { \
            const uint base = sub * 32u + 4u * q; \
            char4 c = (char4)( \
                convert_char_sat_rte(fv[base] * inv), \
                convert_char_sat_rte(fv[base + 1u] * inv), \
                convert_char_sat_rte(fv[base + 2u] * inv), \
                convert_char_sat_rte(fv[base + 3u] * inv) \
            ); \
            b_w8[tile_base + q * 16u + col] = as_uint(c); \
        } \
    } \
 }
REPACK_W8_DPASB(q8, 34u, 32u, pair_q8, 1)
REPACK_W8_DPASB(q4, 144u, 256u, pair_q4, 0)
REPACK_W8_DPASB(q5, 176u, 256u, pair_q5, 0)
REPACK_W8_DPASB(q6, 210u, 256u, pair_q6, 0)
REPACK_W8_DPASB(iq4, 136u, 256u, pair_iq4, 0)
REPACK_W8_DPASB(bf16, 2u, 1u, pair_bf16, 0)
REPACK_W8_DPASB(fp32, 4u, 1u, pair_fp32, 0)

// -----------------------------------------------------------------------------
// Neon-2: Decode-GEMV auf B70-nativem 4-Bit-DPAS-B-Layout (Option B, #169):
// Ermöglicht Freigabe der 12,7 GiB Roh-GGUF-Experten nach dem Load-Time-Repacking.
// Ausgabe: out[rows][8][n] float in Slot-Reihenfolge (1:1 wie decode_moe_*_gemv).
// 1 SG16 (16 Lanes) berechnet 16 Ausgabespalten gleichzeitig -> 100% koaleszierte
// 64-B-Loads auf b_w4, 0 LUT, 0 SLM, 0 sub_group_reduce, exakte FP32-Aktivierungen!
// Grid: gx = n / 16, gy = 8 (Slots), gz = rows, Local: [16, 1, 1].
// -----------------------------------------------------------------------------
#define DECODE_W4_GEMV(NAME, IS_ODD4) \
 SG16_ONE kernel void prefill_decode_w4_gemv_##NAME( \
    global const uint *b_w4, \
    global const ushort *b_sc, \
    global const float *x, \
    global const uint *top_ids, \
    global float *out, \
    uint n, \
    uint k, \
    uint act_per_expert \
 ) { \
    const uint col_in_tile = get_sub_group_local_id(); \
    const uint nt = get_group_id(0); \
    const uint slot = get_group_id(1); \
    const uint row = get_group_id(2); \
    const uint col = nt * 16u + col_in_tile; \
    if (col >= n) return; \
    const uint rs = row * 8u + slot; \
    const uint e = top_ids[rs]; \
    const uint k_tiles = k >> 5u; \
    const uint n_tiles = n >> 4u; \
    const size_t w_base = ((size_t)e * n_tiles + nt) * k_tiles * 64ul; \
    const size_t sc_base = ((size_t)e * n_tiles + nt) * k_tiles * 16ul; \
    global const float *xr = x + (size_t)(act_per_expert ? rs : row) * k; \
    float acc = 0.0f; \
    for (uint kt = 0u; kt < k_tiles; ++kt) { \
        const float sc = xmx_f16(b_sc[sc_base + (size_t)kt * 16ul + col_in_tile]); \
        const uint k0 = kt * 32u; \
        float dot = 0.0f; \
        _Pragma("unroll") \
        for (uint p = 0u; p < 4u; ++p) { \
            const uint u = b_w4[w_base + (size_t)kt * 64ul + p * 16u + col_in_tile]; \
            const float4 x0 = vload4(0, xr + k0 + 8u * p); \
            const float4 x1 = vload4(0, xr + k0 + 8u * p + 4u); \
            if (IS_ODD4) { \
                const float w0 = (float)((int)((u & 15u) << 1u) - 15); \
                const float w1 = (float)((int)(((u >> 4u) & 15u) << 1u) - 15); \
                const float w2 = (float)((int)(((u >> 8u) & 15u) << 1u) - 15); \
                const float w3 = (float)((int)(((u >> 12u) & 15u) << 1u) - 15); \
                const float z0 = (float)((int)(((u >> 16u) & 15u) << 1u) - 15); \
                const float z1 = (float)((int)(((u >> 20u) & 15u) << 1u) - 15); \
                const float z2 = (float)((int)(((u >> 24u) & 15u) << 1u) - 15); \
                const float z3 = (float)((int)(((u >> 28u) & 15u) << 1u) - 15); \
                dot = fma(w0, x0.x, fma(w1, x0.y, fma(w2, x0.z, fma(w3, x0.w, dot)))); \
                dot = fma(z0, x1.x, fma(z1, x1.y, fma(z2, x1.z, fma(z3, x1.w, dot)))); \
            } else { \
                const float w0 = (float)((int)(u & 15u) - 8); \
                const float w1 = (float)((int)((u >> 4u) & 15u) - 8); \
                const float w2 = (float)((int)((u >> 8u) & 15u) - 8); \
                const float w3 = (float)((int)((u >> 12u) & 15u) - 8); \
                const float z0 = (float)((int)((u >> 16u) & 15u) - 8); \
                const float z1 = (float)((int)((u >> 20u) & 15u) - 8); \
                const float z2 = (float)((int)((u >> 24u) & 15u) - 8); \
                const float z3 = (float)((int)((u >> 28u) & 15u) - 8); \
                dot = fma(w0, x0.x, fma(w1, x0.y, fma(w2, x0.z, fma(w3, x0.w, dot)))); \
                dot = fma(z0, x1.x, fma(z1, x1.y, fma(z2, x1.z, fma(z3, x1.w, dot)))); \
            } \
        } \
        acc = fma(dot, sc, acc); \
    } \
    out[(size_t)rs * n + col] = acc; \
 }
DECODE_W4_GEMV(odd4, 1)
DECODE_W4_GEMV(s4, 0)

// -----------------------------------------------------------------------------
// Neon: Fusionierte Decode-W4-MoE-GEMV-Kernel (Option B, bit-exakt zu 5 Einzelstarts):
// 1. prefill_decode_w4_gu_swiglu_*: Gate + Up + SwiGLU in 1 Start (-80 Starts/Schritt, liest x 1x!).
//    Grid: [n/16, 8, rows], Local: [16, 1, 1]. Ausgabe: mid[rows][8][n] = silu(gate)*up.
// 2. prefill_decode_w4_down_combine_*: Down + 8-Experten-Combine (+ optional shared_w*so) in 1 Start
//    (-40 Starts/Schritt, 0 DRAM-Zwischenpuffer eo[8][2048]!).
//    Grid: [n/16, rows, 1], Local: [16, 8, 1] (8 SG16/WG, slot = lid_y = 0..7).
// -----------------------------------------------------------------------------
#define DECODE_W4_UNPACK_DOT(U, X0, X1, IS_ODD4, DOT) do { \
    if (IS_ODD4) { \
        const float w0 = (float)((int)(((U) & 15u) << 1u) - 15); \
        const float w1 = (float)((int)((((U) >> 4u) & 15u) << 1u) - 15); \
        const float w2 = (float)((int)((((U) >> 8u) & 15u) << 1u) - 15); \
        const float w3 = (float)((int)((((U) >> 12u) & 15u) << 1u) - 15); \
        const float z0 = (float)((int)((((U) >> 16u) & 15u) << 1u) - 15); \
        const float z1 = (float)((int)((((U) >> 20u) & 15u) << 1u) - 15); \
        const float z2 = (float)((int)((((U) >> 24u) & 15u) << 1u) - 15); \
        const float z3 = (float)((int)((((U) >> 28u) & 15u) << 1u) - 15); \
        (DOT) = fma(w0, (X0).x, fma(w1, (X0).y, fma(w2, (X0).z, fma(w3, (X0).w, (DOT))))); \
        (DOT) = fma(z0, (X1).x, fma(z1, (X1).y, fma(z2, (X1).z, fma(z3, (X1).w, (DOT))))); \
    } else { \
        const float w0 = (float)((int)((U) & 15u) - 8); \
        const float w1 = (float)((int)(((U) >> 4u) & 15u) - 8); \
        const float w2 = (float)((int)(((U) >> 8u) & 15u) - 8); \
        const float w3 = (float)((int)(((U) >> 12u) & 15u) - 8); \
        const float z0 = (float)((int)(((U) >> 16u) & 15u) - 8); \
        const float z1 = (float)((int)(((U) >> 20u) & 15u) - 8); \
        const float z2 = (float)((int)(((U) >> 24u) & 15u) - 8); \
        const float z3 = (float)((int)(((U) >> 28u) & 15u) - 8); \
        (DOT) = fma(w0, (X0).x, fma(w1, (X0).y, fma(w2, (X0).z, fma(w3, (X0).w, (DOT))))); \
        (DOT) = fma(z0, (X1).x, fma(z1, (X1).y, fma(z2, (X1).z, fma(z3, (X1).w, (DOT))))); \
    } \
} while (0)

#define DECODE_W4_FAST_DOT(U, X0, X1, DOT) do { \
    (DOT) = fma((float)((U) & 15u), (X0).x, \
            fma((float)(((U) >> 4u) & 15u), (X0).y, \
            fma((float)(((U) >> 8u) & 15u), (X0).z, \
            fma((float)(((U) >> 12u) & 15u), (X0).w, (DOT))))); \
    (DOT) = fma((float)(((U) >> 16u) & 15u), (X1).x, \
            fma((float)(((U) >> 20u) & 15u), (X1).y, \
            fma((float)(((U) >> 24u) & 15u), (X1).z, \
            fma((float)(((U) >> 28u) & 15u), (X1).w, (DOT))))); \
} while (0)

#define DECODE_W4_GU_SWIGLU(NAME, IS_ODD4) \
 __attribute__((intel_reqd_sub_group_size(16))) \
 __attribute__((reqd_work_group_size(16, 4, 1))) \
 kernel void prefill_decode_w4_gu_swiglu_##NAME( \
    global const uint *g_w4, \
    global const ushort *g_sc, \
    global const uint *u_w4, \
    global const ushort *u_sc, \
    global const float *x, \
    global const uint *top_ids, \
    global float *mid, \
    uint n, \
    uint k \
 ) { \
    __local float smem_g[4][16]; \
    __local float smem_u[4][16]; \
    const uint col_in_tile = get_local_id(0); \
    const uint ks = get_local_id(1); \
    const uint nt = get_group_id(0); \
    const uint slot = get_group_id(1); \
    const uint row = get_group_id(2); \
    const uint col = nt * 16u + col_in_tile; \
    const uint rs = row * 8u + slot; \
    const uint e = top_ids[rs]; \
    const uint k_tiles = k >> 5u; \
    const uint n_tiles = n >> 4u; \
    const uint kt_per = (k_tiles + 3u) >> 2u; \
    const uint kt_start = ks * kt_per; \
    const uint kt_end = min(kt_start + kt_per, k_tiles); \
    const size_t w_base = ((size_t)e * n_tiles + nt) * k_tiles * 64ul; \
    const size_t sc_base = ((size_t)e * n_tiles + nt) * k_tiles * 16ul; \
    global const float *xr = x + (size_t)row * k; \
    float acc_g = 0.0f, acc_u = 0.0f; \
    for (uint kt = kt_start; kt < kt_end; ++kt) { \
        const size_t w0 = w_base + (size_t)kt * 64ul + col_in_tile; \
        const float scg = xmx_f16(g_sc[sc_base + (size_t)kt * 16ul + col_in_tile]); \
        const float scu = xmx_f16(u_sc[sc_base + (size_t)kt * 16ul + col_in_tile]); \
        const uint ug0 = g_w4[w0], ug1 = g_w4[w0 + 16u], ug2 = g_w4[w0 + 32u], ug3 = g_w4[w0 + 48u]; \
        const uint uu0 = u_w4[w0], uu1 = u_w4[w0 + 16u], uu2 = u_w4[w0 + 32u], uu3 = u_w4[w0 + 48u]; \
        const uint k0 = kt * 32u; \
        const float4 x0 = vload4(0, xr + k0); \
        const float4 x1 = vload4(0, xr + k0 + 4u); \
        const float4 x2 = vload4(0, xr + k0 + 8u); \
        const float4 x3 = vload4(0, xr + k0 + 12u); \
        const float4 x4 = vload4(0, xr + k0 + 16u); \
        const float4 x5 = vload4(0, xr + k0 + 20u); \
        const float4 x6 = vload4(0, xr + k0 + 24u); \
        const float4 x7 = vload4(0, xr + k0 + 28u); \
        const float4 xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7); \
        const float sum_x = (xs.x + xs.y) + (xs.z + xs.w); \
        float dg = 0.0f, du = 0.0f; \
        DECODE_W4_FAST_DOT(ug0, x0, x1, dg); \
        DECODE_W4_FAST_DOT(ug1, x2, x3, dg); \
        DECODE_W4_FAST_DOT(ug2, x4, x5, dg); \
        DECODE_W4_FAST_DOT(ug3, x6, x7, dg); \
        DECODE_W4_FAST_DOT(uu0, x0, x1, du); \
        DECODE_W4_FAST_DOT(uu1, x2, x3, du); \
        DECODE_W4_FAST_DOT(uu2, x4, x5, du); \
        DECODE_W4_FAST_DOT(uu3, x6, x7, du); \
        if (IS_ODD4) { \
            acc_g = fma(fma(2.0f, dg, -15.0f * sum_x), scg, acc_g); \
            acc_u = fma(fma(2.0f, du, -15.0f * sum_x), scu, acc_u); \
        } else { \
            acc_g = fma(fma(-8.0f, sum_x, dg), scg, acc_g); \
            acc_u = fma(fma(-8.0f, sum_x, du), scu, acc_u); \
        } \
    } \
    smem_g[ks][col_in_tile] = acc_g; \
    smem_u[ks][col_in_tile] = acc_u; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (ks == 0u && col < n) { \
        const float g_tot = (smem_g[0][col_in_tile] + smem_g[1][col_in_tile]) + (smem_g[2][col_in_tile] + smem_g[3][col_in_tile]); \
        const float u_tot = (smem_u[0][col_in_tile] + smem_u[1][col_in_tile]) + (smem_u[2][col_in_tile] + smem_u[3][col_in_tile]); \
        mid[(size_t)rs * n + col] = (g_tot / (1.0f + exp(-g_tot))) * u_tot; \
    } \
 }
DECODE_W4_GU_SWIGLU(odd4, 1)
DECODE_W4_GU_SWIGLU(s4, 0)

// 1-SG16-Pfad für rows >= 4 (B4..B8): GPU ist über [n/16, 8, rows] bereits voll belegt,
// spart 4× Subgruppen + SLM-Barriere und behält 4× Load-Hoisting + sum_x-Entpackung!
#define DECODE_W4_GU_SWIGLU_B4(NAME, IS_ODD4) \
 SG16_ONE kernel void prefill_decode_w4_gu_swiglu_b4_##NAME( \
    global const uint *g_w4, \
    global const ushort *g_sc, \
    global const uint *u_w4, \
    global const ushort *u_sc, \
    global const float *x, \
    global const uint *top_ids, \
    global float *mid, \
    uint n, \
    uint k \
 ) { \
    const uint col_in_tile = get_sub_group_local_id(); \
    const uint nt = get_group_id(0); \
    const uint slot = get_group_id(1); \
    const uint row = get_group_id(2); \
    const uint col = nt * 16u + col_in_tile; \
    if (col >= n) return; \
    const uint rs = row * 8u + slot; \
    const uint e = top_ids[rs]; \
    const uint k_tiles = k >> 5u; \
    const uint n_tiles = n >> 4u; \
    const uint kt_per = (k_tiles + 3u) >> 2u; \
    const size_t w_base = ((size_t)e * n_tiles + nt) * k_tiles * 64ul; \
    const size_t sc_base = ((size_t)e * n_tiles + nt) * k_tiles * 16ul; \
    global const float *xr = x + (size_t)row * k; \
    float sg[4] = {0.0f, 0.0f, 0.0f, 0.0f}; \
    float su[4] = {0.0f, 0.0f, 0.0f, 0.0f}; \
    _Pragma("unroll") \
    for (uint ks = 0u; ks < 4u; ++ks) { \
        const uint kt_start = ks * kt_per; \
        const uint kt_end = min(kt_start + kt_per, k_tiles); \
        float acc_g = 0.0f, acc_u = 0.0f; \
        for (uint kt = kt_start; kt < kt_end; ++kt) { \
            const size_t w0 = w_base + (size_t)kt * 64ul + col_in_tile; \
            const float scg = xmx_f16(g_sc[sc_base + (size_t)kt * 16ul + col_in_tile]); \
            const float scu = xmx_f16(u_sc[sc_base + (size_t)kt * 16ul + col_in_tile]); \
            const uint ug0 = g_w4[w0], ug1 = g_w4[w0 + 16u], ug2 = g_w4[w0 + 32u], ug3 = g_w4[w0 + 48u]; \
            const uint uu0 = u_w4[w0], uu1 = u_w4[w0 + 16u], uu2 = u_w4[w0 + 32u], uu3 = u_w4[w0 + 48u]; \
            const uint k0 = kt * 32u; \
            const float4 x0 = vload4(0, xr + k0); \
            const float4 x1 = vload4(0, xr + k0 + 4u); \
            const float4 x2 = vload4(0, xr + k0 + 8u); \
            const float4 x3 = vload4(0, xr + k0 + 12u); \
            const float4 x4 = vload4(0, xr + k0 + 16u); \
            const float4 x5 = vload4(0, xr + k0 + 20u); \
            const float4 x6 = vload4(0, xr + k0 + 24u); \
            const float4 x7 = vload4(0, xr + k0 + 28u); \
            const float4 xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7); \
            const float sum_x = (xs.x + xs.y) + (xs.z + xs.w); \
            float dg = 0.0f, du = 0.0f; \
            DECODE_W4_FAST_DOT(ug0, x0, x1, dg); \
            DECODE_W4_FAST_DOT(ug1, x2, x3, dg); \
            DECODE_W4_FAST_DOT(ug2, x4, x5, dg); \
            DECODE_W4_FAST_DOT(ug3, x6, x7, dg); \
            DECODE_W4_FAST_DOT(uu0, x0, x1, du); \
            DECODE_W4_FAST_DOT(uu1, x2, x3, du); \
            DECODE_W4_FAST_DOT(uu2, x4, x5, du); \
            DECODE_W4_FAST_DOT(uu3, x6, x7, du); \
            if (IS_ODD4) { \
                acc_g = fma(fma(2.0f, dg, -15.0f * sum_x), scg, acc_g); \
                acc_u = fma(fma(2.0f, du, -15.0f * sum_x), scu, acc_u); \
            } else { \
                acc_g = fma(fma(-8.0f, sum_x, dg), scg, acc_g); \
                acc_u = fma(fma(-8.0f, sum_x, du), scu, acc_u); \
            } \
        } \
        sg[ks] = acc_g; \
        su[ks] = acc_u; \
    } \
    const float g_tot = (sg[0] + sg[1]) + (sg[2] + sg[3]); \
    const float u_tot = (su[0] + su[1]) + (su[2] + su[3]); \
    mid[(size_t)rs * n + col] = (g_tot / (1.0f + exp(-g_tot))) * u_tot; \
 }
DECODE_W4_GU_SWIGLU_B4(odd4, 1)
DECODE_W4_GU_SWIGLU_B4(s4, 0)

// ============================================================================
// Neon (Hebel #553-1): B4..B16 W4-Experten-Paarbildung (0 ULP bitgleich zu B4!)
//   1. `prefill_decode_w4_pair_routes`: 1 SIMD16-SG paart `rows*8` (<= 128) Experten-
//      Zuweisungen nach Experten-ID (0..255) in `pair_buf`:
//      pair_buf[0] = n_tasks, pair_buf[1+t] = rs0 | (rs1 << 8) | (e << 16) (rs1=0xff: einzeln).
//   2. `prefill_decode_w4_gu_swiglu_paired_*`: lädt Gate+Up-W4-Gewichte bei Paaren 1x,
//      rechnet 2 unabhängige Zeilen (xr0, xr1) mit identischer 4-Viertel-Reduktion -> 0 ULP!
// ============================================================================
SG16_ONE kernel void prefill_decode_w4_pair_routes(
    global const uint *top_ids,
    global uint *pair_buf,
    uint rows
) {
    __local uint pending[256];
    const uint lane = get_sub_group_local_id();
    for (uint e = lane; e < 256u; e += 16u) pending[e] = 0xffu;
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);

    uint cnt = 0u;
    if (lane == 0u) {
        const uint total = rows * 8u;
        for (uint rs = 0u; rs < total; ++rs) {
            const uint e = top_ids[rs] & 0xffu;
            const uint prev = pending[e];
            if (prev == 0xffu) {
                pending[e] = rs;
            } else {
                pair_buf[1u + cnt] = prev | (rs << 8u) | (e << 16u);
                cnt += 1u;
                pending[e] = 0xffu;
            }
        }
    }
    cnt = sub_group_broadcast(cnt, 0u);
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);

    for (uint e0 = 0u; e0 < 256u; e0 += 16u) {
        const uint e = e0 + lane;
        const uint rs = pending[e];
        const uint has = (rs != 0xffu) ? 1u : 0u;
        const uint off = sub_group_scan_exclusive_add(has);
        if (has) pair_buf[1u + cnt + off] = rs | (0xffu << 8u) | (e << 16u);
        cnt += sub_group_reduce_add(has);
    }
    if (lane == 0u) pair_buf[0] = cnt;
}

#define DECODE_W4_GU_SWIGLU_PAIRED(NAME, IS_ODD4) \
 SG16_ONE kernel void prefill_decode_w4_gu_swiglu_paired_##NAME( \
    global const uint *g_w4, \
    global const ushort *g_sc, \
    global const uint *u_w4, \
    global const ushort *u_sc, \
    global const float *x, \
    global const uint *pair_buf, \
    global float *mid, \
    uint n, \
    uint k \
 ) { \
    const uint col_in_tile = get_sub_group_local_id(); \
    const uint nt = get_group_id(0); \
    const uint t = get_group_id(1); \
    const uint col = nt * 16u + col_in_tile; \
    if (col >= n || t >= pair_buf[0]) return; \
    const uint desc = pair_buf[1u + t]; \
    const uint rs0 = desc & 0xffu; \
    const uint rs1 = (desc >> 8u) & 0xffu; \
    const uint e = (desc >> 16u) & 0xffu; \
    const uint k_tiles = k >> 5u; \
    const uint n_tiles = n >> 4u; \
    const uint kt_per = (k_tiles + 3u) >> 2u; \
    const size_t w_base = ((size_t)e * n_tiles + nt) * k_tiles * 64ul; \
    const size_t sc_base = ((size_t)e * n_tiles + nt) * k_tiles * 16ul; \
    global const float *xr0 = x + (size_t)(rs0 >> 3u) * k; \
    if (rs1 == 0xffu) { \
        float sg[4] = {0.0f, 0.0f, 0.0f, 0.0f}; \
        float su[4] = {0.0f, 0.0f, 0.0f, 0.0f}; \
        _Pragma("unroll") \
        for (uint ks = 0u; ks < 4u; ++ks) { \
            const uint kt_start = ks * kt_per; \
            const uint kt_end = min(kt_start + kt_per, k_tiles); \
            float acc_g = 0.0f, acc_u = 0.0f; \
            for (uint kt = kt_start; kt < kt_end; ++kt) { \
                const size_t w0 = w_base + (size_t)kt * 64ul + col_in_tile; \
                const float scg = xmx_f16(g_sc[sc_base + (size_t)kt * 16ul + col_in_tile]); \
                const float scu = xmx_f16(u_sc[sc_base + (size_t)kt * 16ul + col_in_tile]); \
                const uint ug0 = g_w4[w0], ug1 = g_w4[w0 + 16u], ug2 = g_w4[w0 + 32u], ug3 = g_w4[w0 + 48u]; \
                const uint uu0 = u_w4[w0], uu1 = u_w4[w0 + 16u], uu2 = u_w4[w0 + 32u], uu3 = u_w4[w0 + 48u]; \
                const uint k0 = kt * 32u; \
                const float4 x0 = vload4(0, xr0 + k0); \
                const float4 x1 = vload4(0, xr0 + k0 + 4u); \
                const float4 x2 = vload4(0, xr0 + k0 + 8u); \
                const float4 x3 = vload4(0, xr0 + k0 + 12u); \
                const float4 x4 = vload4(0, xr0 + k0 + 16u); \
                const float4 x5 = vload4(0, xr0 + k0 + 20u); \
                const float4 x6 = vload4(0, xr0 + k0 + 24u); \
                const float4 x7 = vload4(0, xr0 + k0 + 28u); \
                const float4 xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7); \
                const float sum_x = (xs.x + xs.y) + (xs.z + xs.w); \
                float dg = 0.0f, du = 0.0f; \
                DECODE_W4_FAST_DOT(ug0, x0, x1, dg); \
                DECODE_W4_FAST_DOT(ug1, x2, x3, dg); \
                DECODE_W4_FAST_DOT(ug2, x4, x5, dg); \
                DECODE_W4_FAST_DOT(ug3, x6, x7, dg); \
                DECODE_W4_FAST_DOT(uu0, x0, x1, du); \
                DECODE_W4_FAST_DOT(uu1, x2, x3, du); \
                DECODE_W4_FAST_DOT(uu2, x4, x5, du); \
                DECODE_W4_FAST_DOT(uu3, x6, x7, du); \
                if (IS_ODD4) { \
                    acc_g = fma(fma(2.0f, dg, -15.0f * sum_x), scg, acc_g); \
                    acc_u = fma(fma(2.0f, du, -15.0f * sum_x), scu, acc_u); \
                } else { \
                    acc_g = fma(fma(-8.0f, sum_x, dg), scg, acc_g); \
                    acc_u = fma(fma(-8.0f, sum_x, du), scu, acc_u); \
                } \
            } \
            sg[ks] = acc_g; \
            su[ks] = acc_u; \
        } \
        const float g_tot = (sg[0] + sg[1]) + (sg[2] + sg[3]); \
        const float u_tot = (su[0] + su[1]) + (su[2] + su[3]); \
        mid[(size_t)rs0 * n + col] = (g_tot / (1.0f + exp(-g_tot))) * u_tot; \
        return; \
    } \
    global const float *xr1 = x + (size_t)(rs1 >> 3u) * k; \
    float sg0[4] = {0.0f, 0.0f, 0.0f, 0.0f}; \
    float su0[4] = {0.0f, 0.0f, 0.0f, 0.0f}; \
    float sg1[4] = {0.0f, 0.0f, 0.0f, 0.0f}; \
    float su1[4] = {0.0f, 0.0f, 0.0f, 0.0f}; \
    _Pragma("unroll") \
    for (uint ks = 0u; ks < 4u; ++ks) { \
        const uint kt_start = ks * kt_per; \
        const uint kt_end = min(kt_start + kt_per, k_tiles); \
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f; \
        for (uint kt = kt_start; kt < kt_end; ++kt) { \
            const size_t w0 = w_base + (size_t)kt * 64ul + col_in_tile; \
            const float scg = xmx_f16(g_sc[sc_base + (size_t)kt * 16ul + col_in_tile]); \
            const float scu = xmx_f16(u_sc[sc_base + (size_t)kt * 16ul + col_in_tile]); \
            const uint ug0 = g_w4[w0], ug1 = g_w4[w0 + 16u], ug2 = g_w4[w0 + 32u], ug3 = g_w4[w0 + 48u]; \
            const uint uu0 = u_w4[w0], uu1 = u_w4[w0 + 16u], uu2 = u_w4[w0 + 32u], uu3 = u_w4[w0 + 48u]; \
            const uint k0 = kt * 32u; \
            { \
                const float4 x0 = vload4(0, xr0 + k0); \
                const float4 x1 = vload4(0, xr0 + k0 + 4u); \
                const float4 x2 = vload4(0, xr0 + k0 + 8u); \
                const float4 x3 = vload4(0, xr0 + k0 + 12u); \
                const float4 x4 = vload4(0, xr0 + k0 + 16u); \
                const float4 x5 = vload4(0, xr0 + k0 + 20u); \
                const float4 x6 = vload4(0, xr0 + k0 + 24u); \
                const float4 x7 = vload4(0, xr0 + k0 + 28u); \
                const float4 xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7); \
                const float sum_x = (xs.x + xs.y) + (xs.z + xs.w); \
                float dg = 0.0f, du = 0.0f; \
                DECODE_W4_FAST_DOT(ug0, x0, x1, dg); \
                DECODE_W4_FAST_DOT(ug1, x2, x3, dg); \
                DECODE_W4_FAST_DOT(ug2, x4, x5, dg); \
                DECODE_W4_FAST_DOT(ug3, x6, x7, dg); \
                DECODE_W4_FAST_DOT(uu0, x0, x1, du); \
                DECODE_W4_FAST_DOT(uu1, x2, x3, du); \
                DECODE_W4_FAST_DOT(uu2, x4, x5, du); \
                DECODE_W4_FAST_DOT(uu3, x6, x7, du); \
                if (IS_ODD4) { \
                    ag0 = fma(fma(2.0f, dg, -15.0f * sum_x), scg, ag0); \
                    au0 = fma(fma(2.0f, du, -15.0f * sum_x), scu, au0); \
                } else { \
                    ag0 = fma(fma(-8.0f, sum_x, dg), scg, ag0); \
                    au0 = fma(fma(-8.0f, sum_x, du), scu, au0); \
                } \
            } \
            { \
                const float4 x0 = vload4(0, xr1 + k0); \
                const float4 x1 = vload4(0, xr1 + k0 + 4u); \
                const float4 x2 = vload4(0, xr1 + k0 + 8u); \
                const float4 x3 = vload4(0, xr1 + k0 + 12u); \
                const float4 x4 = vload4(0, xr1 + k0 + 16u); \
                const float4 x5 = vload4(0, xr1 + k0 + 20u); \
                const float4 x6 = vload4(0, xr1 + k0 + 24u); \
                const float4 x7 = vload4(0, xr1 + k0 + 28u); \
                const float4 xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7); \
                const float sum_x = (xs.x + xs.y) + (xs.z + xs.w); \
                float dg = 0.0f, du = 0.0f; \
                DECODE_W4_FAST_DOT(ug0, x0, x1, dg); \
                DECODE_W4_FAST_DOT(ug1, x2, x3, dg); \
                DECODE_W4_FAST_DOT(ug2, x4, x5, dg); \
                DECODE_W4_FAST_DOT(ug3, x6, x7, dg); \
                DECODE_W4_FAST_DOT(uu0, x0, x1, du); \
                DECODE_W4_FAST_DOT(uu1, x2, x3, du); \
                DECODE_W4_FAST_DOT(uu2, x4, x5, du); \
                DECODE_W4_FAST_DOT(uu3, x6, x7, du); \
                if (IS_ODD4) { \
                    ag1 = fma(fma(2.0f, dg, -15.0f * sum_x), scg, ag1); \
                    au1 = fma(fma(2.0f, du, -15.0f * sum_x), scu, au1); \
                } else { \
                    ag1 = fma(fma(-8.0f, sum_x, dg), scg, ag1); \
                    au1 = fma(fma(-8.0f, sum_x, du), scu, au1); \
                } \
            } \
        } \
        sg0[ks] = ag0; su0[ks] = au0; \
        sg1[ks] = ag1; su1[ks] = au1; \
    } \
    const float g0_tot = (sg0[0] + sg0[1]) + (sg0[2] + sg0[3]); \
    const float u0_tot = (su0[0] + su0[1]) + (su0[2] + su0[3]); \
    mid[(size_t)rs0 * n + col] = (g0_tot / (1.0f + exp(-g0_tot))) * u0_tot; \
    const float g1_tot = (sg1[0] + sg1[1]) + (sg1[2] + sg1[3]); \
    const float u1_tot = (su1[0] + su1[1]) + (su1[2] + su1[3]); \
    mid[(size_t)rs1 * n + col] = (g1_tot / (1.0f + exp(-g1_tot))) * u1_tot; \
 }
DECODE_W4_GU_SWIGLU_PAIRED(odd4, 1)
DECODE_W4_GU_SWIGLU_PAIRED(s4, 0)

// -----------------------------------------------------------------------------
// Neon D1-v2: 64-B-koalesziertes Decode-GEMV auf bereits residentem W8DenseWeight
//             (hc_down sc32 = 100 % verlustfrei zu GGUF Q8_0; hc_up/shexp sc128).
//             8-SG16 K-Split im WG -> 0 split_sum-Starts, 100 % 64-B-koaleszierte Loads!
//             B1..B8: 1× Gewichts-Load pro 4er-/8er-Zeilengruppe (bit-identisch zu B1!).
//             Grid: [ceil(n/16), ceil(rows/rb), 1] (rb = 1 bei B1, 4 bei B2..B4, 8 bei B5..B8),
//             Local: [16, 8, 1].
// -----------------------------------------------------------------------------
#define DECODE_W8_DOT_ROW(C0, C1, C2, C3, C4, C5, C6, C7, XR, SC, ACC) do { \
    const float4 x0 = vload4(0, (XR)); \
    const float4 x1 = vload4(0, (XR) + 4u); \
    const float4 x2 = vload4(0, (XR) + 8u); \
    const float4 x3 = vload4(0, (XR) + 12u); \
    const float4 x4 = vload4(0, (XR) + 16u); \
    const float4 x5 = vload4(0, (XR) + 20u); \
    const float4 x6 = vload4(0, (XR) + 24u); \
    const float4 x7 = vload4(0, (XR) + 28u); \
    float dot = 0.0f; \
    dot = fma((float)(C0).x, x0.x, fma((float)(C0).y, x0.y, fma((float)(C0).z, x0.z, fma((float)(C0).w, x0.w, dot)))); \
    dot = fma((float)(C1).x, x1.x, fma((float)(C1).y, x1.y, fma((float)(C1).z, x1.z, fma((float)(C1).w, x1.w, dot)))); \
    dot = fma((float)(C2).x, x2.x, fma((float)(C2).y, x2.y, fma((float)(C2).z, x2.z, fma((float)(C2).w, x2.w, dot)))); \
    dot = fma((float)(C3).x, x3.x, fma((float)(C3).y, x3.y, fma((float)(C3).z, x3.z, fma((float)(C3).w, x3.w, dot)))); \
    dot = fma((float)(C4).x, x4.x, fma((float)(C4).y, x4.y, fma((float)(C4).z, x4.z, fma((float)(C4).w, x4.w, dot)))); \
    dot = fma((float)(C5).x, x5.x, fma((float)(C5).y, x5.y, fma((float)(C5).z, x5.z, fma((float)(C5).w, x5.w, dot)))); \
    dot = fma((float)(C6).x, x6.x, fma((float)(C6).y, x6.y, fma((float)(C6).z, x6.z, fma((float)(C6).w, x6.w, dot)))); \
    dot = fma((float)(C7).x, x7.x, fma((float)(C7).y, x7.y, fma((float)(C7).z, x7.z, fma((float)(C7).w, x7.w, dot)))); \
    (ACC) = fma(dot, (SC), (ACC)); \
} while (0)

#define DECODE_W8_RUN_BATCH(RB, IS_SC32) do { \
    float acc[RB]; \
    _Pragma("unroll") for (uint j = 0u; j < (RB); ++j) acc[j] = 0.0f; \
    for (uint kt = kt_start; kt < kt_end; ++kt) { \
        const size_t w0 = (tile_stride + kt) * 128ul + col_in_tile; \
        const float sc = xmx_f16(b_sc[sc_base + (size_t)((IS_SC32) ? kt : (kt >> 2u)) * 16ul]); \
        const char4 c0 = as_char4(b_w8[w0]),        c1 = as_char4(b_w8[w0 + 16u]); \
        const char4 c2 = as_char4(b_w8[w0 + 32u]),  c3 = as_char4(b_w8[w0 + 48u]); \
        const char4 c4 = as_char4(b_w8[w0 + 64u]),  c5 = as_char4(b_w8[w0 + 80u]); \
        const char4 c6 = as_char4(b_w8[w0 + 96u]),  c7 = as_char4(b_w8[w0 + 112u]); \
        const uint k0 = kt * 32u; \
        _Pragma("unroll") \
        for (uint j = 0u; j < (RB); ++j) { \
            const uint r = min(row_base + j, rows - 1u); \
            DECODE_W8_DOT_ROW(c0, c1, c2, c3, c4, c5, c6, c7, x + (size_t)r * k + k0, sc, acc[j]); \
        } \
    } \
    _Pragma("unroll") \
    for (uint j = 0u; j < (RB); ++j) { \
        smem[ks][col_in_tile] = acc[j]; \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (ks == 0u && col < n && row_base + j < rows) { \
            const float s0 = (smem[0][col_in_tile] + smem[1][col_in_tile]) + (smem[2][col_in_tile] + smem[3][col_in_tile]); \
            const float s1 = (smem[4][col_in_tile] + smem[5][col_in_tile]) + (smem[6][col_in_tile] + smem[7][col_in_tile]); \
            out[(size_t)(row_base + j) * n + col] = s0 + s1; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
} while (0)

#define DECODE_W8_GEMV(NAME, IS_SC32) \
 __attribute__((intel_reqd_sub_group_size(16))) \
 __attribute__((reqd_work_group_size(16, 8, 1))) \
 kernel void prefill_decode_w8_gemv_##NAME( \
    global const uint *b_w8, \
    global const ushort *b_sc, \
    global const float *x, \
    global float *out, \
    uint n, \
    uint k, \
    uint rows \
 ) { \
    __local float smem[8][16]; \
    const uint col_in_tile = get_local_id(0); \
    const uint ks = get_local_id(1); \
    const uint nt = get_group_id(0); \
    const uint rg = get_group_id(1); \
    const uint col = nt * 16u + col_in_tile; \
    const uint k_tiles = k >> 5u; \
    const uint sc_k = IS_SC32 ? k_tiles : (k >> 7u); \
    const uint kt_per = (k_tiles + 7u) >> 3u; \
    const uint kt_start = ks * kt_per; \
    const uint kt_end = min(kt_start + kt_per, k_tiles); \
    const size_t tile_stride = (size_t)nt * k_tiles; \
    const size_t sc_base = (size_t)nt * sc_k * 16ul + col_in_tile; \
    if (rows == 1u) { \
        const uint row_base = 0u; \
        DECODE_W8_RUN_BATCH(1u, IS_SC32); \
    } else if (rows <= 4u) { \
        const uint row_base = rg * 4u; \
        DECODE_W8_RUN_BATCH(4u, IS_SC32); \
    } else { \
        const uint row_base = rg * 8u; \
        DECODE_W8_RUN_BATCH(8u, IS_SC32); \
    } \
 }
DECODE_W8_GEMV(sc128, 0)
DECODE_W8_GEMV(sc32, 1)

// -----------------------------------------------------------------------------
// Neon: GPU Argmax (2-stufig, 8 Bytes Rückgabe pro Zeile statt 1 MB Logits!).
// Exakter Tie-Break: größerer Wert gewinnt; bei Gleichstand kleinere Token-ID.
// Stage 1: Grid [256, rows, 1], Local [256, 1, 1] -> partial_val/idx [rows][256]
// Stage 2: Grid [1,   rows, 1], Local [256, 1, 1] -> out_ids[rows], out_vals[rows]
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void prefill_argmax_stage1(
    global const float *logits,
    global float *partial_val,
    global uint *partial_idx,
    uint vocab
) {
    __local float smem_v[16];
    __local uint smem_i[16];
    const uint chunk = get_group_id(0);
    const uint row = get_group_id(1);
    const uint lid = get_local_id(0);
    const uint sg = lid >> 4u;
    const uint lane = lid & 15u;
    global const float *xr = logits + (size_t)row * vocab;
    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    const uint stride = get_num_groups(0) * 256u;
    for (uint i = chunk * 256u + lid; i < vocab; i += stride) {
        // Propagate invalid rows to the host finite check, including non-winning NaNs.
        const float v = isnan(xr[i]) ? INFINITY : xr[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    const float sg_max = sub_group_reduce_max(bv);
    const uint sg_idx = sub_group_reduce_min((bv == sg_max) ? bi : 0xffffffffu);
    if (lane == 0u) { smem_v[sg] = sg_max; smem_i[sg] = sg_idx; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0u) {
        const float v = smem_v[lane];
        const uint id = smem_i[lane];
        const float m = sub_group_reduce_max(v);
        const uint win = sub_group_reduce_min((v == m) ? id : 0xffffffffu);
        if (lane == 0u) {
            const size_t o = (size_t)row * get_num_groups(0) + chunk;
            partial_val[o] = m;
            partial_idx[o] = win;
        }
    }
}

// Die höchsten Logits je Abschnitt zu 16384 Token (Achse 0) und Zeile (Achse 1): (Token, Wert), mindestens `least`, höchstens `most`.
// Es sind alle Werte ab einer Schwelle, die besten `least` der Zeile liegen also in der Vereinigung ihrer Abschnitte.
// count: Zahl der Werte ab der Schwelle, ~0 bei einem unendlichen Wert oder NaN. Ob sie passt, prüft der Host.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void prefill_logits_top(global const float *logits, global uint *count, global uint2 *out, uint vocab, uint least, uint most) {
    __local uint n[256];
    const uint s = get_group_id(0), l = get_local_id(0), lane = l & 15u, group = get_group_id(1) * get_num_groups(0) + s;
    global const float *y = logits + (size_t)get_group_id(1) * vocab;
    float v[64], low = MAXFLOAT, high = -MAXFLOAT;
    uint bad = 0;
    for (uint i = 0; i < 64; ++i) {
        const uint id = s * 16384u + i * 256u + l;
        v[i] = -INFINITY;
        if (id >= vocab) continue;
        v[i] = y[id];
        bad |= !isfinite(v[i]);
        low = min(low, v[i]);
        high = max(high, v[i]);
    }
    if (work_group_reduce_max(bad)) { if (l == 0) count[group] = ~0u; return; }
    low = work_group_reduce_min(low);
    high = work_group_reduce_max(high);
    float wide = (high - low) / 16.f;
    // Ab low liegen mindestens `least` Werte. Jede Runde teilt den Bereich darüber in 16 Stufen.
    for (uint pass = 0; pass < 8; ++pass) {
        uint c[16];
        for (uint j = 0; j < 16; ++j) {
            const float edge = low + j * wide;
            uint k = 0;
            for (uint i = 0; i < 64; ++i) k += v[i] >= edge;
            c[j] = sub_group_reduce_add(k);
        }
        n[l] = c[lane];
        barrier(CLK_LOCAL_MEM_FENCE);
        uint k = 0;
        for (uint i = 0; i < 16; ++i) k += n[i * 16 + lane];
        barrier(CLK_LOCAL_MEM_FENCE);
        const uint best = sub_group_reduce_max(k >= least ? lane : 0u);
        low += best * wide;
        wide /= 16.f;
        if (sub_group_broadcast(k, best) <= most) break;
    }
    uint mine = 0;
    for (uint i = 0; i < 64; ++i) mine += v[i] >= low;
    uint at = work_group_scan_exclusive_add(mine);
    const uint all = work_group_reduce_add(mine);
    out += (size_t)group * most;
    for (uint i = 0; i < 64; ++i) if (v[i] >= low) { if (at < most) out[at] = (uint2)(s * 16384u + i * 256u + l, as_uint(v[i])); ++at; }
    if (l == 0) count[group] = all;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void prefill_argmax_stage2(
    global const float *partial_val,
    global const uint *partial_idx,
    global uint *out_ids,
    global float *out_vals,
    uint chunks
) {
    __local float smem_v[16];
    __local uint smem_i[16];
    const uint row = get_group_id(1);
    const uint lid = get_local_id(0);
    const uint sg = lid >> 4u;
    const uint lane = lid & 15u;
    const size_t base = (size_t)row * chunks;
    const float bv = (lid < chunks) ? partial_val[base + lid] : -INFINITY;
    const uint bi = (lid < chunks) ? partial_idx[base + lid] : 0xffffffffu;
    const float sg_max = sub_group_reduce_max(bv);
    const uint sg_idx = sub_group_reduce_min((bv == sg_max) ? bi : 0xffffffffu);
    if (lane == 0u) { smem_v[sg] = sg_max; smem_i[sg] = sg_idx; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0u) {
        const float v = smem_v[lane];
        const uint id = smem_i[lane];
        const float m = sub_group_reduce_max(v);
        const uint win = sub_group_reduce_min((v == m) ? id : 0xffffffffu);
        if (lane == 0u) {
            out_ids[row] = win;
            if (out_vals != 0) out_vals[row] = m;
        }
    }
}

#define DECODE_W4_DOWN_COMBINE(NAME, IS_ODD4) \
 __attribute__((intel_reqd_sub_group_size(16))) \
 __attribute__((reqd_work_group_size(16, 8, 1))) \
 kernel void prefill_decode_w4_down_combine_##NAME( \
    global const uint *d_w4, \
    global const ushort *d_sc, \
    global const float *mid, \
    global const uint *top_ids, \
    global const float *top_w, \
    global const float *so, \
    global const float *shared_w, \
    global float *y, \
    uint n, \
    uint k \
 ) { \
    __local float smem[8][16]; \
    const uint col_in_tile = get_local_id(0); \
    const uint slot = get_local_id(1); \
    const uint nt = get_group_id(0); \
    const uint row = get_group_id(1); \
    const uint col = nt * 16u + col_in_tile; \
    const uint rs = row * 8u + slot; \
    const uint e = top_ids[rs]; \
    const uint k_tiles = k >> 5u; \
    const uint n_tiles = n >> 4u; \
    const size_t w_base = ((size_t)e * n_tiles + nt) * k_tiles * 64ul; \
    const size_t sc_base = ((size_t)e * n_tiles + nt) * k_tiles * 16ul; \
    global const float *xr = mid + (size_t)rs * k; \
    float acc = 0.0f; \
    for (uint kt = 0u; kt < k_tiles; ++kt) { \
        const size_t w0 = w_base + (size_t)kt * 64ul + col_in_tile; \
        const float sc = xmx_f16(d_sc[sc_base + (size_t)kt * 16ul + col_in_tile]); \
        const uint u0 = d_w4[w0], u1 = d_w4[w0 + 16u], u2 = d_w4[w0 + 32u], u3 = d_w4[w0 + 48u]; \
        const uint k0 = kt * 32u; \
        const float4 x0 = vload4(0, xr + k0); \
        const float4 x1 = vload4(0, xr + k0 + 4u); \
        const float4 x2 = vload4(0, xr + k0 + 8u); \
        const float4 x3 = vload4(0, xr + k0 + 12u); \
        const float4 x4 = vload4(0, xr + k0 + 16u); \
        const float4 x5 = vload4(0, xr + k0 + 20u); \
        const float4 x6 = vload4(0, xr + k0 + 24u); \
        const float4 x7 = vload4(0, xr + k0 + 28u); \
        const float4 xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7); \
        const float sum_x = (xs.x + xs.y) + (xs.z + xs.w); \
        float dot = 0.0f; \
        DECODE_W4_FAST_DOT(u0, x0, x1, dot); \
        DECODE_W4_FAST_DOT(u1, x2, x3, dot); \
        DECODE_W4_FAST_DOT(u2, x4, x5, dot); \
        DECODE_W4_FAST_DOT(u3, x6, x7, dot); \
        if (IS_ODD4) { \
            acc = fma(fma(2.0f, dot, -15.0f * sum_x), sc, acc); \
        } else { \
            acc = fma(fma(-8.0f, sum_x, dot), sc, acc); \
        } \
    } \
    smem[slot][col_in_tile] = acc; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (slot == 0u && col < n) { \
        float tot = (so != 0 && shared_w != 0) ? (shared_w[row] * so[(size_t)row * n + col]) : 0.0f; \
        _Pragma("unroll") \
        for (uint s = 0u; s < 8u; ++s) { \
            tot = mad(top_w[row * 8u + s], smem[s][col_in_tile], tot); \
        } \
        y[(size_t)row * n + col] = tot; \
    } \
 }
DECODE_W4_DOWN_COMBINE(odd4, 1)
DECODE_W4_DOWN_COMBINE(s4, 0)

// -----------------------------------------------------------------------------
// Neon-2: Verlustfreier per-32 Q8_0 W8-DPAS-B Repacker + per-32 Dense A-i8 Packer
//         für hc_down_inject (K=8192 über 4 HC-Streams, #179 -> 0 Gewichtsfehler!).
// -----------------------------------------------------------------------------
SG16_ONE kernel void prefill_pack_dense_a_w8a8_sc32(
    global const float *x,
    global char *a_i8,
    global float *a_sc,
    uint rows,
    uint k
) {
    const uint lane = get_sub_group_local_id();
    const uint kt = get_group_id(0);
    const uint mt = get_group_id(1);
    const uint k_tiles = k >> 5u;
    const uint k0 = kt * 32u;
    global char *dst_i8 = a_i8 + ((size_t)mt * k_tiles + kt) * 256ul;
    global float *dst_sc = a_sc + ((size_t)mt * k_tiles + kt) * 8ul;
    _Pragma("unroll")
    for (uint r = 0u; r < 8u; ++r) {
        const uint row = mt * 8u + r;
        if (row < rows) {
            const float2 v = vload2(0, x + (size_t)row * k + k0 + lane * 2u);
            const float mx = sub_group_reduce_max(fmax(fabs(v.x), fabs(v.y)));
            const float sc = mx * (1.0f / 127.0f);
            const float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
            vstore2(convert_char2_sat_rte(v * inv), 0, dst_i8 + r * 32u + lane * 2u);
            if (lane == 0u) dst_sc[r] = sc;
        } else {
            vstore2((char2)(0, 0), 0, dst_i8 + r * 32u + lane * 2u);
            if (lane == 0u) dst_sc[r] = 0.0f;
        }
    }
}

SG16_ONE kernel void prefill_repack_w8_dpasb_q8_sc32(
    global const uchar *w,
    global uint *b_w8,
    global ushort *b_sc,
    uint n,
    uint k
) {
    const uint col = get_sub_group_local_id();
    const uint kt = get_group_id(0);
    const uint nt = get_group_id(1);
    const uint k_tiles = k >> 5u;
    const uint n_idx = nt * 16u + col;
    const size_t tile_base = ((size_t)nt * k_tiles + kt) * 128ul;
    const size_t sc_idx = ((size_t)nt * k_tiles + kt) * 16ul + col;
    if (n_idx >= n) {
        _Pragma("unroll")
        for (uint q = 0u; q < 8u; ++q) b_w8[tile_base + q * 16u + col] = 0u;
        b_sc[sc_idx] = (ushort)0;
        return;
    }
    const size_t row_bytes = (size_t)k_tiles * 34ul;
    global const uchar *bp = w + (size_t)n_idx * row_bytes + (size_t)kt * 34ul;
    b_sc[sc_idx] = *((global const ushort *)bp);
    global const char *qs = (global const char *)(bp + 2);
    _Pragma("unroll")
    for (uint q = 0u; q < 8u; ++q) {
        b_w8[tile_base + q * 16u + col] = as_uint(vload4(q, qs));
    }
}

// Neon: Per-32 sc32 W8-DPAS-B Repacker für Q4_K / Q5_K / Q6_K / IQ4_XS / BF16 / FP32.
// Jeder 32er-GGUF-Block behält seine eigene 8-Bit-Skala (kein Ausreißer-Übersprechen über 128er-Gruppen).
// Grid: [k/32, ceil(n/16), 1], Local: [16, 1, 1].
#define REPACK_W8_DPASB_SC32(NAME, NB, NE, PAIR_FN) \
 SG16_ONE kernel void prefill_repack_w8_dpasb_sc32_##NAME( \
    global const uchar *w, \
    global uint *b_w8, \
    global ushort *b_sc, \
    uint n, \
    uint k \
 ) { \
    const uint col = get_sub_group_local_id(); \
    const uint kt = get_group_id(0); \
    const uint nt = get_group_id(1); \
    const uint k_tiles = k >> 5u; \
    const uint n_idx = nt * 16u + col; \
    const size_t tile_base = ((size_t)nt * k_tiles + kt) * 128ul; \
    const size_t sc_idx = ((size_t)nt * k_tiles + kt) * 16ul + col; \
    if (n_idx >= n) { \
        _Pragma("unroll") \
        for (uint q = 0u; q < 8u; ++q) b_w8[tile_base + q * 16u + col] = 0u; \
        b_sc[sc_idx] = (ushort)0; \
        return; \
    } \
    const size_t row_bytes = (size_t)(k / (NE)) * (NB); \
    global const uchar *row = w + (size_t)n_idx * row_bytes; \
    const uint k0 = kt * 32u; \
    float fv[32]; \
    float mx = 0.0f; \
    _Pragma("unroll") \
    for (uint l = 0u; l < 16u; ++l) { \
        float2 f2 = convert_float2(as_half2(PAIR_FN(row, k0, k, l))); \
        fv[2u * l] = f2.x; \
        fv[2u * l + 1u] = f2.y; \
        mx = fmax(mx, fmax(fabs(f2.x), fabs(f2.y))); \
    } \
    const float sc = mx * (1.0f / 127.0f); \
    const float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f; \
    b_sc[sc_idx] = as_ushort(convert_half_rte(sc)); \
    _Pragma("unroll") \
    for (uint q = 0u; q < 8u; ++q) { \
        const uint base = 4u * q; \
        char4 c = (char4)( \
            convert_char_sat_rte(fv[base] * inv), \
            convert_char_sat_rte(fv[base + 1u] * inv), \
            convert_char_sat_rte(fv[base + 2u] * inv), \
            convert_char_sat_rte(fv[base + 3u] * inv) \
        ); \
        b_w8[tile_base + q * 16u + col] = as_uint(c); \
    } \
 }
REPACK_W8_DPASB_SC32(q4, 144u, 256u, pair_q4)
REPACK_W8_DPASB_SC32(q5, 176u, 256u, pair_q5)
REPACK_W8_DPASB_SC32(q6, 210u, 256u, pair_q6)
REPACK_W8_DPASB_SC32(iq4, 136u, 256u, pair_iq4)
REPACK_W8_DPASB_SC32(bf16, 2u, 1u, pair_bf16)
REPACK_W8_DPASB_SC32(fp32, 4u, 1u, pair_fp32)

// -----------------------------------------------------------------------------
// Neon: 0.000%-Gewichtsfehler Exact-Integer DPAS-B Repacker (IQ4_XS, Q4_K, Q5_K)
//       + Aktivierungspacker für W8A8_asym_sc32 (mit exaktem FP32 sum_x)
//       + Aktivierungspacker für W8A16_exact_sc32 (FP16-Kacheln 8x32)
//       + Exakter FP32-Aktivierungstest (prefill_decode_w8_exact)
// -----------------------------------------------------------------------------
// Packt FP32 x[rows, k] in DPAS-A int8[mt, kt, 8][32] + a_sc[mt, kt, 16] float
// ([0..7] = scale mx/127, [8..15] = exakte FP32-Summe der 32 Aktivierungen für -min*sum(x)).
SG16_ONE kernel void prefill_pack_dense_a_w8a8_sc32_sum(
    global const float *x,
    global char *a_i8,
    global float *a_sc,
    uint rows,
    uint k
) {
    const uint lane = get_sub_group_local_id();
    const uint kt = get_group_id(0);
    const uint mt = get_group_id(1);
    const uint k_tiles = k >> 5u;
    const uint k0 = kt * 32u;
    global char *dst_i8 = a_i8 + ((size_t)mt * k_tiles + kt) * 256ul;
    global float *dst_sc = a_sc + ((size_t)mt * k_tiles + kt) * 16ul;
    _Pragma("unroll")
    for (uint r = 0u; r < 8u; ++r) {
        const uint row = mt * 8u + r;
        if (row < rows) {
            const float2 v = vload2(0, x + (size_t)row * k + k0 + lane * 2u);
            const float mx = sub_group_reduce_max(fmax(fabs(v.x), fabs(v.y)));
            const float sx = sub_group_reduce_add(v.x + v.y);
            const float sc = mx * (1.0f / 127.0f);
            const float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
            vstore2(convert_char2_sat_rte(v * inv), 0, dst_i8 + r * 32u + lane * 2u);
            if (lane == 0u) {
                dst_sc[r] = sc;
                dst_sc[r + 8u] = sx;
            }
        } else {
            vstore2((char2)(0, 0), 0, dst_i8 + r * 32u + lane * 2u);
            if (lane == 0u) {
                dst_sc[r] = 0.0f;
                dst_sc[r + 8u] = 0.0f;
            }
        }
    }
}

// Packt FP32 x[rows, k] in zwei 8x16 FP16-DPAS-A-Subtiles pro 32er-K-Block:
//   a_f16[mt, kt, 2][8][16] half (512 B pro 8x32-Tile: sub 0 = k 0..15, sub 1 = k 16..31).
// Grid: [k/32, ceil(rows/8), 1], Local: [16, 1, 1].
SG16_ONE kernel void prefill_pack_dense_a_f16_k32(
    global const float *x,
    global half *a_f16,
    uint rows,
    uint k
) {
    const uint lane = get_sub_group_local_id();
    const uint kt = get_group_id(0);
    const uint mt = get_group_id(1);
    const uint k_tiles = k >> 5u;
    const uint k0 = kt * 32u;
    global half *dst0 = a_f16 + ((size_t)mt * k_tiles + kt) * 256ul;
    global half *dst1 = dst0 + 128ul;
    _Pragma("unroll")
    for (uint r = 0u; r < 8u; ++r) {
        const uint row = mt * 8u + r;
        if (row < rows) {
            global const float *xr = x + (size_t)row * k + k0;
            dst0[r * 16u + lane] = convert_half_rte(xr[lane]);
            dst1[r * 16u + lane] = convert_half_rte(xr[16u + lane]);
        } else {
            dst0[r * 16u + lane] = (half)0.0f;
            dst1[r * 16u + lane] = (half)0.0f;
        }
    }
}

// Exakter IQ4_XS-Repacker: 0.000000 % Gewichtsfehler!
// Speichert iq4_table[code] direkt als exaktes int8 in b_w8, dl direkt als float in b_sc, b_min = 0.0f.
SG16_ONE kernel void prefill_repack_w8_dpasb_exact_iq4(
    global const uchar *w,
    global uint *b_w8,
    global float *b_sc,
    global float *b_min,
    uint n,
    uint k
) {
    const uint col = get_sub_group_local_id();
    const uint kt = get_group_id(0);
    const uint nt = get_group_id(1);
    const uint k_tiles = k >> 5u;
    const uint n_idx = nt * 16u + col;
    const size_t tile_base = ((size_t)nt * k_tiles + kt) * 128ul;
    const size_t sc_idx = ((size_t)nt * k_tiles + kt) * 16ul + col;
    if (n_idx >= n) {
        _Pragma("unroll")
        for (uint q = 0u; q < 8u; ++q) b_w8[tile_base + q * 16u + col] = 0u;
        b_sc[sc_idx] = 0.0f;
        b_min[sc_idx] = 0.0f;
        return;
    }
    const size_t row_bytes = (size_t)(k >> 8u) * 136ul;
    global const uchar *blk = w + (size_t)n_idx * row_bytes + (size_t)(kt >> 3u) * 136ul;
    const uint g = kt & 7u;
    const uint lo = (blk[4u + (g >> 1u)] >> (4u * (g & 1u))) & 15u;
    const uint hi = (u16le(blk + 2u) >> (2u * g)) & 3u;
    b_sc[sc_idx] = fp16le(blk) * (float)((int)(lo | (hi << 4u)) - 32);
    b_min[sc_idx] = 0.0f;
    global const uchar *qs = blk + 8u + g * 16u;
    // k = 0..15 aus low nibbles (q = 0..3), k = 16..31 aus high nibbles (q = 4..7)
    _Pragma("unroll")
    for (uint q = 0u; q < 4u; ++q) {
        const uint b = q * 4u;
        char4 c = (char4)(
            iq4_table[qs[b] & 15u],
            iq4_table[qs[b + 1u] & 15u],
            iq4_table[qs[b + 2u] & 15u],
            iq4_table[qs[b + 3u] & 15u]
        );
        b_w8[tile_base + q * 16u + col] = as_uint(c);
    }
    _Pragma("unroll")
    for (uint q = 0u; q < 4u; ++q) {
        const uint b = q * 4u;
        char4 c = (char4)(
            iq4_table[qs[b] >> 4u],
            iq4_table[qs[b + 1u] >> 4u],
            iq4_table[qs[b + 2u] >> 4u],
            iq4_table[qs[b + 3u] >> 4u]
        );
        b_w8[tile_base + (q + 4u) * 16u + col] = as_uint(c);
    }
}

// Exakter Q4_K-Repacker: 0.000000 % Gewichtsfehler!
// Speichert q in 0..15 direkt als exaktes int8 in b_w8, d*a in b_sc, dmin*b in b_min.
SG16_ONE kernel void prefill_repack_w8_dpasb_exact_q4(
    global const uchar *w,
    global uint *b_w8,
    global float *b_sc,
    global float *b_min,
    uint n,
    uint k
) {
    const uint col = get_sub_group_local_id();
    const uint kt = get_group_id(0);
    const uint nt = get_group_id(1);
    const uint k_tiles = k >> 5u;
    const uint n_idx = nt * 16u + col;
    const size_t tile_base = ((size_t)nt * k_tiles + kt) * 128ul;
    const size_t sc_idx = ((size_t)nt * k_tiles + kt) * 16ul + col;
    if (n_idx >= n) {
        _Pragma("unroll")
        for (uint q = 0u; q < 8u; ++q) b_w8[tile_base + q * 16u + col] = 0u;
        b_sc[sc_idx] = 0.0f;
        b_min[sc_idx] = 0.0f;
        return;
    }
    const size_t row_bytes = (size_t)(k >> 8u) * 144ul;
    global const uchar *blk = w + (size_t)n_idx * row_bytes + (size_t)(kt >> 3u) * 144ul;
    const uint g = kt & 7u;
    global const uchar *s = blk + 4u;
    const uint a = (g < 4u) ? (s[g] & 63u) : ((s[4u + g] & 15u) | ((s[g - 4u] >> 6u) << 4u));
    const uint b = (g < 4u) ? (s[g + 4u] & 63u) : ((s[4u + g] >> 4u) | ((s[g] >> 6u) << 4u));
    b_sc[sc_idx] = fp16le(blk) * (float)a;
    b_min[sc_idx] = fp16le(blk + 2u) * (float)b;
    global const uchar *ql = blk + 16u + 32u * (g >> 1u);
    const uint sh = 4u * (g & 1u);
    _Pragma("unroll")
    for (uint q = 0u; q < 8u; ++q) {
        const uint p = q * 4u;
        char4 c = (char4)(
            (char)((ql[p] >> sh) & 15u),
            (char)((ql[p + 1u] >> sh) & 15u),
            (char)((ql[p + 2u] >> sh) & 15u),
            (char)((ql[p + 3u] >> sh) & 15u)
        );
        b_w8[tile_base + q * 16u + col] = as_uint(c);
    }
}

// Exakter Q5_K-Repacker: 0.000000 % Gewichtsfehler!
// Speichert q in 0..31 direkt als exaktes int8 in b_w8, d*a in b_sc, dmin*b in b_min.
SG16_ONE kernel void prefill_repack_w8_dpasb_exact_q5(
    global const uchar *w,
    global uint *b_w8,
    global float *b_sc,
    global float *b_min,
    uint n,
    uint k
) {
    const uint col = get_sub_group_local_id();
    const uint kt = get_group_id(0);
    const uint nt = get_group_id(1);
    const uint k_tiles = k >> 5u;
    const uint n_idx = nt * 16u + col;
    const size_t tile_base = ((size_t)nt * k_tiles + kt) * 128ul;
    const size_t sc_idx = ((size_t)nt * k_tiles + kt) * 16ul + col;
    if (n_idx >= n) {
        _Pragma("unroll")
        for (uint q = 0u; q < 8u; ++q) b_w8[tile_base + q * 16u + col] = 0u;
        b_sc[sc_idx] = 0.0f;
        b_min[sc_idx] = 0.0f;
        return;
    }
    const size_t row_bytes = (size_t)(k >> 8u) * 176ul;
    global const uchar *blk = w + (size_t)n_idx * row_bytes + (size_t)(kt >> 3u) * 176ul;
    const uint g = kt & 7u;
    global const uchar *s = blk + 4u;
    const uint a = (g < 4u) ? (s[g] & 63u) : ((s[4u + g] & 15u) | ((s[g - 4u] >> 6u) << 4u));
    const uint b = (g < 4u) ? (s[g + 4u] & 63u) : ((s[4u + g] >> 4u) | ((s[g] >> 6u) << 4u));
    b_sc[sc_idx] = fp16le(blk) * (float)a;
    b_min[sc_idx] = fp16le(blk + 2u) * (float)b;
    global const uchar *qh = blk + 16u;
    global const uchar *ql = blk + 48u + 32u * (g >> 1u);
    const uint sh = 4u * (g & 1u);
    _Pragma("unroll")
    for (uint q = 0u; q < 8u; ++q) {
        const uint p = q * 4u;
        char4 c = (char4)(
            (char)(((ql[p] >> sh) & 15u) | (((qh[p] >> g) & 1u) << 4u)),
            (char)(((ql[p + 1u] >> sh) & 15u) | (((qh[p + 1u] >> g) & 1u) << 4u)),
            (char)(((ql[p + 2u] >> sh) & 15u) | (((qh[p + 2u] >> g) & 1u) << 4u)),
            (char)(((ql[p + 3u] >> sh) & 15u) | (((qh[p + 3u] >> g) & 1u) << 4u))
        );
        b_w8[tile_base + q * 16u + col] = as_uint(c);
    }
}

// Exakter Gewichtstest (FP32-Aktivierungen) für (b_w8, float b_sc, float b_min):
// Verifiziert 0.000000 % Gewichtsfehler gegen GGUF-FP32-Referenz.
// Grid: [ceil(n/16), rows, 1], Local: [16, 1, 1].
SG16_ONE kernel void prefill_decode_w8_exact(
    global const uint *b_w8,
    global const float *b_sc,
    global const float *b_min,
    global const float *x,
    global float *out,
    uint n,
    uint k
) {
    const uint col_in = get_sub_group_local_id();
    const uint nt = get_group_id(0);
    const uint row = get_group_id(1);
    const uint col = nt * 16u + col_in;
    if (col >= n) return;
    const uint k_tiles = k >> 5u;
    const size_t w_base = (size_t)nt * k_tiles * 128ul;
    const size_t sc_base = (size_t)nt * k_tiles * 16ul;
    global const float *xr = x + (size_t)row * k;
    float acc = 0.0f;
    for (uint kt = 0u; kt < k_tiles; ++kt) {
        const float sc = b_sc[sc_base + (size_t)kt * 16ul + col_in];
        const float mn = b_min[sc_base + (size_t)kt * 16ul + col_in];
        const uint k0 = kt * 32u;
        float dot = 0.0f;
        float sx = 0.0f;
        _Pragma("unroll")
        for (uint q = 0u; q < 8u; ++q) {
            const char4 w4 = as_char4(b_w8[w_base + (size_t)kt * 128ul + q * 16u + col_in]);
            const float4 xv = vload4(0, xr + k0 + q * 4u);
            dot = fma((float)w4.x, xv.x, fma((float)w4.y, xv.y, fma((float)w4.z, xv.z, fma((float)w4.w, xv.w, dot))));
            sx += (xv.x + xv.y) + (xv.z + xv.w);
        }
        acc = fma(sc, dot, fma(-mn, sx, acc));
    }
    out[(size_t)row * n + col] = acc;
}
