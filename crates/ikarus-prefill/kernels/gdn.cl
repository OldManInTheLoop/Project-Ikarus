// Maße je Modell. Bei Flash-Next liegt das Ausgangsgate getrennt, qkvz trägt dort nur q, k und v.
#ifdef FLASH_NEXT
#define GDN_V 48u
#define GDN_QKVZ 10240u
#else
#define GDN_V 32u
#define GDN_QKVZ 12288u
#endif
#define GDN_CONV (4096u + 128u * GDN_V)
#define GDN_PACKED (GDN_CONV + 2u * GDN_V)
#define GDN_OUT (128u * GDN_V)

// [head, key, value] FP32 state. A workgroup owns 16 value columns.
// Eight SIMD16 subgroups each retain 16 key rows across a whole prompt tile.
// Input per row: normalized q/k (16x128 each), v (32x128), beta and decay (32 each).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128,1,1)))
__kernel void prefill_gdn(__global float *state,__global const float *input,
                          __global float *output,uint rows,uint row_stride){
    const uint lane=get_local_id(0)%16, part=get_local_id(0)/16;
    const uint h=get_group_id(1), col=get_group_id(0)*16+lane;
    const uint head=(h%16)*128;
    const uint base=h*16384+part*16*128+col;
    __local float tmp[128];
    float kept[16];
    #pragma unroll
    for(uint i=0;i<16;i++)kept[i]=state[base+i*128];
    for(uint r=0;r<rows;r++){
        const __global float *x=input+r*row_stride;
        const float decay=x[GDN_CONV+GDN_V+h],beta=x[GDN_CONV+h];
        const __global float *q=x+head+part*16;
        float pred=0;
        #pragma unroll
        for(uint i=0;i<16;i++){
            kept[i]*=decay;
            pred=fma(kept[i],q[2048+i],pred);
        }
        tmp[part*16+lane]=pred;
        barrier(CLK_LOCAL_MEM_FENCE);
        float diff=x[4096+h*128+col];
        #pragma unroll
        for(uint i=0;i<8;i++)diff-=tmp[i*16+lane];
        barrier(CLK_LOCAL_MEM_FENCE);
        float y=0;
        #pragma unroll
        for(uint i=0;i<16;i++){
            kept[i]=fma(q[2048+i]*beta,diff,kept[i]);
            y=fma(q[i]*0x1.6a09e6p-4f,kept[i],y);
        }
        tmp[part*16+lane]=y;
        barrier(CLK_LOCAL_MEM_FENCE);
        if(part==0){
            float total=0;
            #pragma unroll
            for(uint i=0;i<8;i++)total+=tmp[i*16+lane];
            output[r*GDN_OUT+h*128+col]=total;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #pragma unroll
    for(uint i=0;i<16;i++)state[base+i*128]=kept[i];
}

// Neon: Fusionierter Decode-GDN-Prep (ersetzt ik_conv4_silu_d1 + ik_conv_state_d1 + ik_gdn_prep):
// 3 Starts -> 1 Start (-60 Starts/Schritt über 30 GDN-Schichten), 0 DRAM-Roundtrip auf packed[0..4096].
// Exakt dieselbe mad/rsqrt/sigmoid/exp-Reihenfolge wie glue.cl (bit-identisch für rows = 1..64).
// Grid: [65, 1, 1], Local: [16, 1, 1].
//   g =  0..15: q-Köpfe (128 Kanäle = 8/Lane), Conv4+SiLU + State-Update + L2-Norm -> packed[r][g*128..]
//   g = 16..31: k-Köpfe (128 Kanäle = 8/Lane), Conv4+SiLU + State-Update + L2-Norm -> packed[r][g*128..]
//   g = 32..63: v-Köpfe (128 Kanäle = 8/Lane), Conv4+SiLU + State-Update           -> packed[r][g*128..]
//   g = 64:     beta[0..31] + decay[0..31]                                         -> packed[r][8192..8256]
static inline float gdn_bf16_to_f32(ushort h) { return as_float((uint)h << 16u); }
static inline float gdn_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16,1,1)))
__kernel void prefill_gdn_decode_prep_fused(
    __global const float *qkvz,      // [rows][12288]
    __global float *conv_state,      // [3][8192] (in/out)
    __global const void *conv_w,     // [8192][4] f32 oder bf16
    uint conv_w_bf16,
    __global const float *ab,        // [rows][64]
    __global const float *a,         // [32]
    __global const float *dt_bias,   // [32]
    __global float *packed,          // [rows][8256]
    uint rows
) {
    const uint g = get_group_id(0);
    const uint l = get_sub_group_local_id();
    if (g == 32u + GDN_V) {
        for (uint r = 0u; r < rows; ++r) {
            __global const float *abr = ab + (ulong)r * (2ul * GDN_V);
            __global float *p = packed + (ulong)r * (ulong)GDN_PACKED;
            for (uint h = l; h < GDN_V; h += 16u) {
                p[GDN_CONV + h] = gdn_sigmoid(abr[h]);
                const float u = abr[GDN_V + h] + dt_bias[h];
                p[GDN_CONV + GDN_V + h] = exp(a[h] * (fmax(u, 0.0f) + log1p(exp(-fabs(u)))));
            }
        }
        return;
    }

    // 8 Kanäle pro Lane im selben Interleave (l + 16*i) wie ik_gdn_prep für bit-identische L2-Summe.
    float h0[8], h1[8], h2[8];
    float k0[8], k1[8], k2[8], k3[8];
    const uint base_c = g * 128u + l;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const uint c = base_c + i * 16u;
        h0[i] = conv_state[c];
        h1[i] = conv_state[GDN_CONV + c];
        h2[i] = conv_state[2u * GDN_CONV + c];
        if (conv_w_bf16) {
            __global const ushort *wb = (__global const ushort *)conv_w + (ulong)c * 4ul;
            k0[i] = gdn_bf16_to_f32(wb[0]);
            k1[i] = gdn_bf16_to_f32(wb[1]);
            k2[i] = gdn_bf16_to_f32(wb[2]);
            k3[i] = gdn_bf16_to_f32(wb[3]);
        } else {
            __global const float *wf = (__global const float *)conv_w + (ulong)c * 4ul;
            k0[i] = wf[0];
            k1[i] = wf[1];
            k2[i] = wf[2];
            k3[i] = wf[3];
        }
    }

    for (uint r = 0u; r < rows; ++r) {
        __global const float *src = qkvz + (ulong)r * (ulong)GDN_QKVZ + base_c;
        __global float *dst = packed + (ulong)r * (ulong)GDN_PACKED + base_c;
        float o[8];
        float s = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const float x = src[i * 16u];
            float v = k3[i] * x;
            v = mad(k0[i], h0[i], v);
            v = mad(k1[i], h1[i], v);
            v = mad(k2[i], h2[i], v);
            o[i] = v * gdn_sigmoid(v);
            h0[i] = h1[i];
            h1[i] = h2[i];
            h2[i] = x;
            if (g < 32u) s = mad(o[i], o[i], s);
        }
        if (g < 32u) {
            s = sub_group_reduce_add(s);
            const float inv = rsqrt(s + 1e-6f);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) dst[i * 16u] = o[i] * inv;
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) dst[i * 16u] = o[i];
        }
    }

    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const uint c = base_c + i * 16u;
        conv_state[c] = h0[i];
        conv_state[GDN_CONV + c] = h1[i];
        conv_state[2u * GDN_CONV + c] = h2[i];
    }
}

// Neon: 1-Zeilen-Spezialisierung von prefill_gdn (ohne Schleifen- und Schluss-Barriere).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128,1,1)))
__kernel void prefill_gdn_decode_step1(__global float *state, __global const float *input,
                                       __global float *output) {
    const uint lane = get_local_id(0) % 16u, part = get_local_id(0) / 16u;
    const uint h = get_group_id(1), col = get_group_id(0) * 16u + lane;
    const uint head = (h % 16u) * 128u;
    const uint base = h * 16384u + part * 16u * 128u + col;
    __local float tmp[128];
    const float decay = input[GDN_CONV + GDN_V + h], beta = input[GDN_CONV + h];
    const __global float *q = input + head + part * 16u;
    float kept[16];
    float pred = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        kept[i] = state[base + i * 128u] * decay;
        pred = fma(kept[i], q[2048u + i], pred);
    }
    tmp[part * 16u + lane] = pred;
    barrier(CLK_LOCAL_MEM_FENCE);
    float diff = input[4096u + h * 128u + col];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) diff -= tmp[i * 16u + lane];
    barrier(CLK_LOCAL_MEM_FENCE);
    float y = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        kept[i] = fma(q[2048u + i] * beta, diff, kept[i]);
        y = fma(q[i] * 0x1.6a09e6p-4f, kept[i], y);
        state[base + i * 128u] = kept[i];
    }
    tmp[part * 16u + lane] = y;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (part == 0u) {
        float total = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) total += tmp[i * 16u + lane];
        output[h * 128u + col] = total;
    }
}

// Neon: Getrennter Ein-/Ausgangszustand (state_in -> state_out) für M2 MTP verify/accept (#370).
// Erspart die 30×2-MB-Sicherungskopien vor verify; 100 % bit-identisch zu prefill_gdn.
// `state_in` und `state_out` dürfen identisch (in-place) oder disjunkt sein.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128,1,1)))
__kernel void prefill_gdn_io(__global const float *state_in, __global float *state_out,
                             __global const float *input, __global float *output,
                             uint rows, uint row_stride) {
    const uint lane = get_local_id(0) % 16u, part = get_local_id(0) / 16u;
    const uint h = get_group_id(1), col = get_group_id(0) * 16u + lane;
    const uint head = (h % 16u) * 128u;
    const uint base = h * 16384u + part * 16u * 128u + col;
    __local float tmp[128];
    float kept[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) kept[i] = state_in[base + i * 128u];
    for (uint r = 0u; r < rows; ++r) {
        const __global float *x = input + r * row_stride;
        const float decay = x[GDN_CONV + GDN_V + h], beta = x[GDN_CONV + h];
        const __global float *q = x + head + part * 16u;
        float pred = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            kept[i] *= decay;
            pred = fma(kept[i], q[2048u + i], pred);
        }
        tmp[part * 16u + lane] = pred;
        barrier(CLK_LOCAL_MEM_FENCE);
        float diff = x[4096u + h * 128u + col];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) diff -= tmp[i * 16u + lane];
        barrier(CLK_LOCAL_MEM_FENCE);
        float y = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            kept[i] = fma(q[2048u + i] * beta, diff, kept[i]);
            y = fma(q[i] * 0x1.6a09e6p-4f, kept[i], y);
        }
        tmp[part * 16u + lane] = y;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (part == 0u) {
            float total = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) total += tmp[i * 16u + lane];
            output[r * GDN_OUT + h * 128u + col] = total;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) state_out[base + i * 128u] = kept[i];
}

// ============================================================================
// Neon (Hebel #553-3): Batched Multi-Slot GDN-Decode (510 -> 60 Starts je B8-Schritt!)
//   1. `prefill_gdn_decode_prep_fused_batch`: Conv4+SiLU+L2+beta/decay für `rows` unabhängige
//      Slots mit eigener `conv_state_ptrs[r]` in 1 Start je Schicht. Grid [65, rows, 1], Local [16, 1, 1].
//   2. `prefill_gdn_decode_step1_batch`: GDN-Rekurrenz (1 Token je Slot) mit `state_in_ptrs[r]`
//      -> `state_out_ptrs[r]` (in-place wenn identisch) in 1 Start je Schicht. Grid [8, 32, rows], Local [128, 1, 1].
//   0 ULP bitgleich zu `prefill_gdn_decode_prep_fused` (rows=1) + `prefill_gdn_decode_step1`.
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16,1,1)))
__kernel void prefill_gdn_decode_prep_fused_batch(
    __global const float *qkvz,            // [rows][12288]
    __global const ulong *conv_state_ptrs, // [rows] Gerätezeiger je Slot auf [3][8192] (in/out)
    __global const void *conv_w,           // [8192][4] f32 oder bf16
    uint conv_w_bf16,
    __global const float *ab,              // [rows][64]
    __global const float *a,               // [32]
    __global const float *dt_bias,         // [32]
    __global float *packed,                // [rows][8256]
    uint rows
) {
    const uint g = get_group_id(0);
    const uint r = get_group_id(1);
    const uint l = get_sub_group_local_id();
    if (r >= rows) return;

    if (g == 32u + GDN_V) {
        __global const float *abr = ab + (ulong)r * (2ul * GDN_V);
        __global float *p = packed + (ulong)r * (ulong)GDN_PACKED;
        for (uint h = l; h < GDN_V; h += 16u) {
            p[GDN_CONV + h] = gdn_sigmoid(abr[h]);
            const float u = abr[GDN_V + h] + dt_bias[h];
            p[GDN_CONV + GDN_V + h] = exp(a[h] * (fmax(u, 0.0f) + log1p(exp(-fabs(u)))));
        }
        return;
    }

    __global float *conv_state = (__global float *)(uintptr_t)conv_state_ptrs[r];
    const uint base_c = g * 128u + l;
    __global const float *src = qkvz + (ulong)r * (ulong)GDN_QKVZ + base_c;
    __global float *dst = packed + (ulong)r * (ulong)GDN_PACKED + base_c;

    float o[8];
    float s = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const uint c = base_c + i * 16u;
        const float h0 = conv_state[c];
        const float h1 = conv_state[GDN_CONV + c];
        const float h2 = conv_state[2u * GDN_CONV + c];
        float k0, k1, k2, k3;
        if (conv_w_bf16) {
            __global const ushort *wb = (__global const ushort *)conv_w + (ulong)c * 4ul;
            k0 = gdn_bf16_to_f32(wb[0]);
            k1 = gdn_bf16_to_f32(wb[1]);
            k2 = gdn_bf16_to_f32(wb[2]);
            k3 = gdn_bf16_to_f32(wb[3]);
        } else {
            __global const float *wf = (__global const float *)conv_w + (ulong)c * 4ul;
            k0 = wf[0];
            k1 = wf[1];
            k2 = wf[2];
            k3 = wf[3];
        }
        const float x = src[i * 16u];
        float v = k3 * x;
        v = mad(k0, h0, v);
        v = mad(k1, h1, v);
        v = mad(k2, h2, v);
        o[i] = v * gdn_sigmoid(v);
        conv_state[c] = h1;
        conv_state[GDN_CONV + c] = h2;
        conv_state[2u * GDN_CONV + c] = x;
        if (g < 32u) s = mad(o[i], o[i], s);
    }
    if (g < 32u) {
        s = sub_group_reduce_add(s);
        const float inv = rsqrt(s + 1e-6f);
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) dst[i * 16u] = o[i] * inv;
    } else {
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) dst[i * 16u] = o[i];
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128,1,1)))
__kernel void prefill_gdn_decode_step1_batch(
    __global const ulong *state_in_ptrs,  // [rows] Gerätezeiger je Slot auf [32][128][128]
    __global const ulong *state_out_ptrs, // [rows] Gerätezeiger je Slot (darf == state_in_ptrs sein)
    __global const float *input,          // [rows][8256]
    __global float *output,               // [rows][4096]
    uint rows
) {
    const uint lane = get_local_id(0) & 15u, part = get_local_id(0) >> 4u;
    const uint h = get_group_id(1), col = get_group_id(0) * 16u + lane;
    const uint r = get_group_id(2);
    if (r >= rows) return;

    __global const float *state_in = (__global const float *)(uintptr_t)state_in_ptrs[r];
    __global float *state_out = (__global float *)(uintptr_t)state_out_ptrs[r];
    __global const float *inp = input + (ulong)r * (ulong)GDN_PACKED;
    __global float *out = output + (ulong)r * GDN_OUT;

    const uint head = (h & 15u) * 128u;
    const uint base = h * 16384u + part * 16u * 128u + col;
    __local float tmp[128];
    const float decay = inp[GDN_CONV + GDN_V + h], beta = inp[GDN_CONV + h];
    const __global float *q = inp + head + part * 16u;
    float kept[16];
    float pred = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        kept[i] = state_in[base + i * 128u] * decay;
        pred = fma(kept[i], q[2048u + i], pred);
    }
    tmp[part * 16u + lane] = pred;
    barrier(CLK_LOCAL_MEM_FENCE);
    float diff = inp[4096u + h * 128u + col];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) diff -= tmp[i * 16u + lane];
    barrier(CLK_LOCAL_MEM_FENCE);
    float y = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        kept[i] = fma(q[2048u + i] * beta, diff, kept[i]);
        y = fma(q[i] * 0x1.6a09e6p-4f, kept[i], y);
        state_out[base + i * 128u] = kept[i];
    }
    tmp[part * 16u + lane] = y;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (part == 0u) {
        float total = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) total += tmp[i * 16u + lane];
        out[h * 128u + col] = total;
    }
}
