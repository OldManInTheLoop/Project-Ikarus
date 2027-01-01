// IKV4VH02. Inputs: contiguous float [tokens][2][256], transformed K and raw V.
// V heads (h >= 2) are Hadamard-H256 rotated before INT4 quantization.
// Outputs: 520 bytes per token (512 B nibbles + 8 B four FP16 scales), 4 status bytes per token.
// Reject a nonzero status before publishing any group. Global size = tokens * 64. All offsets are in bytes.
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

inline void fwht256_pair(float2 x[8], const uint lane) {
    // Stage 0: stride 1 (within each float2 pair)
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        float a = x[i].x, b = x[i].y;
        x[i].x = a + b;
        x[i].y = a - b;
    }
    // Stages 1..4: strides 2, 4, 8, 16 across the 16 lanes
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
    // Stage 5: stride 32 (pairs of i with xor 1)
    #pragma unroll
    for (uint i = 0u; i < 8u; i += 2u) {
        float2 a = x[i], b = x[i + 1u];
        x[i] = a + b;
        x[i + 1u] = a - b;
    }
    // Stage 6: stride 64 (pairs of i with xor 2)
    #pragma unroll
    for (uint base = 0u; base < 8u; base += 4u) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            float2 a = x[base + j], b = x[base + j + 2u];
            x[base + j] = a + b;
            x[base + j + 2u] = a - b;
        }
    }
    // Stage 7: stride 128 (pairs of i with xor 4) + 1/16 orthonormal factor
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        float2 a = x[j], b = x[j + 4u];
        x[j] = (a + b) * 0.0625f;
        x[j + 4u] = (a - b) * 0.0625f;
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void ikv4_pack(__global const float *restrict key,
                        __global const float *restrict value,
                        __global uchar *restrict packed,
                        __global uchar *restrict status) {
    const size_t row = get_group_id(0);
    const uint h = get_sub_group_id();
    const uint lane = get_sub_group_local_id();
    const __global float *src = (h < 2 ? key : value) + row * 512 + (h & 1) * 256;
    __global uchar *dst = packed + row * 520;
    // Each SIMD16 load covers one contiguous 128-byte stripe per head.
    float2 x[8];
    int bad = 0;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        x[i] = vload2(16 * i + lane, src);
        bad |= !all(isfinite(x[i]));
    }
    if (h >= 2u) {
        fwht256_pair(x, lane);
    }
    float peak = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        bad |= !all(isfinite(x[i]));
        peak = fmax(peak, fmax(fabs(x[i].x), fabs(x[i].y)));
    }
    peak = sub_group_reduce_max(peak);
    float scale_raw = peak == 0.0f ? 1.0f : peak / 7.0f;
    half scale_h = convert_half_rte(scale_raw);
    float scale = (float)scale_h;
    bad = sub_group_any(bad) || !isnormal(scale) || scale < 6.1035156e-5f || !isfinite(7.0f * scale);
    if (lane == 0) status[row * 4 + h] = (uchar)bad;
    if (bad) return;
    if (lane == 0) vstore_half_rte(scale_raw, h, (__global half *)(dst + 512));
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        int2 q = clamp(convert_int2_rte(x[i] / scale), (int2)(-7), (int2)(7));
        dst[h * 128 + 16 * i + lane] = (uchar)((q.x & 15) | ((q.y & 15) << 4));
    }
}
