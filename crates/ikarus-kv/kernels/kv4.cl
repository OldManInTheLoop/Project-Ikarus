// IKV4G401. Inputs: contiguous float [tokens][2][256], transformed K and raw V.
// Outputs: 528 bytes per token, 4 status bytes per token. Reject a nonzero status
// before publishing any group. Global size = tokens * 64. All offsets are in bytes.
#pragma OPENCL FP_CONTRACT OFF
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
    __global uchar *dst = packed + row * 528;
    // Each SIMD16 load covers one contiguous 128-byte stripe per head.
    float2 x[8];
    float peak = 0.0f;
    int bad = 0;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        x[i] = vload2(16 * i + lane, src);
        bad |= !all(isfinite(x[i]));
        peak = fmax(peak, fmax(fabs(x[i].x), fabs(x[i].y)));
    }
    peak = sub_group_reduce_max(peak);
    float scale = peak == 0.0f ? 1.0f : peak / 7.0f;
    bad = sub_group_any(bad) || !isnormal(scale) || !isfinite(7.0f * scale);
    if (lane == 0) status[row * 4 + h] = (uchar)bad;
    if (bad) return;
    if (lane == 0) ((__global float *)(dst + 512))[h] = scale;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        int2 q = clamp(convert_int2_rte(x[i] / scale), (int2)(-7), (int2)(7));
        dst[h * 128 + 16 * i + lane] = (uchar)((q.x & 15) | ((q.y & 15) << 4));
    }
}
