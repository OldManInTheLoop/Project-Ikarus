// Gemeinsames der ESIMD-Zeilenkernel von Flash-Next (esimd_experts.cpp, esimd_dense_rows.cpp).
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
using namespace sycl::ext::intel::esimd;

template <int N> ESIMD_INLINE simd<uint32_t, N> with_parity(simd<uint32_t, N> s) { return s | ((cbit(s) & 1u) << 7); }

template <int N> ESIMD_INLINE simd<uint8_t, 4 * N> load(const uint8_t *b) {
    simd<uint32_t, N> v = block_load<uint32_t, N>(reinterpret_cast<const uint32_t *>(b), properties{alignment<4>});
    return v.template bit_cast_view<uint8_t>();
}
// 32 Vorzeichenbytes zu 8 Wörtern, gerechnet: Als Umdeutung (bit_cast_view) der Bytes liefert unpack_mask falsche Bits.
ESIMD_INLINE simd<uint32_t, 8> words(simd<uint32_t, 32> b) {
    simd<uint32_t, 8> w = b.template select<8, 4>(0);
    #pragma unroll
    for (int l = 1; l < 4; ++l) w |= b.template select<8, 4>(l) << (8 * l);
    return w;
}
template <typename T> ESIMD_INLINE simd<uint8_t, 32 * sizeof(T)> lookup(const uint8_t *t, simd<uint32_t, 32> i) {
    simd<uint32_t, 32> o = i * uint32_t(sizeof(T));
    simd<T, 32> v = gather<T, 32>(reinterpret_cast<const T *>(t), o);
    return v.template bit_cast_view<uint8_t>();
}

ESIMD_INLINE float down_q2(const uint8_t *b, simd<float, 640> &a) {
    simd<uint8_t, 192> raw;
    raw.template select<128, 1>(0) = load<32>(b);
    raw.template select<64, 1>(128) = load<16>(b + 128);
    simd<float, 32> acc = 0;
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        const float d = simd<float, 1>(simd<sycl::half, 1>(raw.template select<2, 1>(i * 18).template bit_cast_view<sycl::half>()))[0];
        simd<uint8_t, 16> c = raw.template select<16, 1>(i * 18 + 2);
        simd<int8_t, 64> v;
        #pragma unroll
        for (int j = 0; j < 4; ++j) v.template select<16, 4>(j) = (c >> (2 * j)) & uint8_t(3);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            simd<float, 32> f = simd<int8_t, 32>(v.template select<32, 1>(h * 32) - int8_t(1));
            f *= a.template select<32, 1>(i * 64 + h * 32);
            acc += f * d;
        }
    }
    return reduce<float>(acc, std::plus<>());
}

// 16 Ausgabezeilen aus 640 Eingängen, ohne Tabellen. Die 16 Werte von IQ4_NL liefert ein Polynom vierten Grades in FP16,
// exakt (geprüft in row_experts.rs).
ESIMD_INLINE simd<int16_t, 32> iq4nl_int(simd<uint16_t, 32> code) {
    simd<sycl::half, 32> x = convert<sycl::half>(code);
    x = x - sycl::half(7.265625f);
    simd<sycl::half, 32> y = x * sycl::half(0.001552581787109375f) + sycl::half(0.0775146484375f);
    y = y * x + sycl::half(-0.1900634765625f);
    y = y * x + sycl::half(11.578125f);
    y = y * x + sycl::half(1529.0f);        // ab 1024 hat FP16 nur ganze Zahlen: Das rundet.
    // 1024 + i hat die Bits 0x6400 + i. Die Bits statt einer Subtraktion, weil der Übersetzer 1529 - 1536 zusammenzieht.
    simd<int16_t, 32> i = y.template bit_cast_view<int16_t>();
    return i - int16_t(0x6600);
}
ESIMD_INLINE simd<float, 32> iq4nl(simd<uint16_t, 32> code) { return convert<float>(iq4nl_int(code)); }
ESIMD_INLINE simd<sycl::half, 32> iq4nl_half(simd<uint16_t, 32> code) { return convert<sycl::half>(iq4nl_int(code)); }
ESIMD_INLINE float down_nl(const uint8_t *b, simd<float, 640> &a) {
    simd<uint8_t, 384> raw;
    raw.template select<256, 1>(0) = load<64>(b);
    raw.template select<128, 1>(256) = load<32>(b + 256);
    simd<float, 32> acc = 0;
    #pragma unroll
    for (int i = 0; i < 20; i += 2) {
        simd<uint8_t, 32> c;
        c.template select<16, 1>(0) = raw.template select<16, 1>(i * 18 + 2);
        c.template select<16, 1>(16) = raw.template select<16, 1>(i * 18 + 20);
        const simd<uint16_t, 32> cw = convert<uint16_t>(c);
        simd<float, 32> lo = iq4nl(cw & uint16_t(15)), hi = iq4nl(cw >> 4);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float d = simd<float, 1>(simd<sycl::half, 1>(raw.template select<2, 1>((i + h) * 18).template bit_cast_view<sycl::half>()))[0];
            simd<float, 16> p = lo.template select<16, 1>(16 * h) * a.template select<16, 1>((i + h) * 32);
            simd<float, 16> q = hi.template select<16, 1>(16 * h) * a.template select<16, 1>((i + h) * 32 + 16);
            acc.template select<16, 1>(0) += p * d;
            acc.template select<16, 1>(16) += q * d;
        }
    }
    return reduce<float>(acc, std::plus<>());
}
