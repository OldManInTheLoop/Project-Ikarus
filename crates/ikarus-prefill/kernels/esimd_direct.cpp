// Dichte Produkte des Prefills für wenige Zeilen, ohne Umweg über entpackte Gewichte im Speicher. Ein Thread entpackt 16 Spalten der
// GGUF-Gewichte in seine Register und rechnet sie sofort mit bis zu 64 Zeilen (128 passen nicht in
// die Register, gemessen langsamer). Gleiche Gewichte (FP16), gleiche Folge der Summen wie
// `ik_fg_mm` hinter `prefill_dequant_*`, also bitgleich.
//   a [Zeilen/8][k/16][8][16] FP16 wie in esimd_gemm.cpp, w GGUF-Zeilen [n][k], out FP32 [Zeilen][n]
#include "esimd_vnni.hpp"

// Je Einheit: K-Werte und Bytes.
template<Fmt F> constexpr uint32_t UNIT = F == BF ? 64 : 256;
template<Fmt F> constexpr uint32_t BYTES = F == Q6K ? 210 : F == Q5K ? 176 : F == Q4K ? 144 : F == XS4 ? 136 : F == S3 ? 110 : 128;

// Zwei Bytes ab B je Zeile, gespreizt: [Zeile][2]
template<int B, bool ODD, int M> ESIMD_INLINE simd<uint16_t, 32> two(simd<uint32_t, M> &raw) {
    simd<uint16_t, 16> v = word<B, ODD>(raw);
    simd<uint8_t, 32> b = v.template bit_cast_view<uint8_t>();
    return convert<uint16_t>(b);
}
ESIMD_INLINE simd<float, 32> twice(simd<float, 16> v) { return v.template replicate_vs_w_hs<16, 1, 2, 0>(0); }
template<int B, bool ODD, int M> ESIMD_INLINE simd<float, 16> fp16(simd<uint32_t, M> &raw) {
    simd<uint16_t, 16> d = word<B, ODD>(raw);
    return convert<float>(simd<half_t, 16>(d.template bit_cast_view<half_t>()));
}
// BF16-Paare zu FP16.
ESIMD_INLINE simd<half_t, 32> bf_pair(simd<uint32_t, 16> v) {
    simd<sycl::ext::oneapi::bfloat16, 32> b = v.template bit_cast_view<sycl::ext::oneapi::bfloat16>();
    return convert<half_t>(simd<float, 32>(convert<float>(b)));
}

// Gewichte der 16 K-Werte ab 16 S einer Einheit: [8 Paare][16 Zeilen][2]. Formeln wie `pair_*` in xmx.cl.
template<Fmt F, int S, bool ODD, int M> ESIMD_INLINE simd<half_t, 256> dense_weights(simd<uint32_t, M> &raw, const uint8_t *tab) {
    simd<half_t, 256> o;
    constexpr int G = S / 2, H = S % 2;
    if constexpr (F == BF) {
#pragma unroll
        for (int p = 0; p < 8; ++p) o.template select<32, 1>(p * 32) = bf_pair(simd<uint32_t, 16>(raw.template select<16, 1>((S * 8 + p) * 16)));
    } else if constexpr (F == S3) {
        simd<uint16_t, 256> v;
        v.template select<128, 1>(0) = eight<S3, S * 2, ODD>(raw, tab);
        v.template select<128, 1>(128) = eight<S3, S * 2 + 1, ODD>(raw, tab);
        simd<uint32_t, 16> n = (byte<106 + G / 2, ODD>(raw) >> (G % 2 * 4)) & 15u;
        const simd<float, 32> sc = twice((convert<float>(n) * 2.f + 1.f) * fp16<0, ODD>(raw));
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            simd<half_t, 32> h = v.template bit_cast_view<half_t>().template select<32, 1>(p * 32);
            o.template select<32, 1>(p * 32) = convert<half_t>(simd<float, 32>(convert<float>(h) * sc));
        }
    } else {
        simd<float, 32> sc, mn;
        if constexpr (F == Q6K) {
            simd<uint32_t, 16> b = byte<192 + S, ODD>(raw);
            sc = twice(convert<float>(simd<int32_t, 16>(simd<int32_t, 16>(b << 24) >> 24)) * fp16<208, ODD>(raw));
        } else if constexpr (F == XS4) {
            simd<uint32_t, 16> l = ((byte<4 + G / 2, ODD>(raw) >> (G % 2 * 4)) & 15u) | (((byte<2 + G / 4, ODD>(raw) >> (G % 4 * 2)) & 3u) << 4);
            sc = twice(fp16<0, ODD>(raw) * convert<float>(simd<int32_t, 16>(simd<int32_t, 16>(l) - 32)));
        } else {
            simd<uint32_t, 16> a, b;
            if constexpr (G < 4) { a = byte<4 + G, ODD>(raw) & 63u; b = byte<8 + G, ODD>(raw) & 63u; }
            else {
                a = (byte<8 + G, ODD>(raw) & 15u) | ((byte<G, ODD>(raw) >> 6) << 4);
                b = (byte<8 + G, ODD>(raw) >> 4) | ((byte<4 + G, ODD>(raw) >> 6) << 4);
            }
            sc = twice(fp16<0, ODD>(raw) * convert<float>(a));
            mn = twice(fp16<2, ODD>(raw) * convert<float>(b));
        }
        auto pair = [&]<int P>() SYCL_ESIMD_FUNCTION {
            simd<float, 32> f;
            if constexpr (F == Q6K) {
                simd<uint16_t, 32> q = ((two<G / 4 * 64 + G % 2 * 32 + H * 16 + 2 * P, ODD>(raw) >> (G % 4 / 2 * 4)) & uint16_t(15))
                    | (((two<128 + G / 4 * 32 + H * 16 + 2 * P, ODD>(raw) >> (G % 4 * 2)) & uint16_t(3)) << 4);
                f = convert<float>(simd<int16_t, 32>(simd<int16_t, 32>(q) - int16_t(32))) * sc;
            } else if constexpr (F == XS4) {
                simd<uint16_t, 32> q = (two<8 + G * 16 + 2 * P, ODD>(raw) >> (H * 4)) & uint16_t(15);
                f = convert<float>(iq4nl_half(q)) * sc;
            } else {
                constexpr int HI = F == Q5K;
                simd<uint16_t, 32> q = (two<16 + HI * 32 + G / 2 * 32 + H * 16 + 2 * P, ODD>(raw) >> (G % 2 * 4)) & uint16_t(15);
                if constexpr (HI) q |= ((two<16 + H * 16 + 2 * P, ODD>(raw) >> G) & uint16_t(1)) << 4;
                f = convert<float>(q) * sc - mn;
            }
            o.template select<32, 1>(P * 32) = convert<half_t>(f);
        };
        pair.template operator()<0>(); pair.template operator()<1>(); pair.template operator()<2>(); pair.template operator()<3>();
        pair.template operator()<4>(); pair.template operator()<5>(); pair.template operator()<6>(); pair.template operator()<7>();
    }
    return o;
}

// Eine Zeile holt eine Cachezeile je Spur vor.
ESIMD_INLINE void ahead(const uint8_t *w, simd<uint32_t, 16> at) { x::lsc_prefetch<uint32_t, 1, x::lsc_data_size::u32, C, C, 16>((const uint32_t *)w, at); }

// Spalten 16 c bis 16 c + 15, Zeilen ab 8 m0 in B Kacheln zu 8. Spalten und Kacheln hinter dem Rand rechnen mit den letzten gültigen,
// der 2D-Schreibzugriff verwirft sie.
template<Fmt F, int B> ESIMD_INLINE void direct(const half_t *a, const uint8_t *w, float *out, const uint8_t *tab, uint32_t rows, uint32_t k, uint32_t n, uint32_t c, uint32_t m0) {
    constexpr uint32_t STEPS = UNIT<F> / 16, BY = BYTES<F>, LINES = (BY + 126) / 64;
    constexpr uint32_t DEEP = F == BF ? 6 : 2; // so viele Einheiten voraus
    const uint32_t kt = k / 16, mts = (rows + 7) / 8, units = k / UNIT<F>, row = units * BY;
    simd<uint32_t, 16> rn(c * 16, 1);
    rn = es::min(rn, simd<uint32_t, 16>(n - 1));
    const simd<uint32_t, 16> at = rn * row;
    const half_t *pa[B];
#pragma unroll
    for (int i = 0; i < B; ++i) pa[i] = a + (size_t)(m0 + i < mts ? m0 + i : mts - 1) * kt * 128;
    simd<float, B * 128> acc = 0.f;
    simd<uint32_t, WORDS<F> * 16> raw;
    for (uint32_t u = 1; u < DEEP && u < units; ++u)
#pragma unroll
        for (uint32_t l = 0; l < LINES; ++l) ahead(w, simd<uint32_t, 16>(at + ((u * BY + l * 64 < row ? u * BY + l * 64 : row - 4) & ~3u)));
    auto unit = [&]<bool ODD>(uint32_t u) SYCL_ESIMD_FUNCTION {
        if (u + DEEP < units)
#pragma unroll
            for (uint32_t l = 0; l < LINES; ++l) ahead(w, simd<uint32_t, 16>(at + (((u + DEEP) * BY + l * 64 < row ? (u + DEEP) * BY + l * 64 : row - 4) & ~3u)));
        raw_load<F>(raw, w, simd<uint32_t, 16>(at + (u * BY - ODD * 2)));
        auto step = [&]<int S>() SYCL_ESIMD_FUNCTION {
            const uint32_t s = u * STEPS + S;
            if constexpr (S % 4 == 0) if (s + 4 < kt)
#pragma unroll
                for (int i = 0; i < B; ++i)
#pragma unroll
                    for (int q = 0; q < 4; ++q) x::lsc_prefetch<uint64_t, 32, x::lsc_data_size::default_size, C, C>((const uint64_t *)(pa[i] + (size_t)(s + 4 + q) * 128));
            simd<half_t, 256> b = dense_weights<F, S, ODD>(raw, tab);
#pragma unroll
            for (int i = 0; i < B; ++i) {
                simd<uint64_t, 32> av = get<256>(pa[i] + (size_t)s * 128);
                simd<half_t, 128> v = av.template bit_cast_view<half_t>();
                simd<float, 128> t = acc.template select<128, 1>(i * 128);
                acc.template select<128, 1>(i * 128) = xmx::dpas<8, 8, float, float, half_t, half_t>(t, b, v);
            }
        };
        [&]<int... S>(std::integer_sequence<int, S...>) SYCL_ESIMD_FUNCTION { (step.template operator()<S>(), ...); }(std::make_integer_sequence<int, STEPS>());
    };
    for (uint32_t u = 0; u < units; ++u) {
        if constexpr (BY % 4 != 0) { if (u & 1) { unit.template operator()<true>(u); continue; } }
        unit.template operator()<false>(u);
    }
#pragma unroll
    for (int i = 0; i < B; ++i) if (m0 + i < mts) {
        simd<float, 128> t = acc.template select<128, 1>(i * 128);
        x::lsc_store_2d<float, 16, 8, WB, WB>(out, n * 4 - 1, rows - 1, n * 4 - 1, c * 16, (m0 + i) * 8, t);
    }
}
#ifndef CHECK_ON_CPU
#define DIRECT(NAME, F) struct NAME { \
    const half_t *a; const uint8_t *w; float *out; const uint8_t *tab; uint32_t rows, k, n, tiles; /* 8er-Kacheln je Thread */ \
    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL { \
        const uint32_t c = it.get_global_id(2), m = it.get_global_id(1) * tiles, left = (rows + 7) / 8 - m, b = left < tiles ? left : tiles; \
        if (c * 16 >= n) return; \
        if (b > 4) direct<F, 8>(a, w, out, tab, rows, k, n, c, m); \
        else if (b > 2) direct<F, 4>(a, w, out, tab, rows, k, n, c, m); \
        else if (b == 2) direct<F, 2>(a, w, out, tab, rows, k, n, c, m); \
        else direct<F, 1>(a, w, out, tab, rows, k, n, c, m); } };
DIRECT(ik_fd_q6, Q6K) DIRECT(ik_fd_q5, Q5K) DIRECT(ik_fd_q4, Q4K) DIRECT(ik_fd_xs4, XS4) DIRECT(ik_fd_s3, S3) DIRECT(ik_fd_bf16, BF)
void ikarus_instantiate_esimd_direct(sycl::queue &q) {
    sycl::nd_range<3> r({1, 1, 1}, {1, 1, 1});
#define GO(T) q.submit([&](sycl::handler &h) { h.parallel_for<T>(r, T{}); });
    GO(ik_fd_q6) GO(ik_fd_q5) GO(ik_fd_q4) GO(ik_fd_xs4) GO(ik_fd_s3) GO(ik_fd_bf16)
}
#endif
