// IQ-Formate der Experten von Flash-Next entpacken (esimd_experts.cpp, esimd_gemm.cpp).
#pragma once
#include "esimd_rows.hpp"

enum Fmt { XXS2, XS2, S2, XXS3, S3 };
constexpr int NB[] = {66, 74, 82, 98, 110};
// Versätze in `tables` (row_experts.rs), 2-Bit-Raster je 8 Bytes, 3-Bit-Raster je 4 Bytes und Vorzeichenmuster.
// Tabellenzugriffe sind knapp (gemessen rund 8 Takte je 32 Werte, geteilt von 8 EUs): `down` rechnet deshalb ohne.
constexpr uint32_t GRID[] = {0, 2048, 6144, 14336, 30720};
// Dieselben Beträge als FP16, 16 Bytes je Eintrag bei 2 Bit, 8 bei IQ3_XXS. FP16 nach FP32 geht auf Xe2 dicht gepackt,
// ganze Zahlen müssten erst gespreizt werden (zwei Takte je 32 Werte).
constexpr uint32_t HGRID[] = {63488, 67584, 75776, 92160};

ESIMD_INLINE void lookup_half(const uint8_t *t, simd<uint32_t, 32> o, simd<sycl::half, 256> &out, int j) {
    simd<uint64_t, 32> v = gather<uint64_t, 32>(reinterpret_cast<const uint64_t *>(t), o);
    out.template select<128, 1>(128 * j) = v.template bit_cast_view<sycl::half>();
}
// Je 8 Gewichte ein Eintrag aus zwei Hälften, in der Reihenfolge der Gewichte.
ESIMD_INLINE void lookup_half8(const uint8_t *t, simd<uint32_t, 32> i, simd<sycl::half, 256> &out) {
    const simd<uint32_t, 2> part(0, 8);
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        simd<uint32_t, 16> k = i.template select<16, 1>(16 * j) * 16u;
        lookup_half(t, simd<uint32_t, 32>(k.template replicate_vs_w_hs<16, 1, 2, 0>(0) + simd<uint32_t, 32>(part.template replicate<16>())), out, j);
    }
}

// Ein Block (256 Gewichte) als int8 oder FP16. Ohne SIGNED sind es Beträge, die Vorzeichen stehen als acht Masken in `sg`.
// SIGNED: Vorzeichen aus der Tabelle, nur 3 Bit und int8.
template <Fmt F, typename T = int8_t, bool SIGNED = (F >= XXS3)>
ESIMD_INLINE void decode(simd<uint8_t, 112> raw, const uint8_t *tab, simd<T, 256> &out, simd<float, 16> &sc, simd<uint32_t, 8> &sg) {
    constexpr bool HALF = std::is_same_v<T, sycl::half>;
    static_assert(!SIGNED || (F >= XXS3 && !HALF));
    const float d = simd<float, 1>(simd<sycl::half, 1>(raw.template select<2, 1>(0).template bit_cast_view<sycl::half>()))[0];
    simd<uint8_t, 256> v;
    if constexpr (F == XXS2 || F == XXS3) {
        simd<uint32_t, 8> aux;
        if constexpr (F == XXS2) { simd<uint8_t, 64> q = raw.template select<64, 1>(2); aux = q.template bit_cast_view<uint32_t>().template select<8, 2>(1); }
        else { simd<uint8_t, 32> q = raw.template select<32, 1>(66); aux = q.template bit_cast_view<uint32_t>(); }
        sc.template select<8, 1>(0) = (simd<float, 8>(aux >> 28) + 0.5f) * (d * (F == XXS2 ? 0.25f : 0.5f));
        const simd<uint32_t, 4> by(0u, 7u);
        simd<uint32_t, 32> s = aux.template replicate_vs_w_hs<8, 1, 4, 0>(0);
        s = (s >> simd<uint32_t, 32>(by.template replicate<8>())) & 127u;
        s = with_parity<32>(s);
        if constexpr (F == XXS2) {
            simd<uint8_t, 64> q = raw.template select<64, 1>(2);
            simd<uint32_t, 8> g = q.template bit_cast_view<uint32_t>().template select<8, 2>(0);
            simd<uint8_t, 32> g8 = g.template bit_cast_view<uint8_t>();
            if constexpr (HALF) lookup_half8(tab + HGRID[F], convert<uint32_t>(g8), out);
            else v = lookup<uint64_t>(tab + GRID[F], convert<uint32_t>(g8));
            sg = words(s);
        } else {
            simd<uint8_t, 64> g8 = raw.template select<64, 1>(2);
            simd<uint16_t, 64> i = convert<uint16_t>(g8);
            if constexpr (SIGNED) {
                simd<uint16_t, 32> s16 = convert<uint16_t>(s);
                const simd<uint16_t, 2> to(8, uint16_t(-4));
                simd<uint16_t, 64> n = s16.template replicate_vs_w_hs<32, 1, 2, 0>(0);
                i |= (n << simd<uint16_t, 64>(to.template replicate<32>())) & uint16_t(0xF00);
            } else sg = words(s);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                simd<uint16_t, 32> k = i.template select<32, 1>(32 * j);
                if constexpr (HALF) lookup_half(tab + HGRID[F], simd<uint32_t, 32>(convert<uint32_t>(k) * 8u), out, j);
                else v.template select<128, 1>(128 * j) = lookup<uint32_t>(tab + GRID[F], convert<uint32_t>(k));
            }
        }
    } else {
        constexpr int SC = F == XS2 ? 66 : F == S2 ? 74 : 106, NS = F == S3 ? 4 : 8;
        const simd<uint8_t, NS> b8 = raw.template select<NS, 1>(SC);
        const simd<uint16_t, NS> b = convert<uint16_t>(b8);
        simd<uint16_t, 2 * NS> n;
        n.template select<NS, 2>(0) = b & uint16_t(15);
        n.template select<NS, 2>(1) = b >> 4;
        if constexpr (F == S3) {
            sc.template select<8, 1>(0) = (convert<float>(n) * 2.0f + 1.0f) * d;
            simd<uint8_t, 64> g8 = raw.template select<64, 1>(2);
            simd<uint8_t, 32> s8 = raw.template select<32, 1>(74);
            simd<uint8_t, 8> h8 = raw.template select<8, 1>(66);
            simd<uint16_t, 64> i = convert<uint16_t>(g8);
            simd<uint16_t, 32> s = convert<uint16_t>(s8);
            simd<uint16_t, 8> h = convert<uint16_t>(h8);
            const simd<uint16_t, 2> to(9, uint16_t(-4));
            const simd<uint16_t, 8> bit(8, uint16_t(-1));
            simd<uint16_t, 64> ns = s.template replicate_vs_w_hs<32, 1, 2, 0>(0), nh = h.template replicate_vs_w_hs<8, 1, 8, 0>(0);
            if constexpr (SIGNED) i |= (ns << simd<uint16_t, 64>(to.template replicate<32>())) & uint16_t(0x1E00);
            else sg = words(convert<uint32_t>(s8));
            i |= (nh << simd<uint16_t, 64>(bit.template replicate<8>())) & uint16_t(256);
            #pragma unroll
            for (int j = 0; j < 2; ++j) { simd<uint16_t, 32> k = i.template select<32, 1>(32 * j); v.template select<128, 1>(128 * j) = lookup<uint32_t>(tab + GRID[F], convert<uint32_t>(k)); }
        } else {
            sc = (convert<float>(n) + 0.5f) * (d * 0.25f);
            if constexpr (F == XS2) {
                simd<uint8_t, 64> q8 = raw.template select<64, 1>(2);
                simd<uint16_t, 32> q16 = q8.template bit_cast_view<uint16_t>();
                simd<uint32_t, 32> q = convert<uint32_t>(q16);
                if constexpr (HALF) lookup_half8(tab + HGRID[F], simd<uint32_t, 32>(q & 511u), out);
                else v = lookup<uint64_t>(tab + GRID[F], simd<uint32_t, 32>(q & 511u));
                sg = words(with_parity<32>(q >> 9));
            } else {
                simd<uint8_t, 32> g8 = raw.template select<32, 1>(2), s8 = raw.template select<32, 1>(34);
                simd<uint8_t, 8> h8 = raw.template select<8, 1>(66);
                simd<uint16_t, 32> i = convert<uint16_t>(g8);
                simd<uint16_t, 8> h = convert<uint16_t>(h8);
                const simd<uint16_t, 4> bits(8, uint16_t(-2));
                simd<uint16_t, 32> nh = h.template replicate_vs_w_hs<8, 1, 4, 0>(0);
                i |= (nh << simd<uint16_t, 32>(bits.template replicate<8>())) & uint16_t(768);
                if constexpr (HALF) lookup_half8(tab + HGRID[F], convert<uint32_t>(i), out);
                else v = lookup<uint64_t>(tab + GRID[F], convert<uint32_t>(i));
                sg = words(convert<uint32_t>(s8));
            }
        }
    }
    if constexpr (!HALF) out = v.template bit_cast_view<int8_t>();
}

