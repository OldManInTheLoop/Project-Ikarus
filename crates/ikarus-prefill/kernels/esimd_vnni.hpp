// Gewichte für 16 Ausgabespalten zugleich laden und im VNNI-Format entpacken: Je Spur eine Zeile der Gewichte, die Rohdaten stehen
// dann schon in der Reihenfolge, die DPAS braucht. Für esimd_tiles.cpp (Experten) und esimd_direct.cpp (dichte Produkte).
#pragma once
#include "esimd_rows.hpp"
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace x = sycl::ext::intel::experimental::esimd;
namespace es = sycl::ext::intel::esimd;
using half_t = sycl::half;
constexpr auto C = x::cache_hint::cached;
constexpr auto WB = x::cache_hint::write_back;
enum Fmt { XXS2, XS2, S2, XXS3, S3, Q2, NL, Q6K, Q5K, Q4K, XS4, BF };
constexpr int NB[] = {66, 74, 82, 98, 110};
// Beträge als FP16 in `tables` (row_experts.rs): 8 Werte je Eintrag bei 2 Bit, 4 bei 3 Bit.
constexpr uint32_t HGRID[] = {63488, 67584, 75776, 92160, 94208};

template<int BY> ESIMD_INLINE simd<uint64_t, BY / 8> get(const void *p) {
    return x::lsc_block_load<uint64_t, BY / 8, x::lsc_data_size::default_size, C, C>((const uint64_t *)p);
}
// `E` Doppelwörter je Spur: [Doppelwort][Spur]
template<int E, int L> ESIMD_INLINE simd<uint32_t, E * L> gather32(const void *p, simd<uint32_t, L> at) {
    return x::lsc_gather<uint32_t, E, x::lsc_data_size::u32, C, C, L, uint32_t>((const uint32_t *)p, at);
}

// Rohdaten eines Blocks von 256 K-Werten, für 16 Zeilen der Gewichte zugleich: raw[Doppelwort][Zeile].
template<Fmt F> constexpr int WORDS = F == Q2 ? 5 : F == NL ? 9 : F == XXS2 ? 17 : F == XS2 ? 19 : F == S2 ? 21 : F == XXS3 ? 25 : F == S3 ? 28 : F == Q6K ? 53 : F == Q5K ? 44 : F == Q4K ? 36 : F == XS4 ? 34 : 32;
template<Fmt F> ESIMD_INLINE void raw_load(simd<uint32_t, WORDS<F> * 16> &raw, const uint8_t *w, simd<uint32_t, 16> at) {
    constexpr int W = WORDS<F>;
    if constexpr (W >= 8)
#pragma unroll
        for (int i = 0; i + 8 <= W; i += 8) raw.template select<128, 1>(i * 16) = gather32<8, 16>(w, simd<uint32_t, 16>(at + i * 4));
    constexpr int R = W % 8, D = W - R;
    if constexpr (R & 4) raw.template select<64, 1>(D * 16) = gather32<4, 16>(w, simd<uint32_t, 16>(at + D * 4));
    constexpr int D2 = D + (R & 4);
    if constexpr ((R & 3) == 3) raw.template select<48, 1>(D2 * 16) = gather32<3, 16>(w, simd<uint32_t, 16>(at + D2 * 4));
    if constexpr ((R & 3) == 2) raw.template select<32, 1>(D2 * 16) = gather32<2, 16>(w, simd<uint32_t, 16>(at + D2 * 4));
    if constexpr ((R & 3) == 1) raw.template select<16, 1>(D2 * 16) = gather32<1, 16>(w, simd<uint32_t, 16>(at + D2 * 4));
}
// Byte B des Blocks je Zeile. Ungerade Blöcke beginnen zwei Bytes hinter der Ladeadresse (ODD).
template<int B, bool ODD, int M> ESIMD_INLINE simd<uint32_t, 16> byte(simd<uint32_t, M> &raw) {
    constexpr int A = B + ODD * 2;
    simd<uint8_t, 16> b = raw.template bit_cast_view<uint8_t>().template select<16, 4>(A / 4 * 64 + A % 4);
    return convert<uint32_t>(b);
}
template<int B, bool ODD, int M> ESIMD_INLINE simd<uint16_t, 16> word(simd<uint32_t, M> &raw) {
    constexpr int A = B + ODD * 2;
    return raw.template bit_cast_view<uint16_t>().template select<16, 2>(A / 4 * 32 + A % 4 / 2);
}
// Acht K-Werte: Beträge aus der Tabelle, Vorzeichen aus den Bits von `s`. Ergebnis im VNNI-Format [4 Paare][16 Zeilen][2].
template<Fmt F, int G, bool ODD, int M> ESIMD_INLINE simd<uint16_t, 128> eight(simd<uint32_t, M> &raw, const uint8_t *tab) {
    simd<uint16_t, 16> s;
    simd<uint32_t, 64> v;
    if constexpr (F <= S2) {
        simd<uint32_t, 16> i;
        if constexpr (F == XS2) {
            simd<uint16_t, 16> q = word<2 + G * 2, ODD>(raw);
            i = convert<uint32_t>(simd<uint16_t, 16>(q & uint16_t(511)));
            s = q >> 9;
        } else if constexpr (F == XXS2) {
            i = byte<2 + G / 4 * 8 + G % 4, ODD>(raw);
            // sieben Bits ab 7 * (G % 4) im zweiten Wort
            constexpr int B = 7 * (G % 4);
            simd<uint32_t, 16> a = byte<6 + G / 4 * 8 + B / 8, ODD>(raw);
            if constexpr (B % 8 > 1) a |= byte<6 + G / 4 * 8 + B / 8 + 1, ODD>(raw) << 8;
            s = convert<uint16_t>(simd<uint32_t, 16>((a >> (B % 8)) & 127u));
        } else {
            i = byte<2 + G, ODD>(raw) | (((byte<66 + G / 4, ODD>(raw) >> (2 * (G % 4))) & 3u) << 8);
            s = convert<uint16_t>(byte<34 + G, ODD>(raw));
        }
        v = gather32<4, 16>(tab + HGRID[F], simd<uint32_t, 16>(i << 4));
    } else {
        simd<uint32_t, 32> i;
        i.template select<16, 1>(0) = byte<2 + G * 2, ODD>(raw);
        i.template select<16, 1>(16) = byte<3 + G * 2, ODD>(raw);
        if constexpr (F == XXS3) {
            constexpr int B = 7 * (G % 4);
            simd<uint32_t, 16> a = byte<66 + G / 4 * 4 + B / 8, ODD>(raw);
            if constexpr (B % 8 > 1) a |= byte<66 + G / 4 * 4 + B / 8 + 1, ODD>(raw) << 8;
            s = convert<uint16_t>(simd<uint32_t, 16>((a >> (B % 8)) & 127u));
        } else {
            simd<uint32_t, 16> h = byte<66 + G / 4, ODD>(raw);
            i.template select<16, 1>(0) |= ((h >> (G % 4 * 2)) & 1u) << 8;
            i.template select<16, 1>(16) |= ((h >> (G % 4 * 2 + 1)) & 1u) << 8;
            s = convert<uint16_t>(byte<74 + G, ODD>(raw));
        }
        simd<uint32_t, 64> t = gather32<2, 32>(tab + HGRID[F], simd<uint32_t, 32>(i << 3)); // [2 Paare][erste, zweite Hälfte][Zeile]
        v.template select<16, 1>(0) = t.template select<16, 1>(0);
        v.template select<16, 1>(16) = t.template select<16, 1>(32);
        v.template select<16, 1>(32) = t.template select<16, 1>(16);
        v.template select<16, 1>(48) = t.template select<16, 1>(48);
    }
    if constexpr (F == XXS2 || F == XS2 || F == XXS3) s |= convert<uint16_t>(simd<uint32_t, 16>((cbit(convert<uint32_t>(s)) & 1u) << 7));
    simd<uint16_t, 32> s2 = s.template replicate_vs_w_hs<16, 1, 2, 0>(0);
    simd<uint16_t, 128> o = v.template bit_cast_view<uint16_t>();
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const simd<uint16_t, 2> by(15 - 2 * p, uint16_t(-1));
        o.template select<32, 1>(p * 32) ^= (s2 << simd<uint16_t, 32>(by.template replicate<16>())) & uint16_t(0x8000);
    }
    return o;
}
