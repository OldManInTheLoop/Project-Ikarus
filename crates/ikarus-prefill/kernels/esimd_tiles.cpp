// Expertenkacheln im Prefill von Flash-Next (Vorlage: esimd_nano.cpp). Ein Thread entpackt 16 Ausgabespalten der Gewichte in seine
// Register und rechnet sie sofort mit allen Zeilen der Kachel. Nichts wartet auf fremdes Entpacken: Der frühere Kernel legte die
// Gewichte in den SLM und brauchte 18 us je Kachel, egal wie viele Zeilen (gemessen). Nur die Eingaben holt die Gruppe gemeinsam.
//   tiles[t] = (Platz in 64 Byte, erster 8er-Block, Zeilen bis 128, 0), slot[8 * Block + r] = Zeile * TOP + Rang oder ~0
//   x FP16 [Zeilen][K], mid FP16 [Block][N/16][8][16], out FP16 oder FP32 [Eintrag][N]
// Gewichte und Skalen in FP16, Summen in FP32.
#include "esimd_vnni.hpp"
constexpr uint32_t THREADS = 16, TOP = 10;

// Skala der 16 K-Werte ab 16 S, je Zeile zweimal.
template<Fmt F, int S, bool ODD, int M> ESIMD_INLINE simd<half_t, 32> scale(simd<uint32_t, M> &raw) {
    simd<uint16_t, 16> d16 = word<0, ODD>(raw);
    simd<float, 16> d = convert<float>(simd<half_t, 16>(d16.template bit_cast_view<half_t>()));
    simd<uint32_t, 16> n;
    if constexpr (F == XXS2) n = byte<2 + S / 2 * 8 + 7, ODD>(raw) >> 4;
    else if constexpr (F == XXS3) n = byte<66 + S / 2 * 4 + 3, ODD>(raw) >> 4;
    else if constexpr (F == S3) n = (byte<106 + S / 4, ODD>(raw) >> (S / 2 % 2 * 4)) & 15u;
    else n = (byte<(F == XS2 ? 66 : 74) + S / 2, ODD>(raw) >> (S % 2 * 4)) & 15u;
    simd<float, 16> f = F == S3 ? simd<float, 16>((convert<float>(n) * 2.f + 1.f) * d) : simd<float, 16>((convert<float>(n) + 0.5f) * (d * (F == XXS3 ? 0.5f : 0.25f)));
    simd<half_t, 16> h = convert<half_t>(f);
    return h.template replicate_vs_w_hs<16, 1, 2, 0>(0);
}
// Gewichte der 16 K-Werte ab 16 S im VNNI-Format.
template<Fmt F, int S, bool ODD, int M> ESIMD_INLINE simd<half_t, 256> weights(simd<uint32_t, M> &raw, const uint8_t *tab) {
    simd<half_t, 256> o;
    if constexpr (F <= S3) {
        simd<uint16_t, 256> v;
        v.template select<128, 1>(0) = eight<F, S * 2, ODD>(raw, tab);
        v.template select<128, 1>(128) = eight<F, S * 2 + 1, ODD>(raw, tab);
        simd<half_t, 32> sc = scale<F, S, ODD>(raw);
#pragma unroll
        for (int p = 0; p < 8; ++p) { simd<half_t, 32> h = v.template bit_cast_view<half_t>().template select<32, 1>(p * 32); o.template select<32, 1>(p * 32) = h * sc; }
    } else {
        // 64 K-Werte je Ladevorgang. Q2_0: (Skala, 16 Bytes zu vier 2-Bit-Werten), IQ4_NL: zweimal (Skala, 16 Bytes: erst alle unteren Halbbytes)
        constexpr int B = F == NL ? S / 2 * 18 : 0;
        simd<uint16_t, 16> d16 = word<B, ODD>(raw);
        simd<uint16_t, 32> d2 = d16.template replicate_vs_w_hs<16, 1, 2, 0>(0);
        simd<half_t, 32> d = d2.template bit_cast_view<half_t>();
        auto pair = [&]<int P>() SYCL_ESIMD_FUNCTION {
            simd<half_t, 32> h;
            if constexpr (F == Q2) {
                simd<uint16_t, 16> c = word<2 + S * 4 + P / 4 * 2, ODD>(raw);
                const simd<uint16_t, 2> by(P % 4 * 4, 2);
                simd<int16_t, 32> v = (c.template replicate_vs_w_hs<16, 1, 2, 0>(0) >> simd<uint16_t, 32>(by.template replicate<16>())) & uint16_t(3);
                h = convert<half_t>(simd<int16_t, 32>(v - int16_t(1)));
            } else {
                simd<uint16_t, 16> c = word<B + 2 + P * 2, ODD>(raw);
                simd<uint16_t, 32> v;
                v.template select<16, 2>(0) = c >> (S % 2 * 4);
                v.template select<16, 2>(1) = c >> (8 + S % 2 * 4);
                h = iq4nl_half(v & uint16_t(15));
            }
            o.template select<32, 1>(P * 32) = h * d;
        };
        pair.template operator()<0>(); pair.template operator()<1>(); pair.template operator()<2>(); pair.template operator()<3>();
        pair.template operator()<4>(); pair.template operator()<5>(); pair.template operator()<6>(); pair.template operator()<7>();
    }
    return o;
}

// Im SLM steht Block i beim Schritt s an s * B + i, je 256 Bytes. So viele K-Werte der Eingabe liegen je Durchgang im SLM.
template<bool DOWN, int B> constexpr uint32_t PART = DOWN ? (B <= 4 ? 640 : B <= 8 ? 320 : 192) : (B == 1 ? 2560 : B == 2 ? 1280 : B <= 4 ? 512 : 256);
constexpr uint32_t SLM = 65536;

// 16 Spalten ab `col`, B Blöcke zu 8 Zeilen, davon `have` belegt. `in(Block, Schritt)`: 64 K-Werte von 8 Zeilen als vier Kacheln.
template<Fmt F, int B, typename In> ESIMD_INLINE void multiply(simd<float, B * 128> &acc, sycl::nd_item<3> it, const uint8_t *w, uint32_t col, uint32_t have, const uint8_t *tab, In in) {
    constexpr bool DOWN = F >= Q2;
    constexpr uint32_t K = DOWN ? 640 : 2560, UNIT = DOWN ? 64 : 256, BY = F == Q2 ? 18 : F == NL ? 36 : NB[F < Q2 ? F : 0], P = PART<DOWN, B>;
    const uint32_t lid = it.get_local_id(2);
    const simd<uint32_t, 16> rows((col)*(K / UNIT * BY), K / UNIT * BY);
    simd<uint32_t, WORDS<F> * 16> raw;
    acc = 0.f;
    auto unit = [&]<bool ODD>(uint32_t u) SYCL_ESIMD_FUNCTION {
        raw_load<F>(raw, w, simd<uint32_t, 16>(rows + (u * BY - ODD * 2)));
        const uint32_t at = u * UNIT % P / 16;
        auto step = [&]<int S>() SYCL_ESIMD_FUNCTION {
            simd<half_t, 256> b = weights<F, S, ODD>(raw, tab);
#pragma unroll
            for (int i = 0; i < B; i += 2) {
                constexpr int L = B == 1 ? 1 : 2;
                simd<uint64_t, 32 * L> a = x::lsc_slm_block_load<uint64_t, 32 * L>(((at + S) * B + i) * 256);
#pragma unroll
                for (int j = 0; j < L; ++j) {
                    simd<half_t, 128> v = a.template bit_cast_view<half_t>().template select<128, 1>(j * 128);
                    simd<float, 128> t = acc.template select<128, 1>((i + j) * 128);
                    acc.template select<128, 1>((i + j) * 128) = xmx::dpas<8, 8, float, float, half_t, half_t>(t, b, v);
                }
            }
        };
        [&]<int... S>(std::integer_sequence<int, S...>) SYCL_ESIMD_FUNCTION { (step.template operator()<S>(), ...); }(std::make_integer_sequence<int, UNIT / 16>());
    };
    for (uint32_t k = 0; k < K; k += P) {
        if (k) barrier();
        const uint32_t n = (K - k < P ? K - k : P) / 64;
        for (uint32_t j = lid; j < have * n; j += THREADS) {
            simd<uint64_t, 128> v = in(j / n, k / 64 + j % n);
#pragma unroll
            for (int q = 0; q < 4; ++q) x::lsc_slm_block_store<uint64_t, 32>(((j % n * 4 + q) * B + j / n) * 256, simd<uint64_t, 32>(v.template select<32, 1>(q * 32)));
        }
        barrier();
        // Ungerade Blöcke liegen bei IQ und Q2_0 zwei Bytes neben einem Doppelwort.
        for (uint32_t u = k / UNIT; u < (k + n * 64) / UNIT; ++u) {
            if (F != NL && (u & 1)) { if constexpr (F != NL) unit.template operator()<true>(u); } else unit.template operator()<false>(u);
        }
    }
}

struct Tile { uint32_t place, block, rows; };
ESIMD_INLINE Tile tile_at(const uint32_t *tiles, uint32_t t) {
    simd<uint32_t, 4> v = block_load<uint32_t, 4>(tiles + t * 4, properties{alignment<4>});
    return {v[0], v[1], v[2]};
}

template<Fmt F, int B> ESIMD_INLINE void gate_up(sycl::nd_item<3> it, const half_t *xr, const uint8_t *gate, const uint8_t *up, half_t *mid, Tile t, const uint8_t *tab, const uint32_t *slot, uint32_t have) {
    const uint32_t lid = it.get_local_id(2), side = lid & 1, ct = it.get_group(2) * (THREADS / 2) + lid / 2;
    simd<float, B * 128> acc;
    multiply<F, B>(acc, it, (side ? up : gate) + (size_t)t.place * 64, ct * 16, have, tab, [&](uint32_t block, uint32_t k) SYCL_ESIMD_FUNCTION {
        simd<uint32_t, 8> s = block_load<uint32_t, 8>(slot + (t.block + block) * 8, properties{alignment<4>});
        s.merge(0u, s == ~0u); // Fülleinträge rechnen mit Zeile 0, `down` verwirft sie
        const simd<uint64_t, 8> at = (uint64_t)(xr + k * 64) + convert<uint64_t>(simd<uint32_t, 8>(s / TOP)) * uint64_t(2560 * 2);
        simd<uint64_t, 128> o;
        simd<uint64_t, 128> v;
#pragma unroll
        for (int r = 0; r < 8; ++r) v.template select<16, 1>(r * 16) = get<128>((const void *)(uint64_t)at[r]);
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int r = 0; r < 8; ++r) o.template select<4, 1>(q * 32 + r * 4) = v.template select<4, 1>(r * 16 + q * 4);
        return o;
    });
    // silu(gate) * up: Jede Seite rechnet die Hälfte der Blöcke und bekommt dafür die Summen der anderen.
    constexpr int MINE = (B + 1) / 2;
    barrier();
    const uint32_t box = (lid / 2) * B * 512;
#pragma unroll
    for (int i = 0; i < B; ++i) if ((i < MINE) == (side == 0)) x::lsc_slm_block_store<float, 128 / 2, x::lsc_data_size::default_size>(box + i * 512, simd<float, 64>(acc.template select<64, 1>(i * 128))),
        x::lsc_slm_block_store<float, 64, x::lsc_data_size::default_size>(box + i * 512 + 256, simd<float, 64>(acc.template select<64, 1>(i * 128 + 64)));
    barrier();
#pragma unroll
    for (int i = 0; i < B; ++i) if ((i < MINE) == (side == 1) && uint32_t(i) < have) {
        simd<float, 128> o, m = acc.template select<128, 1>(i * 128);
        o.template select<64, 1>(0) = x::lsc_slm_block_load<float, 64>(box + i * 512);
        o.template select<64, 1>(64) = x::lsc_slm_block_load<float, 64>(box + i * 512 + 256);
        simd<float, 128> g = side ? o : m, u = side ? m : o;
        simd<half_t, 128> h = convert<half_t>(simd<float, 128>(g * es::inv(simd<float, 128>(es::exp(simd<float, 128>(-g)) + 1.f)) * u));
        x::lsc_block_store<uint64_t, 32, x::lsc_data_size::default_size, WB, WB>((uint64_t *)(mid + ((size_t)(t.block + i) * 40 + ct) * 128), simd<uint64_t, 32>(h.template bit_cast_view<uint64_t>()));
    }
}
template<Fmt F, int B> ESIMD_INLINE void down(sycl::nd_item<3> it, const half_t *mid, const uint8_t *w, float *out, Tile t, const uint32_t *slot, uint32_t have, uint32_t half) {
    const uint32_t ct = it.get_global_id(2);
    simd<float, B * 128> acc;
    multiply<F, B>(acc, it, w + (size_t)t.place * 64, ct * 16, have, nullptr, [&](uint32_t block, uint32_t k) SYCL_ESIMD_FUNCTION {
        const half_t *p = mid + ((size_t)(t.block + block) * 40 + k * 4) * 128;
        simd<uint64_t, 128> v;
        v.template select<64, 1>(0) = get<512>(p);
        v.template select<64, 1>(64) = get<512>(p + 256);
        return v;
    });
#pragma unroll
    for (int i = 0; i < B; ++i) if (uint32_t(i) < have) {
        simd<uint32_t, 8> to = block_load<uint32_t, 8>(slot + (t.block + i) * 8, properties{alignment<4>});
        simd<float, 128> v = acc.template select<128, 1>(i * 128);
        simd<half_t, 128> h = convert<half_t>(v);
#pragma unroll
        for (int r = 0; r < 8; ++r) if (to[r] != ~0u) {
            const size_t at = (size_t)to[r] * 2560 + ct * 16;
            if (half) { simd<half_t, 16> o = h.template select<16, 1>(r * 16); x::lsc_block_store<uint32_t, 8, x::lsc_data_size::default_size, WB, WB>((uint32_t *)((half_t *)out + at), simd<uint32_t, 8>(o.template bit_cast_view<uint32_t>())); }
            else x::lsc_block_store<float, 16, x::lsc_data_size::default_size, WB, WB>(out + at, simd<float, 16>(v.template select<16, 1>(r * 16)));
        }
    }
}
#define SIZES(CALL) if (b > 12) CALL(16); else if (b > 8) CALL(12); else if (b > 6) CALL(8); else if (b > 4) CALL(6); else if (b > 2) CALL(4); else if (b == 2) CALL(2); else CALL(1);
#define GU(NAME, F) struct NAME { \
    const half_t *a; const uint8_t *gate, *up; half_t *mid; const uint32_t *tiles; const uint8_t *tab; const uint32_t *slot; \
    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL { \
        slm_init<SLM>(); \
        const Tile t = tile_at(tiles, it.get_group(1)); \
        const uint32_t b = (t.rows + 7) / 8; \
        SIZES(CALL_GU) } };
#define DN(NAME, F) struct NAME { \
    const half_t *mid; const uint8_t *w; float *out; const uint32_t *tiles, *slot; uint32_t half; \
    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL { \
        slm_init<SLM>(); \
        const Tile t = tile_at(tiles, it.get_group(1)); \
        const uint32_t b = (t.rows + 7) / 8; \
        SIZES(CALL_DN) } };
#define CALL_GU(B) gate_up<XXS2, B>(it, a, gate, up, mid, t, tab, slot, b)
GU(ik_fx_gu_iq2xxs, XXS2)
#undef CALL_GU
#define CALL_GU(B) gate_up<XS2, B>(it, a, gate, up, mid, t, tab, slot, b)
GU(ik_fx_gu_iq2xs, XS2)
#undef CALL_GU
#define CALL_GU(B) gate_up<S2, B>(it, a, gate, up, mid, t, tab, slot, b)
GU(ik_fx_gu_iq2s, S2)
#undef CALL_GU
#define CALL_GU(B) gate_up<XXS3, B>(it, a, gate, up, mid, t, tab, slot, b)
GU(ik_fx_gu_iq3xxs, XXS3)
#undef CALL_GU
#define CALL_GU(B) gate_up<S3, B>(it, a, gate, up, mid, t, tab, slot, b)
GU(ik_fx_gu_iq3s, S3)
#define CALL_DN(B) down<Q2, B>(it, mid, w, out, t, slot, b, half)
DN(ik_fx_dn_q2, Q2)
#undef CALL_DN
#define CALL_DN(B) down<NL, B>(it, mid, w, out, t, slot, b, half)
DN(ik_fx_dn_iq4nl, NL)

void ikarus_instantiate_esimd_tiles(sycl::queue &q) {
    sycl::nd_range<3> r({1, 1, 1}, {1, 1, 1});
#define GO(T) q.submit([&](sycl::handler &h) { h.parallel_for<T>(r, T{}); });
    GO(ik_fx_gu_iq2xxs) GO(ik_fx_gu_iq2xs) GO(ik_fx_gu_iq2s) GO(ik_fx_gu_iq3xxs) GO(ik_fx_gu_iq3s) GO(ik_fx_dn_q2) GO(ik_fx_dn_iq4nl)
}
