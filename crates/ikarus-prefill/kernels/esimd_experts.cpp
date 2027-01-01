// Qwen3.8-Flash-Next: Experten für wenige Zeilen (Decode und Prüfschritt), FP32, native ESIMD.
//
// Vorbild XeStrata iq_kernels.cpp (`launch_native_gu`): Gewichte einmal laden und entpacken, dann auf alle Zeilen anwenden,
// die denselben Experten nehmen. Die Eingabe bleibt FP32 statt int8. gate und up laufen im selben Start, SwiGLU am Ende.
// 2 Bit hängt am Rechnen, 3 Bit an den Tabellenzugriffen (docs/rowsel, gate-up-2312.txt). Raster deshalb klein und ohne
// Vorzeichen, als FP16, wo das schneller ist. IQ3_S bleibt int8.
// Eine Zeile ergibt allein und neben anderen dieselben Bits (Bau mit -fp-model=precise, gleiche Rechenfolge für jedes G).
// Zeilen eines Experten beginnen an einer durch 4 teilbaren Adresse, je zwei IQ-Blöcke liegen an festen Versätzen.
// Lesezugriffe reichen höchstens `OVERREAD` Bytes hinter den Experten. Prüfung: examples/flash_gemv_bench.rs.
#include "esimd_iq.hpp"

constexpr uint32_t TOP = 10, UNIT = 64, SHARE = 4;
// Route eines Experten, den ein anderer Start rechnet (Treffer und Nachgeladene getrennt).
constexpr uint32_t SKIP = ~0u;

// Wer rechnet: Je vier Zeilen übernimmt die erste, die einen Experten nimmt, ihn für die übrigen mit.
// Liefert die Zahl der Zeilen (0: nichts zu tun) und ihre Einträge in [R][TOP].
ESIMD_INLINE uint32_t share(sycl::nd_item<3> it, const uint32_t *route, uint32_t &at, simd<uint32_t, SHARE> &e) {
    const uint32_t r = it.get_group(0), slot = it.get_group(1), r0 = r / SHARE * SHARE;
    e = r * TOP + slot;
    at = block_load<uint32_t, 1>(route + e[0])[0];
    if (at == SKIP) return 0;
    uint32_t n = 1;
    const uint32_t end = r0 + SHARE < it.get_group_range(0) ? r0 + SHARE : uint32_t(it.get_group_range(0));
    for (uint32_t q = r0; q < end; ++q) {
        if (q == r) continue;
        simd<uint32_t, 16> v = SKIP;
        v.template select<8, 1>(0) = block_load<uint32_t, 8>(route + q * TOP, properties{alignment<4>});
        v.template select<2, 1>(8) = block_load<uint32_t, 2>(route + q * TOP + 8, properties{alignment<4>});
        const uint32_t hit = pack_mask(v == at);
        if (!hit) continue;
        if (q < r) return 0;
        e[n++] = q * TOP + fbl(hit);
    }
    return n;
}

// a·b + c mit einer Rundung. icpx macht daraus `mad`, die Nachbildung auf der CPU (ikarus-cpu/checks/ref.cpp) setzt fma ein.
#ifndef MLA
#define MLA
template <int N, class B> ESIMD_INLINE simd<float, N> mla(simd<float, N> a, B b, simd<float, N> c) { return a * b + c; }
#endif
// g / (1 + e^-g). Jeder Schritt ist genau gerundet und steht so auch in `silu` von ikarus-cpu: `math.exp` und `math.inv` der Karte runden
// anders als die CPU, und dann hinge ein Text davon ab, wo ein Experte gerechnet wird. Beide Fassungen gemeinsam ändern.
template <int N> ESIMD_INLINE simd<float, N> silu(simd<float, N> g) {
    using V = simd<float, N>;
    const V x = max<float>(V(min<float>(V(-g), 80.0f)), -87.0f), n = rnde<float>(V(x * 1.44269504f));
    const V r = mla(n, 2.12194440e-4f, mla(n, -0.693359375f, x));
    V p = 1.0f / 5040.0f;
    p = mla(p, r, V(1.0f / 720.0f)); p = mla(p, r, V(1.0f / 120.0f)); p = mla(p, r, V(1.0f / 24.0f)); p = mla(p, r, V(1.0f / 6.0f));
    p = mla(p, r, V(0.5f)); p = mla(p, r, V(1.0f)); p = mla(p, r, V(1.0f));
    simd<int32_t, N> e = (convert<int32_t>(n) + 127) << 23;
    V two = e.template bit_cast_view<float>(), power = p * two, d = power + 1.0f;
    simd<int32_t, N> guess = 0x7EF311C7 - simd<int32_t, N>(d.template bit_cast_view<int32_t>());
    V i = guess.template bit_cast_view<float>();
    for (int j = 0; j < 3; ++j) i = mla(i, mla(V(-d), i, V(1.0f)), i);
    // `min` ändert keinen Wert. Es trennt `q` von der letzten Summe: Sonst stehen dort zwei Produkte, und icpx rundete am 31.12.2026 das
    // andere zuerst. Prüfung am Maschinencode: ikarus-cpu/checks/silu_asm.py.
    const V q = min<float>(V(g * i), 3e38f);
    return mla(mla(V(-d), q, g), i, q);
}

// NR Ausgabezeilen von gate und up auf G Zeilen der Eingabe. CH Gewichte je Durchgang (512: zwei IQ-Blöcke in einem Zugriff).
template <Fmt F, int G, int NR, int CH> ESIMD_INLINE void gate_up_rows(const uint8_t *w, uint32_t og, uint32_t ou, const float *x,
        simd<uint32_t, SHARE> e, const uint8_t *tab, float *mid, uint32_t n, uint32_t k, uint32_t n0) {
    constexpr bool TWO = F == XS2 || F == S2;
    using W = std::conditional_t<F == S3, int8_t, sycl::half>;
    const uint32_t row = k / 256 * NB[F];
    simd<float, 32> acc[G][2 * NR];
    #pragma unroll
    for (int t = 0; t < G; ++t) {
        #pragma unroll
        for (int i = 0; i < 2 * NR; ++i) acc[t][i] = 0;
    }
    for (uint32_t p = 0; p < k / CH; ++p) {
        simd<float, CH> a[G];
        #pragma unroll
        for (int t = 0; t < G; ++t) {
            const float *xt = x + (uint64_t)(e[t] / TOP) * k + p * CH;
            #pragma unroll
            for (int i = 0; i < CH / 64; ++i) a[t].template select<64, 1>(i * 64) = block_load<float, 64>(xt + i * 64, properties{alignment<4>});
        }
        #pragma unroll
        for (int i = 0; i < 2 * NR; ++i) {
            const uint8_t *b = w + (i < NR ? og : ou) + (uint64_t)(n0 + i % NR) * row + p * (CH / 256) * NB[F];
            simd<uint8_t, 256> two;
            if constexpr (CH == 512) two = load<64>(b);
            #pragma unroll
            for (int h = 0; h < CH / 256; ++h) {
                simd<uint8_t, 112> raw;
                if constexpr (CH == 512) raw = two.template select<112, 1>(h * NB[F]);
                else {
                    simd<uint8_t, 128> one = load<32>(b - (p & 1) * 2);
                    if (p & 1) raw = one.template select<112, 1>(2); else raw = one.template select<112, 1>(0);
                }
                simd<W, 256> v;
                simd<float, 16> sc;
                simd<uint32_t, 8> sg;
                decode<F, W, false>(raw, tab, v, sc, sg);
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    using Z = std::conditional_t<F == S3, int16_t, sycl::half>;
                    simd<Z, 32> z = convert<Z>(simd<W, 32>(v.template select<32, 1>(c * 32)));
                    z.merge(-z, unpack_mask<32>(uint32_t(sg[c])));
                    const simd<float, 32> f = convert<float>(z);
                    #pragma unroll
                    for (int t = 0; t < G; ++t) {
                        simd<float, 32> y = f * a[t].template select<32, 1>(h * 256 + c * 32);
                        if constexpr (TWO) {
                            const float s0 = sc[2 * c], s1 = sc[2 * c + 1];
                            acc[t][i].template select<16, 1>(0) = mla<16>(y.template select<16, 1>(0), s0, acc[t][i].template select<16, 1>(0));
                            acc[t][i].template select<16, 1>(16) = mla<16>(y.template select<16, 1>(16), s1, acc[t][i].template select<16, 1>(16));
                        } else { const float s0 = sc[c]; acc[t][i] = mla(y, s0, acc[t][i]); }
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < G; ++t) {
        simd<float, NR> g, u;
        #pragma unroll
        for (int i = 0; i < NR; ++i) { g[i] = reduce<float>(acc[t][i], std::plus<>()); u[i] = reduce<float>(acc[t][i + NR], std::plus<>()); }
        simd<float, NR> y = silu<NR>(g) * u;
        block_store<float, NR>(mid + (uint64_t)e[t] * n + n0, y, properties{alignment<4>});
    }
}

// Startgitter (n/2 oder n/4, TOP, R), je Start also zwei oder vier Ausgabezeilen: x [R][k], route [R][TOP] in 64 Bytes ab `pool`, mid [R][TOP][n] = silu(gate)·up.
template <Fmt F> ESIMD_INLINE void gate_up(sycl::nd_item<3> it, const uint8_t *pool, uint32_t og, uint32_t ou, const float *x,
                                          const uint32_t *route, const uint8_t *tab, float *mid, uint32_t n, uint32_t k) {
    uint32_t at;
    simd<uint32_t, SHARE> e;
    const uint32_t g = share(it, route, at, e), step = n / it.get_group_range(2), n0 = it.get_group(2) * step;
    const uint8_t *w = pool + (uint64_t)at * UNIT;
    if (g == 1) for (uint32_t i = 0; i < step; i += 2) gate_up_rows<F, 1, 2, 512>(w, og, ou, x, e, tab, mid, n, k, n0 + i);
    else if (g == 2) for (uint32_t i = 0; i < step; i += 2) gate_up_rows<F, 2, 2, 256>(w, og, ou, x, e, tab, mid, n, k, n0 + i);
    else if (g == 3) for (uint32_t i = 0; i < step; ++i) gate_up_rows<F, 3, 1, 256>(w, og, ou, x, e, tab, mid, n, k, n0 + i);
    else if (g == 4) for (uint32_t i = 0; i < step; ++i) gate_up_rows<F, 4, 1, 256>(w, og, ou, x, e, tab, mid, n, k, n0 + i);
}

// 16 Ausgabezeilen aus 640 Eingängen, ohne Tabellen.
template <bool TWO_BIT, int G> ESIMD_INLINE void down_rows(const uint8_t *w, const float *mid, simd<uint32_t, 2> e,
                                                          float *out, uint32_t n, uint32_t n0) {
    constexpr int ROW = TWO_BIT ? 180 : 360;
    simd<float, 640> a[G];
    #pragma unroll
    for (int t = 0; t < G; ++t) {
        #pragma unroll
        for (int i = 0; i < 640; i += 64) {
            simd<float, 64> v = block_load<float, 64>(mid + (uint64_t)e[t] * 640 + i, properties{alignment<4>});
            if constexpr (!TWO_BIT) {   // zwei Blöcke: erst beide niedrigen, dann beide hohen Halbbytes
                simd<float, 16> h = v.template select<16, 1>(16);
                v.template select<16, 1>(16) = v.template select<16, 1>(32);
                v.template select<16, 1>(32) = h;
            }
            a[t].template select<64, 1>(i) = v;
        }
    }
    using Row = simd<uint8_t, TWO_BIT ? 192 : 384>;
    auto fetch = [&](int i) {
        const uint8_t *b = w + (uint64_t)(n0 + i) * ROW;
        Row raw;
        if constexpr (TWO_BIT) { raw.template select<128, 1>(0) = load<32>(b); raw.template select<64, 1>(128) = load<16>(b + 128); }
        else { raw.template select<256, 1>(0) = load<64>(b); raw.template select<128, 1>(256) = load<32>(b + 256); }
        return raw;
    };
    simd<float, 16> y[G];
    Row next = fetch(0);
    for (int i = 0; i < 16; ++i) {
        const Row raw0 = next;
        Row raw = raw0;
        if (i < 15) next = fetch(i + 1);        // schon unterwegs, während diese Zeile rechnet
        simd<float, 32> acc[G];
        #pragma unroll
        for (int t = 0; t < G; ++t) acc[t] = 0;
        #pragma unroll
        for (int q = 0; q < 640; q += 64) {
            constexpr int B = TWO_BIT ? 1 : 2;                  // 18-Byte-Blöcke je 64 Gewichte
            simd<uint8_t, 16 * B> c;
            float d[B];
            #pragma unroll
            for (int j = 0; j < B; ++j) {
                const int o = 18 * (q / 64 * B + j);
                c.template select<16, 1>(16 * j) = raw.template select<16, 1>(o + 2);
                d[j] = simd<float, 1>(simd<sycl::half, 1>(raw.template select<2, 1>(o).template bit_cast_view<sycl::half>()))[0];
            }
            simd<uint16_t, 16 * B> cw = convert<uint16_t>(c);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                simd<float, 32> f;
                if constexpr (TWO_BIT) {
                    const simd<uint16_t, 4> by(0, 2);
                    simd<uint16_t, 8> cq = cw.template select<8, 1>(8 * h);
                    simd<int16_t, 32> z = (cq.template replicate_vs_w_hs<8, 1, 4, 0>(0) >> simd<uint16_t, 32>(by.template replicate<8>())) & uint16_t(3);
                    f = convert<float>(simd<int16_t, 32>(z - int16_t(1)));
                } else f = iq4nl(h ? simd<uint16_t, 32>(cw >> 4) : simd<uint16_t, 32>(cw & uint16_t(15)));
                #pragma unroll
                for (int t = 0; t < G; ++t) {
                    simd<float, 32> p = f * a[t].template select<32, 1>(q + 32 * h);
                    if constexpr (TWO_BIT) acc[t] = mla(p, d[0], acc[t]);
                    else {
                        acc[t].template select<16, 1>(0) = mla<16>(p.template select<16, 1>(0), d[0], acc[t].template select<16, 1>(0));
                        acc[t].template select<16, 1>(16) = mla<16>(p.template select<16, 1>(16), d[1], acc[t].template select<16, 1>(16));
                    }
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < G; ++t) y[t][i] = reduce<float>(acc[t], std::plus<>());
    }
    #pragma unroll
    for (int t = 0; t < G; ++t) block_store<float, 16>(out + (uint64_t)e[t] * n + n0, y[t], properties{alignment<4>});
}

// Startgitter (n/16, TOP, R): mid [R][TOP][640], out [R][TOP][n].
template <bool TWO_BIT> ESIMD_INLINE void down(sycl::nd_item<3> it, const uint8_t *pool, uint32_t od, const float *mid,
                                              const uint32_t *route, float *out, uint32_t n) {
    uint32_t at;
    simd<uint32_t, SHARE> e;
    const uint32_t g = share(it, route, at, e), n0 = it.get_group(2) * 16;
    const uint8_t *w = pool + (uint64_t)at * UNIT + od;
    if (g == 0) return;
    // Zu zweit teilen sich Zeilen das Entpacken, die Eingaben von mehr passen nicht in die Register.
    for (uint32_t j = 0; j < g; j += 2) {
        simd<uint32_t, 2> f = uint32_t(e[j]);
        if (j + 1 < g) { f[1] = e[j + 1]; down_rows<TWO_BIT, 2>(w, mid, f, out, n, n0); }
        else down_rows<TWO_BIT, 1>(w, mid, f, out, n, n0);
    }
}

#define GU(NAME, F) struct NAME { \
    const uint8_t *pool; uint32_t og, ou; const float *x; const uint32_t *route; const uint8_t *tab; float *mid; uint32_t n, k; \
    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL { gate_up<F>(it, pool, og, ou, x, route, tab, mid, n, k); } };
GU(ik_fn_gu_iq2xxs, XXS2) GU(ik_fn_gu_iq2xs, XS2) GU(ik_fn_gu_iq2s, S2) GU(ik_fn_gu_iq3xxs, XXS3) GU(ik_fn_gu_iq3s, S3)
#define DN(NAME, B) struct NAME { \
    const uint8_t *pool; uint32_t od; const float *mid; const uint32_t *route; float *out; uint32_t n; \
    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL { down<B>(it, pool, od, mid, route, out, n); } };
DN(ik_fn_dn_q2, true) DN(ik_fn_dn_iq4nl, false)

void ikarus_instantiate_esimd_flash(sycl::queue &q) {
    sycl::nd_range<3> r({1, 1, 1}, {1, 1, 1});
#define GO(T) q.submit([&](sycl::handler &h) { h.parallel_for<T>(r, T{}); });
    GO(ik_fn_gu_iq2xxs) GO(ik_fn_gu_iq2xs) GO(ik_fn_gu_iq2s) GO(ik_fn_gu_iq3xxs) GO(ik_fn_gu_iq3s) GO(ik_fn_dn_q2) GO(ik_fn_dn_iq4nl)
}
