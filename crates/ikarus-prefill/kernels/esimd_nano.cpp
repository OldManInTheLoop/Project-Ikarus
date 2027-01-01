// Mistral 5 Nano, Prefill: Experten und Zustand des DeltaProducts. Formate wie in nano.cl:
//   a, mid  FP16 [Zeilen/8][K/16][8][16]
//   Experte MXFP4: Halbbytes [N][K/2], dahinter Exponenten [N][K/32]; erst up (4096 x 768), ab `off` down (768 x 4096)
//   down spaltenweise (ik_nano_down_columns): je 32 Spalten 768 Exponenten, dann je Spalte 384 Bytes, Byte c * 32 + i = Zeilen c * 64 + i, + 32
#include "esimd_rows.hpp"
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace x = sycl::ext::intel::experimental::esimd;
namespace es = sycl::ext::intel::esimd;
using half_t = sycl::half;
constexpr auto C = x::cache_hint::cached;
constexpr auto WB = x::cache_hint::write_back;

template<typename T, int N> ESIMD_INLINE simd<T, N> get(const T *p) {
    constexpr int Q = N * sizeof(T) / 8;
    simd<uint64_t, Q> v = x::lsc_block_load<uint64_t, Q, x::lsc_data_size::default_size, C, C>((const uint64_t *)p);
    return v.template bit_cast_view<T>();
}
template<typename T, int N> ESIMD_INLINE void put(T *p, simd<T, N> v) {
    constexpr int Q = N * sizeof(T) / 8;
    simd<uint64_t, Q> w = v.template bit_cast_view<uint64_t>();
    x::lsc_block_store<uint64_t, Q, x::lsc_data_size::default_size, WB, WB>((uint64_t *)p, w);
}

// ---- Experten. tiles[t] = (Platz im Pool in 64 Byte, erster 8er-Block, Zeilen bis 64, 0), slot[8 * Block + i] = Zeile * TOP + Rang.
// Ein Thread entpackt 32 Zeilen von W in die Register und rechnet sie sofort mit allen Zeilen der Kachel. Entpacken (ganzzahlig) und
// DPAS laufen auf verschiedenen Einheiten. Die Eingaben holt jede Gruppe gemeinsam in den SLM, `PART` K-Werte auf einmal: Lädt sie
// jeder Thread selbst, kommen alle Anfragen zugleich, keine trifft im L1, und die Karte wartet zwei Drittel der Zeit (gemessen).
// B Blöcke zu 8 Zeilen, `have` davon gibt es: Dahinter beginnt die nächste Kachel. up: gekappte ReLU² ins Format a, down: FP32 nach out[slot].
constexpr uint32_t SLM = 128 << 10;
// Block i, 16 K-Werte ab Schritt s, stehen im SLM an i * (PART / 16) + s, je 256 Bytes.
ESIMD_INLINE void share(sycl::nd_item<3> it, const half_t *a, uint32_t kt, uint32_t from, uint32_t steps, uint32_t have) {
    const uint32_t nt = it.get_local_range(2), lid = it.get_local_id(2);
    for (uint32_t j = lid; j < have * steps / 2; j += nt) {
        const uint32_t i = j / (steps / 2), s = j % (steps / 2) * 2;
        x::lsc_slm_block_store<uint64_t, 64>((i * steps + s) * 256, simd<uint64_t, 64>(get<uint64_t, 64>((const uint64_t *)(a + ((size_t)i * kt + from + s) * 128))));
    }
    barrier();
}
template<int B, bool DOWN, bool COLUMNS> ESIMD_INLINE void tile(sycl::nd_item<3> it, const half_t *a, const uint8_t *w, uint32_t block, const uint32_t *slot, half_t *mid, float *out, uint32_t n0, uint32_t have) {
    constexpr uint32_t N = DOWN ? 768 : 4096, K = DOWN ? 4096 : 768, PART = DOWN ? 1024 : 768;
    const uint8_t *ex = w + N * (K / 2);
    a += (size_t)block * (K / 16) * 128;
    simd<uint8_t, 768> el; // up: alle Exponenten am Stück, sie liegen für einen 2D-Zugriff zu eng
    if constexpr (!DOWN) { el.template select<512, 1>(0) = get<uint8_t, 512>(ex + n0 * 24); el.template select<256, 1>(512) = get<uint8_t, 256>(ex + n0 * 24 + 512); }
    simd<float, B * 256> acc = 0.f;
    for (uint32_t k = 0; k < K; k += 256) {
        if (k % PART == 0) { if (k) barrier(); share(it, a, K / 16, k / 16, PART / 16, have); }
        simd<uint8_t, 256> e; // [32 Zeilen][8]
        if constexpr (COLUMNS) e = uint8_t(0);
        else if constexpr (DOWN) e = x::lsc_load_2d<uint8_t, 8, 32, 1, false, false, C, C>(ex, K / 32 - 1, N - 1, K / 32 - 1, k / 32, n0);
        else e = el.template bit_cast_view<uint8_t, 32, 24>().template select<32, 1, 8, 1>(0, k / 32);
        // 2^(e - 113) als FP16. Bis e = 98 ist jeder Wert unter dem kleinsten von FP16, die Skala wird 0.
        simd<uint8_t, 256> s8 = simd<uint8_t, 256>(es::max(e, simd<uint8_t, 256>(uint8_t(98)))) - uint8_t(98);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            // 64 Werte je Zeile, gedreht: [8 Wörter][32 Zeilen]
            simd<uint32_t, 256> r;
            if constexpr (!COLUMNS) r = x::lsc_load_2d<uint32_t, 8, 32, 1, true, false, C, C>((const uint32_t *)w, K / 2 - 1, N - 1, K / 2 - 1, k / 8 + q * 8, n0);
            simd<uint8_t, 1024> rb = r.template bit_cast_view<uint8_t>();
            simd<uint8_t, 32> se;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                simd<half_t, 512> v; // zwei Kacheln [8 Paare][16 Zeilen]
                if constexpr (COLUMNS) if (s % 2 == 0) { // Block aus 32 Spalten: rb [32 Spalten][32 Zeilen], je Byte zählt nur das Halbbyte dieser Zeilen
                    const uint8_t *g = w + (k / 32 + q * 2 + s / 2) * 13056;
                    se = simd<uint8_t, 32>(es::max(simd<uint8_t, 32>(get<uint8_t, 32>(g + n0)), simd<uint8_t, 32>(uint8_t(98)))) - uint8_t(98);
                    rb = x::lsc_load_2d<uint8_t, 32, 32, 1, false, false, C, C>(g + 768, 383, 31, 383, n0 / 64 * 32, 0);
                }
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    simd<uint8_t, 16> s1;
                    if constexpr (COLUMNS) s1 = se.template select<16, 1>(c * 16); else s1 = s8.template select<16, 8>(c * 128 + q * 2 + s / 2);
                    simd<uint16_t, 16> sc = convert<uint16_t>(s1) << 10;
                    simd<uint16_t, 32> s2; s2.template select<16, 2>(0) = sc; s2.template select<16, 2>(1) = sc;
                    simd<half_t, 32> sh = s2.template bit_cast_view<half_t>();
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        simd<uint16_t, 32> t;
                        if constexpr (COLUMNS) {
                            const uint16_t by = n0 / 32 % 2 ? 8 : 12;
                            const int at = (s % 2 * 16 + p * 2) * 32 + c * 16;
                            t.template select<16, 2>(0) = convert<uint16_t>(simd<uint8_t, 16>(rb.template select<16, 1>(at))) << by;
                            t.template select<16, 2>(1) = convert<uint16_t>(simd<uint8_t, 16>(rb.template select<16, 1>(at + 32))) << by;
                        } else {
                            simd<uint16_t, 16> b = convert<uint16_t>(simd<uint8_t, 16>(rb.template select<16, 4>(((s * 2 + p / 4) * 32 + c * 16) * 4 + p % 4)));
                            t.template select<16, 2>(0) = b << 12; t.template select<16, 2>(1) = b << 8;
                        }
                        simd<int16_t, 32> i = t.template bit_cast_view<int16_t>();
                        i = (i >> 3) & int16_t(0x8E00);
                        v.template select<32, 1>(c * 256 + p * 32) = i.template bit_cast_view<half_t>() * sh;
                    }
                }
#pragma unroll
                for (int i = 0; i < B; ++i) {
                    simd<uint64_t, 32> ab = x::lsc_slm_block_load<uint64_t, 32>((i * (PART / 16) + k % PART / 16 + q * 4 + s) * 256);
                    simd<half_t, 128> av = ab.template bit_cast_view<half_t>();
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        simd<float, 128> t = acc.template select<128, 1>((i * 2 + c) * 128);
                        simd<half_t, 256> bv = v.template select<256, 1>(c * 256);
                        acc.template select<128, 1>((i * 2 + c) * 128) = xmx::dpas<8, 8, float, float, half_t, half_t>(t, bv, av);
                    }
                }
            }
        }
    }
    if constexpr (DOWN) {
        simd<uint32_t, B * 8> to = ~0u;
#pragma unroll
        for (int i = 0; i < B; ++i) if (uint32_t(i) < have) to.template select<8, 1>(i * 8) = get<uint32_t, 8>(slot + (block + i) * 8);
#pragma unroll
        for (int r = 0; r < B * 8; ++r) if (to[r] != ~0u) {
            simd<float, 32> v;
            v.template select<16, 1>(0) = acc.template select<16, 1>(r / 8 * 256 + r % 8 * 16);
            v.template select<16, 1>(16) = acc.template select<16, 1>(r / 8 * 256 + 128 + r % 8 * 16);
            put<float, 32>(out + (size_t)to[r] * N + n0, v);
        }
    } else {
#pragma unroll
        for (int i = 0; i < B; ++i) if (uint32_t(i) < have) {
            simd<half_t, 256> h;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                // (16 tanh(max(y, 0) / 16))², tanh(z) = 1 - 2 / (e^2z + 1)
                simd<float, 32> y = acc.template select<32, 1>(i * 256 + j * 32);
                y.merge(0.f, y < 0.f);
                y = 16.f - 32.f * es::inv(simd<float, 32>(es::exp(simd<float, 32>(y * 0.125f)) + 1.f));
                h.template select<32, 1>(j * 32) = convert<half_t>(simd<float, 32>(y * y));
            }
            put<half_t, 256>(mid + (((size_t)block + i) * (N / 16) + n0 / 16) * 128, h);
        }
    }
}
template<bool DOWN, bool COLUMNS = false> struct Tiles {
    static ESIMD_INLINE void run(sycl::nd_item<3> it, const half_t *a, const uint8_t *pool, const uint32_t *tiles, const uint32_t *slot, half_t *mid, float *out, uint32_t off) {
        slm_init<SLM>();
        simd<uint32_t, 4> t = block_load<uint32_t, 4>(tiles + it.get_group(1) * 4, properties{alignment<4>});
        const uint32_t n0 = it.get_global_id(2) * 32, block = t[1], b = (uint32_t(t[2]) + 7) / 8;
        const uint8_t *w = pool + (size_t)uint32_t(t[0]) * 64 + off;
        if (b > 6) tile<8, DOWN, COLUMNS>(it, a, w, block, slot, mid, out, n0, b);
        else if (b > 4) tile<6, DOWN, COLUMNS>(it, a, w, block, slot, mid, out, n0, b);
        else if (b > 3) tile<4, DOWN, COLUMNS>(it, a, w, block, slot, mid, out, n0, b);
        else if (b == 3) tile<3, DOWN, COLUMNS>(it, a, w, block, slot, mid, out, n0, b);
        else if (b == 2) tile<2, DOWN, COLUMNS>(it, a, w, block, slot, mid, out, n0, b);
        else tile<1, DOWN, COLUMNS>(it, a, w, block, slot, mid, out, n0, b);
    }
};
struct ik_nano_up {
    const half_t *a; const uint8_t *pool; const uint32_t *tiles, *slot; half_t *mid;
    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL { Tiles<false>::run(it, a, pool, tiles, slot, mid, nullptr, 0); } };
struct ik_nano_down {
    const half_t *a; const uint8_t *pool; const uint32_t *tiles, *slot; float *out; uint32_t off;
    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL { Tiles<true>::run(it, a, pool, tiles, slot, nullptr, out, off); } };
struct ik_nano_down_columns {
    const half_t *a; const uint8_t *pool; const uint32_t *tiles, *slot; float *out; uint32_t off;
    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL { Tiles<true, true>::run(it, a, pool, tiles, slot, nullptr, out, off); } };

// ---- DeltaProduct: Zustand über alle Zeilen. ----
// Eine Gruppe je Kopf, vier Wertzeilen je Thread: Die Threads einer Gruppe teilen sich die Schlüssel im L1, und zwei Threads lasten eine
// Recheneinheit besser aus als einer mit acht Zeilen (gemessen 514 statt 618 ns je Zeile). Je Zeile der Reihe nach
// Abklingen, drei Korrekturen S += (v - S k) b k^T und Ausgabe S q. Die Eingaben laden AHEAD Zeilen voraus in den L1 und eine Zeile voraus in die Register.
// pr [M][18528], co [M][16896] (q, k0..k2 je [24][128], v0..v2 je [1536]), out [M][1536].
constexpr uint32_t DP_C = 16896, DP_P = 18528, AHEAD = 8;
ESIMD_INLINE simd<float, 4> sums(simd<float, 64> a) {
    simd<float, 32> b = a.template bit_cast_view<float, 4, 16>().template select<4, 1, 8, 1>(0, 0) + a.template bit_cast_view<float, 4, 16>().template select<4, 1, 8, 1>(0, 8);
    simd<float, 16> c = b.template bit_cast_view<float, 4, 8>().template select<4, 1, 4, 1>(0, 0) + b.template bit_cast_view<float, 4, 8>().template select<4, 1, 4, 1>(0, 4);
    simd<float, 8> d = c.template bit_cast_view<float, 4, 4>().template select<4, 1, 2, 1>(0, 0) + c.template bit_cast_view<float, 4, 4>().template select<4, 1, 2, 1>(0, 2);
    return d.template select<4, 2>(0) + d.template select<4, 2>(1);
}
ESIMD_INLINE simd<float, 4> times(simd<float, 512> &s, simd<float, 128> k) {
    simd<float, 64> t;
#pragma unroll
    for (int r = 0; r < 4; ++r) t.template select<16, 1>(r * 16) = s.template select<16, 1>(r * 128) * k.template select<16, 1>(0);
#pragma unroll
    for (int i = 1; i < 8; ++i)
#pragma unroll
        for (int r = 0; r < 4; ++r) t.template select<16, 1>(r * 16) += s.template select<16, 1>(r * 128 + i * 16) * k.template select<16, 1>(i * 16);
    return sums(t);
}
struct Row { simd<float, 512> k; simd<float, 12> v; simd<float, 4> g; }; // k: k0..k2, q
ESIMD_INLINE void fetch(Row &o, const float *pr, const float *co, uint32_t h, uint32_t row) {
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        o.k.template select<128, 1>(p * 128) = get<float, 128>(co + (24 + p * 24 + h) * 128);
        o.v.template select<4, 1>(p * 4) = get<float, 4>(co + 96 * 128 + p * 1536 + row);
    }
    o.k.template select<128, 1>(384) = get<float, 128>(co + h * 128);
    o.g = x::lsc_gather<float, 1, x::lsc_data_size::u32, C, C, 4, uint32_t>(pr, simd<uint32_t, 4>(0u, 24u) * 4u + (18432 + h) * 4u);
}
struct ik_nano_dp {
    float *S; const float *co, *pr, *dt, *decay; float *out; uint32_t rows;
    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        const uint32_t h = it.get_group(2), row = h * 64 + it.get_local_id(2) * 4;
        const float d0 = block_load<float, 1>(dt + h)[0], a0 = block_load<float, 1>(decay + h)[0];
        float *st = S + row * 128;
        simd<float, 512> s;
#pragma unroll
        for (int r = 0; r < 4; ++r) s.template select<128, 1>(r * 128) = get<float, 128>(st + r * 128);
        Row in[2];
        fetch(in[0], pr, co, h, row);
        auto step = [&]<int A>(uint32_t t) SYCL_ESIMD_FUNCTION {
            const uint32_t n = t + 1 < rows ? t + 1 : t;
            // Voraus in den L1: Die Schlüssel teilen sich die Threads einer Gruppe, jeder holt einen.
            if (t + AHEAD < rows) {
                const float *ca = co + (size_t)(t + AHEAD) * DP_C;
                const uint32_t p = it.get_local_id(2) % 4;
                x::lsc_prefetch<uint64_t, 64, x::lsc_data_size::default_size, C, C>((const uint64_t *)(ca + (p < 3 ? 24 + p * 24 + h : h) * 128));
#pragma unroll
                for (int i = 0; i < 3; ++i) x::lsc_prefetch<uint64_t, 2, x::lsc_data_size::default_size, C, C>((const uint64_t *)(ca + 96 * 128 + i * 1536 + row));
                x::lsc_prefetch<float, 1, x::lsc_data_size::u32, C, C, 4>(pr + (size_t)(t + AHEAD) * DP_P, simd<uint32_t, 4>(0u, 24u) * 4u + (18432 + h) * 4u);
            }
            fetch(in[1 - A], pr + (size_t)n * DP_P, co + (size_t)n * DP_C, h, row);
            Row &c = in[A];
            // Spur 0: exp(a softplus(alpha + dt)), Spuren 1..3: sigmoid(beta)
            simd<float, 4> g = c.g;
            const float z = float(g[0]) + d0;
            simd<float, 4> u = -g; u[0] = -(z < 0.f ? -z : z);
            u = es::exp(u) + 1.f;
            simd<float, 4> b = es::inv(u);
            const float soft = (z > 0.f ? z : 0.f) + float(simd<float, 1>(es::log(simd<float, 1>(u[0])))[0]) * 1.f;
            s *= float(simd<float, 1>(es::exp(simd<float, 1>(a0 * soft)))[0]);
#pragma unroll
            for (int p = 0; p < 3; ++p) {
                simd<float, 128> k = c.k.template select<128, 1>(p * 128);
                simd<float, 4> e = (c.v.template select<4, 1>(p * 4) - times(s, k)) * float(b[p + 1]);
#pragma unroll
                for (int r = 0; r < 4; ++r) s.template select<128, 1>(r * 128) += k * float(e[r]);
            }
            put<float, 4>(out + (size_t)t * 1536 + row, times(s, c.k.template select<128, 1>(384)));
        };
        uint32_t t = 0;
        for (; t + 2 <= rows; t += 2) { step.template operator()<0>(t); step.template operator()<1>(t + 1); }
        if (t < rows) step.template operator()<0>(t);
#pragma unroll
        for (int r = 0; r < 4; ++r) put<float, 128>(st + r * 128, s.template select<128, 1>(r * 128));
    }
};

// ---- Attention: 16 Köpfe, ein gemeinsamer K- und V-Kopf zu 256. Eine Gruppe je Zeile, bis 2048 Einträge in Kacheln zu 16. ----
// Schlüssel und Werte kommen verteilt: 16 Einträge je Zugriff, das Ergebnis liegt schon wie B für DPAS. Die Scores einer Kachel stehen als
// [16 Köpfe][16 Einträge] da, also gleich wie A für die Wertsumme. Gedreht wird nichts.
// SLM: Anteile FP16 [128 Kacheln][16 Köpfe][16], dahinter je Thread 16 Höchstwerte oder Summen; zuletzt vorn die Teilsummen.
// KV: vier Bit [Position/16] = 16 Zeilen zu 128 Bytes und 16 Skalen, sonst FP32 [Position][256].
constexpr uint32_t AT_P = 4752, TOP = 2048, RED = 64 << 10;
template<bool I4> ESIMD_INLINE simd<uint32_t, 16> kv_row(simd<uint32_t, 16> at) {
    if constexpr (I4) return (at >> 4) * 2112u + (at & 15u) * 128u;
    else return at * 1024u;
}
template<bool I4> ESIMD_INLINE simd<float, 16> kv_scale(const uint8_t *b, simd<uint32_t, 16> at) {
    if constexpr (I4) return x::lsc_gather<float, 1, x::lsc_data_size::u32, C, C, 16, uint32_t>((const float *)b, simd<uint32_t, 16>((at >> 4) * 2112u + 2048u + (at & 15u) * 4u));
    else return 1.f;
}
// [8 Wörter][16 Einträge]
ESIMD_INLINE simd<uint32_t, 128> words8(const uint8_t *b, simd<uint32_t, 16> p) { return x::lsc_gather<uint32_t, 8, x::lsc_data_size::u32, C, C, 16, uint32_t>((const uint32_t *)b, p); }
ESIMD_INLINE simd<half_t, 256> nibbles(simd<uint16_t, 256> t) { simd<int16_t, 256> i = t.template bit_cast_view<int16_t>(); return convert<half_t>(simd<int16_t, 256>(i >> 12)); }

template<bool I4> ESIMD_INLINE void attention(sycl::nd_item<3> it, const float *pr, const uint8_t *ks, const uint8_t *vs, const uint32_t *ids, half_t *out, uint32_t pos, uint32_t row) {
    slm_init<(64 << 10) + 2048>();
    const uint32_t lid = it.get_local_id(2), r = it.get_group(1), seen = pos + r + 1, n = seen < TOP ? seen : TOP, tiles = (n + 15) / 16;
    pr += (size_t)r * AT_P; ids += (size_t)r * TOP; row += r;
    const simd<uint32_t, 16> ramp(0u, 1u);
    // Einträge der Kachel t, hinter dem Ende der letzte gültige.
    auto entries = [&](uint32_t t) SYCL_ESIMD_FUNCTION {
        simd<uint32_t, 16> at = ramp + t * 16;
        if (seen > TOP) at = get<uint32_t, 16>(ids + t * 16);
        else at = es::min(at, simd<uint32_t, 16>(n - 1));
        return at;
    };
    simd<float, 4 * 256> sc = -std::numeric_limits<float>::infinity();
    simd<float, 16> top = -std::numeric_limits<float>::infinity(), sum = 0.f;
    if (lid * 4 < tiles) {
        simd<half_t, 16 * 256> q;
#pragma unroll
        for (int h = 0; h < 32; ++h) q.template select<128, 1>(h * 128) = convert<half_t>(get<float, 128>(pr + h * 128));
        for (uint32_t u = 0; u < 4; ++u) if (lid * 4 + u < tiles) {
            const simd<uint32_t, 16> at = entries(lid * 4 + u);
            const simd<uint32_t, 16> p = kv_row<I4>(at);
            simd<float, 256> acc = 0.f;
            for (uint32_t k = 0; k < 256; k += 64) {
                simd<uint32_t, 128> w;
                simd<uint8_t, 512> b;
                if constexpr (I4) { w = words8(ks, p + k / 2); b = w.template bit_cast_view<uint8_t>(); }
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    simd<half_t, 256> kv;
                    if constexpr (I4) {
                        simd<uint16_t, 256> t;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            simd<uint16_t, 16> c = convert<uint16_t>(simd<uint8_t, 16>(b.template select<16, 4>((s * 2 + j / 4) * 64 + j % 4)));
                            t.template select<16, 2>(j * 32) = c << 12; t.template select<16, 2>(j * 32 + 1) = c << 8;
                        }
                        kv = nibbles(t);
                    } else {
#pragma unroll
                        for (int g = 0; g < 2; ++g) {
                            w = words8(ks, p + (k + s * 16 + g * 8) * 4);
                            simd<half_t, 128> f = convert<half_t>(simd<float, 128>(w.template bit_cast_view<float>()));
#pragma unroll
                            for (int j = 0; j < 8; ++j) kv.template select<16, 2>((g * 4 + j / 2) * 32 + j % 2) = f.template select<16, 1>(j * 16);
                        }
                    }
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        simd<half_t, 128> a;
#pragma unroll
                        for (int h = 0; h < 8; ++h) a.template select<16, 1>(h * 16) = q.template select<16, 1>((g * 8 + h) * 256 + k + s * 16);
                        simd<float, 128> t = acc.template select<128, 1>(g * 128);
                        acc.template select<128, 1>(g * 128) = xmx::dpas<8, 8, float, float, half_t, half_t>(t, kv, a);
                    }
                }
            }
            simd<float, 16> f = kv_scale<I4>(ks, at) * (1.f / 16.f);
            const simd_mask<16> gone = ramp + (lid * 4 + u) * 16 >= n;
#pragma unroll
            for (int h = 0; h < 16; ++h) {
                simd<float, 16> v = acc.template select<16, 1>(h * 16) * f;
                v.merge(-std::numeric_limits<float>::infinity(), gone);
                sc.template select<16, 1>(u * 256 + h * 16) = v;
                top[h] = es::hmax<float>(v) > float(top[h]) ? es::hmax<float>(v) : float(top[h]);
            }
        }
    }
    // Höchstwert oder Summe über alle Threads
    auto share16 = [&](simd<float, 16> v, bool add) SYCL_ESIMD_FUNCTION {
        x::lsc_slm_block_store<float, 16>(RED + lid * 64, v);
        barrier();
        simd<float, 16> o = x::lsc_slm_block_load<float, 16>(RED);
        for (uint32_t g = 0; g < 4; ++g) {
            simd<float, 128> a;
            simd<uint64_t, 64> l = x::lsc_slm_block_load<uint64_t, 64>(RED + g * 512);
            a = l.template bit_cast_view<float>();
#pragma unroll
            for (int i = 0; i < 8; ++i) if (g + i) { simd<float, 16> b = a.template select<16, 1>(i * 16); if (add) o += b; else o = es::max(o, b); }
        }
        return o;
    };
    top = share16(top, false);
    barrier();
    for (uint32_t u = 0; u < 4; ++u) if (lid * 4 + u < tiles) {
        const simd<half_t, 16> f = convert<half_t>(kv_scale<I4>(vs, entries(lid * 4 + u)));
        simd<half_t, 256> p;
#pragma unroll
        for (int h = 0; h < 16; ++h) {
            simd<half_t, 16> e = convert<half_t>(simd<float, 16>(es::exp(simd<float, 16>(sc.template select<16, 1>(u * 256 + h * 16) - float(top[h])))));
            sum[h] += es::reduce<float>(convert<float>(e), std::plus<>());
            p.template select<16, 1>(h * 16) = e * f;
        }
        simd<uint64_t, 64> v = p.template bit_cast_view<uint64_t>();
        x::lsc_slm_block_store<uint64_t, 64>((lid * 4 + u) * 512, v);
    }
    sum = share16(sum, true); // die Barriere darin gibt auch die Anteile frei
    // 32 Spalten je Thread, jede vierte Kachel
    const uint32_t c = lid % 8, part = lid / 8;
    simd<float, 512> acc = 0.f;
    for (uint32_t t = part; t < tiles; t += 4) {
        simd<uint64_t, 64> l = x::lsc_slm_block_load<uint64_t, 64>(t * 512);
        simd<half_t, 256> p = l.template bit_cast_view<half_t>();
        const simd<uint32_t, 16> at = kv_row<I4>(entries(t));
        simd<half_t, 512> kv;
        if constexpr (I4) {
            simd<uint64_t, 32> w = x::lsc_gather<uint64_t, 2, x::lsc_data_size::u64, C, C, 16, uint32_t>((const uint64_t *)vs, simd<uint32_t, 16>(at + c * 16));
            simd<uint8_t, 256> b = w.template bit_cast_view<uint8_t>();
#pragma unroll
            for (int d = 0; d < 2; ++d) {
                simd<uint16_t, 256> z;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    simd<uint16_t, 8> e = convert<uint16_t>(simd<uint8_t, 8>(b.template select<8, 1>((d * 16 + j) * 8)));
                    z.template select<8, 4>(j / 2 * 32 + j % 2) = e << 12; z.template select<8, 4>(j / 2 * 32 + j % 2 + 2) = e << 8;
                }
                kv.template select<256, 1>(d * 256) = nibbles(z);
            }
        } else {
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                simd<uint32_t, 128> w = words8(vs, at + (c * 32 + d * 8) * 4); // [8 Spalten][16 Einträge]
                simd<half_t, 128> f = convert<half_t>(simd<float, 128>(w.template bit_cast_view<float>()));
#pragma unroll
                for (int j = 0; j < 16; ++j) kv.template select<8, 2>(d / 2 * 256 + j / 2 * 32 + d % 2 * 16 + j % 2) = f.template select<8, 16>(j);
            }
        }
#pragma unroll
        for (int d = 0; d < 2; ++d)
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                simd<float, 128> s = acc.template select<128, 1>((d * 2 + g) * 128);
                simd<half_t, 128> a = p.template select<128, 1>(g * 128);
                simd<half_t, 256> b = kv.template select<256, 1>(d * 256);
                acc.template select<128, 1>((d * 2 + g) * 128) = xmx::dpas<8, 8, float, float, half_t, half_t>(s, b, a);
            }
    }
    barrier();
    // Teilsummen [part][c][2][16 Köpfe][16], danach übernimmt jeder Thread vier Köpfe seiner 32 Spalten.
#pragma unroll
    for (int d = 0; d < 4; ++d) x::lsc_slm_block_store<uint64_t, 64>(lid * 2048 + d * 512, simd<uint64_t, 64>(acc.template select<128, 1>(d * 128).template bit_cast_view<uint64_t>()));
    barrier();
    const simd<float, 16> f = es::inv(sum);
#pragma unroll
    for (int d = 0; d < 2; ++d) {
        simd<float, 64> s = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) s += x::lsc_slm_block_load<float, 64>((i * 8 + c) * 2048 + d * 1024 + part * 256);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            simd<half_t, 16> v = convert<half_t>(simd<float, 16>(s.template select<16, 1>(h * 16) * float(f[part * 4 + h])));
            put<half_t, 16>(out + ((size_t)(row / 8) * 256 + (part * 4 + h) * 16 + c * 2 + d) * 128 + row % 8 * 16, v);
        }
    }
}
#define ATTENTION(NAME, I4) struct NAME { \
    const float *pr; const uint8_t *k, *v; const uint32_t *ids; half_t *a; uint32_t pos, row; \
    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL { attention<I4>(it, pr, k, v, ids, a, pos, row); } };
ATTENTION(ik_nano_attn_i4, true) ATTENTION(ik_nano_attn_f32, false)

void ikarus_instantiate_esimd_nano(sycl::queue &q) {
    sycl::nd_range<3> r({1, 1, 1}, {1, 1, 1});
#define GO(T) q.submit([&](sycl::handler &h) { h.parallel_for<T>(r, T{}); });
    GO(ik_nano_up) GO(ik_nano_down) GO(ik_nano_down_columns) GO(ik_nano_dp) GO(ik_nano_attn_i4) GO(ik_nano_attn_f32)
}
