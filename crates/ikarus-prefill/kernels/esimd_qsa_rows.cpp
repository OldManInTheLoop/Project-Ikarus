// Attention von Flash-Next über gewählte Gruppen, eine Gruppe je Zeile und KV-Kopf (Vorlage: Attention in esimd_nano.cpp).
// Jede Zeile holt genau ihre 512 Gruppen zu 4 Einträgen und den Rest der laufenden Gruppe. Der frühere Kernel lud für 16 Zeilen die
// Vereinigung ihrer Gruppen, die mit der Länge des Textes wächst, und rechnete 4 der 12 Köpfe doppelt.
// Verteiltes Laden liefert Schlüssel und Werte schon wie B für DPAS, gedreht wird nichts.
//   qg [Zeile][24][512] FP32: Q, dann Gate; history [Token][520]: K, V (Hadamard-H256) je [2][128] zu 4 Bit, Skalen K [2], V [2] (FP16); groups [Zeile][512]
// SLM: Anteile FP16 [Kachel][12][16], Höchstwert je Kachel und Kopf, je Thread Höchstwert und Summe; zuletzt vorn die Teilsummen.
#include "esimd_rows.hpp"
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace x = sycl::ext::intel::experimental::esimd;
namespace es = sycl::ext::intel::esimd;
using half_t = sycl::half;
constexpr auto C = x::cache_hint::cached;
constexpr auto WB = x::cache_hint::write_back;
constexpr uint32_t THREADS = 16, HEADS = 12, TOP = 512, TILES = TOP / 4 + 1, KV = 520, SHARE = HEADS * 32;
constexpr uint32_t MOST = TILES * SHARE, SUMS = MOST + TILES * 64, SLM = SUMS + THREADS * 128;
constexpr float NEG = -1e30f;

#ifndef CHECK_ON_CPU
template <int HALF>
ESIMD_INLINE simd<float, 256> fwht_stage_256(simd<float, 256> v) {
    constexpr int BLOCKS = 256 / (2 * HALF);
    auto m = v.template bit_cast_view<float, BLOCKS, 2 * HALF>();
    simd<float, 128> a = m.template select<BLOCKS, 1, HALF, 1>(0, 0).template bit_cast_view<float>();
    simd<float, 128> b = m.template select<BLOCKS, 1, HALF, 1>(0, HALF).template bit_cast_view<float>();
    simd<float, 128> s = a + b;
    simd<float, 128> d = a - b;
    simd<float, 256> out;
    auto mo = out.template bit_cast_view<float, BLOCKS, 2 * HALF>();
    mo.template select<BLOCKS, 1, HALF, 1>(0, 0) = s.template bit_cast_view<float, BLOCKS, HALF>();
    mo.template select<BLOCKS, 1, HALF, 1>(0, HALF) = d.template bit_cast_view<float, BLOCKS, HALF>();
    return out;
}

ESIMD_INLINE simd<float, 256> fwht256_simd(simd<float, 256> v) {
    v = fwht_stage_256<1>(v);
    v = fwht_stage_256<2>(v);
    v = fwht_stage_256<4>(v);
    v = fwht_stage_256<8>(v);
    v = fwht_stage_256<16>(v);
    v = fwht_stage_256<32>(v);
    v = fwht_stage_256<64>(v);
    v = fwht_stage_256<128>(v);
    return v * 0.0625f;
}
#endif

template<int N> ESIMD_INLINE simd<uint32_t, N * 16> at16(const void *p, simd<uint32_t, 16> at) { return x::lsc_gather<uint32_t, N, x::lsc_data_size::u32, C, C, 16, uint32_t>((const uint32_t *)p, at); }
ESIMD_INLINE simd<float, 16> halves(const void *p, simd<uint32_t, 16> at) { simd<uint32_t, 16> u = x::lsc_gather<uint32_t, 1, x::lsc_data_size::u16u32, C, C, 16, uint32_t>((const uint32_t *)p, at); simd<uint16_t, 16> h = convert<uint16_t>(u); simd<half_t, 16> hv = h.template bit_cast_view<half_t>(); return convert<float>(hv); }
// Halbbyte (mit Vorzeichen) in den Bits 6 bis 9: Als FP16 mit dem Exponenten von 16 ist das 24 + Wert.
ESIMD_INLINE simd<half_t, 256> nibbles(simd<uint16_t, 256> t) {
    t = (t & uint16_t(0x3C0)) ^ uint16_t(0x4E00);
    simd<half_t, 256> h = t.template bit_cast_view<half_t>();
    return h - half_t(24.f);
}

ESIMD_INLINE simd<half_t, 192> share(uint32_t t) {
    simd<uint64_t, 48> l;
    l.template select<32, 1>(0) = x::lsc_slm_block_load<uint64_t, 32>(t * SHARE);
    l.template select<16, 1>(32) = x::lsc_slm_block_load<uint64_t, 16>(t * SHARE + 256);
    return l.template bit_cast_view<half_t>();
}
ESIMD_INLINE void share_put(uint32_t t, simd<half_t, 192> e) {
    simd<uint64_t, 48> o = e.template bit_cast_view<uint64_t>();
    x::lsc_slm_block_store<uint64_t, 32>(t * SHARE, simd<uint64_t, 32>(o.template select<32, 1>(0)));
    x::lsc_slm_block_store<uint64_t, 16>(t * SHARE + 256, simd<uint64_t, 16>(o.template select<16, 1>(32)));
}

// Die 16 Einträge der Kachel t: vier gewählte Gruppen, als letzte der Rest der laufenden Gruppe (aufgefüllt mit seinem letzten Eintrag).
ESIMD_INLINE simd<uint32_t, 16> entries(const uint32_t *g, uint32_t t, uint32_t full, uint32_t tail) {
    const simd<uint32_t, 16> ramp(0u, 1u);
    if (t < TOP / 4) {
        simd<uint32_t, 4> v = x::lsc_block_load<uint32_t, 4, x::lsc_data_size::default_size, C, C>(g + t * 4);
        v *= 4;
        return v.template replicate_vs_w_hs<4, 1, 4, 0>(0) + (ramp & 3u);
    }
    return full * 4 + es::min(ramp, simd<uint32_t, 16>(tail - 1));
}

// Decode, 1 bis 8 Zeilen: Für eine Zeile wären `ik_qsa_rows` nur 32 Threads. Hier rechnet jeder Thread sechs Köpfe über einige Kacheln
// ganz, ohne SLM und Barrieren, und schreibt Teilsummen für `prefill_pool_decode_reduce`: [Zeile][24][Teile][258] Höchstwert, Summe, 256 Werte.
// Startgitter (Teile, Zeilen, 4), Gruppe = ein Thread. Gilt für jede Position: Unter 512 Gruppen sind alle gewählt, die letzte Kachel ist
// dann nur zum Teil besetzt. Eine Zeile rechnet so allein, im Fenster und neben anderen Folgen dasselbe.
// N: Köpfe je Thread, Q: Köpfe je Zeile. Flash-Next 6 von 24, Qwen4 4 von 16.
template <int N, int Q> struct split_base {
    ESIMD_INLINE static void run(const sycl::nd_item<3> &it, const float *qg, const uint8_t *history, float *out, const uint32_t *groups, const uint32_t *counts,
                                 const uint32_t *status, uint32_t pos) {
        const uint32_t part = it.get_group(0), kvh = part / (Q / 2 / N), h0 = part * N, r = it.get_group(1), sp = it.get_group(2), parts = it.get_group_range(2);
        const uint32_t full = pos / 4, tail = pos % 4, chosen = full < TOP ? full : TOP, whole = (chosen + 3) / 4, tiles = whole + (tail ? 1 : 0);
        const uint32_t *g = groups + (size_t)r * TOP;
        const uint8_t *ks = history + 128 * kvh, *vs = history + 256 + 128 * kvh, *scales = history + 512 + 2 * kvh;
        const float *q0 = qg + ((size_t)r * Q + h0) * 512;
        const simd<uint32_t, 16> ramp(0u, 1u);
        simd<uint16_t, 32> by = simd<uint16_t, 2>(6, uint16_t(-4)).template replicate<16>();
        simd<half_t, N * 256> q;
#pragma unroll
        for (int i = 0; i < N * 4; ++i) {
            simd<uint64_t, 32> v = x::lsc_block_load<uint64_t, 32, x::lsc_data_size::default_size, C, C>((const uint64_t *)(q0 + i / 4 * 512 + i % 4 * 64));
            simd<half_t, 64> w = convert<half_t>(simd<float, 64>(v.template bit_cast_view<float>()));
#pragma unroll
            for (int j = 0; j < 4; ++j) q.template select<16, 1>(((i % 4 * 4 + j) * N + i / 4) * 16) = w.template select<16, 1>(j * 16);
        }
        simd<float, N> top = NEG, sum = 0.f;
        simd<float, 256 * N> acc = 0.f;   // [16 x 16 Spalten][Kopf][16]
        bool ok = block_load<uint32_t, 1>(counts + r)[0] == chosen;
        for (uint32_t t = sp; ok && t < tiles; t += parts) {
            // Besetzte Einträge der Kachel; die übrigen wiederholen den letzten und zählen nicht.
            const uint32_t have = t == whole ? tail : es::min<uint32_t>(16, (chosen - t * 4) * 4);
            simd<uint32_t, 16> tok;
            if (t == whole) tok = full * 4 + es::min(ramp, simd<uint32_t, 16>(tail - 1));
            else {
                tok = entries(g, t, full, tail);
                if (have < 16) { const uint32_t last = tok[have - 1]; tok.merge(simd<uint32_t, 16>(last), ramp >= have); }
            }
            const simd<uint32_t, 16> p = tok * KV;
            const simd_mask<16> gone = ramp >= have;
            if ((tok >= pos).any() || (at16<1>(status, simd<uint32_t, 16>(tok * 4)) != 0u).any()) { ok = false; break; }
            const simd<float, 16> f = halves(scales, p) * 0.0625f, fv = halves(scales + 4, p);
            simd<float, N * 16> d = 0.f;
#pragma unroll
            for (uint32_t k = 0; k < 256; k += 64) {
                simd<uint32_t, 128> w = at16<8>(ks, p + k / 2);
                simd<uint8_t, 512> b = w.template bit_cast_view<uint8_t>();
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    simd<uint16_t, 256> z;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        simd<uint16_t, 16> c = convert<uint16_t>(simd<uint8_t, 16>(b.template select<16, 4>((s * 2 + j / 4) * 64 + j % 4)));
                        z.template select<32, 1>(j * 32) = c.template replicate_vs_w_hs<16, 1, 2, 0>(0) << by;
                    }
                    d = xmx::dpas<8, N, float, float, half_t, half_t>(d, nibbles(z), simd<half_t, N * 16>(q.template select<N * 16, 1>((k / 16 + s) * N * 16)));
                }
            }
            simd<half_t, N * 16> e;
            simd<float, N> old;
#pragma unroll
            for (int h = 0; h < N; ++h) {
                simd<float, 16> v = d.template select<16, 1>(h * 16) * f;
                v.merge(NEG, gone);
                const float m = es::hmax<float>(v), m0 = top[h], n = m > m0 ? m : m0;
                simd<float, 16> w = es::exp(simd<float, 16>(v - n));
                w.merge(0.f, gone);
                old[h] = m0 - n;
                top[h] = n;
                sum[h] = float(sum[h]) * float(es::exp(simd<float, 1>(m0 - n))[0]) + es::reduce<float>(w, std::plus<>());
                e.template select<16, 1>(h * 16) = convert<half_t>(simd<float, 16>(w * fv));
            }
            old = es::exp(old);
            const simd<float, N * 16> fade = old.template replicate_vs_w_hs<N, 1, 16, 0>(0);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                simd<uint64_t, 32> w = x::lsc_gather<uint64_t, 2, x::lsc_data_size::u64, C, C, 16, uint32_t>((const uint64_t *)vs, simd<uint32_t, 16>(p + c * 16));
                simd<uint16_t, 256> b = convert<uint16_t>(simd<uint8_t, 256>(w.template bit_cast_view<uint8_t>()));
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    simd<uint16_t, 256> z;
#pragma unroll
                    for (int j = 0; j < 16; ++j)
                        z.template select<16, 2>(j / 2 * 32 + j % 2) = b.template replicate_vs_w_hs<8, 1, 2, 0>((i * 16 + j) * 8) << simd<uint16_t, 16>(by.template select<16, 1>(0));
                    const int at = (c * 2 + i) * N * 16;
                    simd<float, N * 16> a = acc.template select<N * 16, 1>(at) * fade;
                    acc.template select<N * 16, 1>(at) = xmx::dpas<8, N, float, float, half_t, half_t>(a, nibbles(z), e);
                }
            }
        }
        if (!ok) sum = std::numeric_limits<float>::quiet_NaN();
#pragma unroll
        for (int h = 0; h < N; ++h) {
            float *o = out + (((size_t)r * Q + h0 + h) * parts + sp) * 258;
            simd<float, 2> head; head[0] = top[h]; head[1] = sum[h];
            block_store<float, 2>(o, head, properties{alignment<4>});
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                simd<float, 64> v;
#pragma unroll
                for (int i = 0; i < 4; ++i) v.template select<16, 1>(i * 16) = acc.template select<16, 1>(((c * 4 + i) * N + h) * 16);
                block_store<float, 64>(o + 2 + c * 64, v, properties{alignment<4>});
            }
        }
    }
};
template <int N, int Q> struct split_rows {
    const float *qg; const uint8_t *history; float *out; const uint32_t *groups, *counts, *status; uint32_t first;
    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        split_base<N, Q>::run(it, qg, history, out, groups, counts, status, first + uint32_t(it.get_group(1)) + 1);
    }
};
// Dasselbe für Zeilen verschiedener Folgen: KV, Status und Position je Zeile aus Tabellen.
template <int N, int Q> struct split_slots {
    const float *qg; const uint64_t *history; float *out; const uint32_t *groups, *counts; const uint64_t *status; const uint32_t *firsts;
    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        const uint32_t r = it.get_group(1);
        const uint64_t h = block_load<uint64_t, 1>(history + r)[0], st = block_load<uint64_t, 1>(status + r)[0];
        split_base<N, Q>::run(it, qg, reinterpret_cast<const uint8_t *>(h), out, groups, counts, reinterpret_cast<const uint32_t *>(st), block_load<uint32_t, 1>(firsts + r)[0] + 1);
    }
};
// Nur Namen. Erbte der Kernel seine Felder, gäbe der Übersetzer sie als ein einziges Argument weiter.
struct ik_qsa_split;
struct ik_qsa_split_slots;
struct ik_qsa_split16;
struct ik_qsa_split16_slots;

#ifndef CHECK_ON_CPU
struct ik_qsa_rows {
    const float *qg; const uint8_t *history; float *out; const uint32_t *groups, *counts, *status; uint32_t first;
    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        slm_init<SLM>();
        const uint32_t lid = it.get_local_id(2), kvh = it.get_group(2), r = it.get_group(1), pos = first + r + 1, full = pos / 4, tail = pos % 4;
        const uint32_t tiles = TOP / 4 + (tail ? 1 : 0);
        const uint32_t *g = groups + (size_t)r * TOP;
        const uint8_t *ks = history + 128 * kvh, *vs = history + 256 + 128 * kvh, *scales = history + 512 + 2 * kvh;
        const float *q0 = qg + ((size_t)r * 24 + kvh * HEADS) * 512;
        const simd<uint32_t, 16> ramp(0u, 1u);
        simd<uint16_t, 32> by = simd<uint16_t, 2>(6, uint16_t(-4)).template replicate<16>(); // unteres, dann oberes Halbbyte
        // 1. Scores je Kachel, gleich als Anteile zum Höchstwert der Kachel.
        simd<float, 16> top = NEG, sum = 0.f;
        bool ok = block_load<uint32_t, 1>(counts + r)[0] == TOP;
        {
            simd<half_t, HEADS * 256> q;
#pragma unroll
            for (int i = 0; i < HEADS * 4; ++i) {
                simd<uint64_t, 32> v = x::lsc_block_load<uint64_t, 32, x::lsc_data_size::default_size, C, C>((const uint64_t *)(q0 + i / 4 * 512 + i % 4 * 64));
                simd<half_t, 64> w = convert<half_t>(simd<float, 64>(v.template bit_cast_view<float>()));
#pragma unroll
                for (int j = 0; j < 4; ++j) q.template select<16, 1>(((i % 4 * 4 + j) * HEADS + i / 4) * 16) = w.template select<16, 1>(j * 16);
            }
            for (uint32_t t = lid; t < tiles; t += THREADS) {
                const simd<uint32_t, 16> tok = entries(g, t, full, tail), p = tok * KV;
                simd_mask<16> gone = false;
                if (t == TOP / 4) gone = ramp >= tail;
                if ((tok >= pos).any() || (at16<1>(status, simd<uint32_t, 16>(tok * 4)) != 0u).any()) { ok = false; break; }
                const simd<float, 16> f = halves(scales, p) * 0.0625f;
                simd<float, 192> acc = 0.f;
                for (uint32_t k = 0; k < 256; k += 64) {
                    simd<uint32_t, 128> w = at16<8>(ks, p + k / 2);
                    simd<uint8_t, 512> b = w.template bit_cast_view<uint8_t>();
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        simd<uint16_t, 256> z;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            simd<uint16_t, 16> c = convert<uint16_t>(simd<uint8_t, 16>(b.template select<16, 4>((s * 2 + j / 4) * 64 + j % 4)));
                            z.template select<32, 1>(j * 32) = c.template replicate_vs_w_hs<16, 1, 2, 0>(0) << by;
                        }
                        const simd<half_t, 256> kv = nibbles(z);
                        simd<half_t, 192> a = q.template select<192, 1>((k / 16 + s) * 192);
                        simd<float, 128> u = acc.template select<128, 1>(0);
                        simd<float, 64> l = acc.template select<64, 1>(128);
                        acc.template select<128, 1>(0) = xmx::dpas<8, 8, float, float, half_t, half_t>(u, kv, simd<half_t, 128>(a.template select<128, 1>(0)));
                        acc.template select<64, 1>(128) = xmx::dpas<8, 4, float, float, half_t, half_t>(l, kv, simd<half_t, 64>(a.template select<64, 1>(128)));
                    }
                }
                simd<half_t, 192> e;
                simd<float, 16> most = NEG;
#pragma unroll
                for (int h = 0; h < HEADS; ++h) {
                    simd<float, 16> v = acc.template select<16, 1>(h * 16) * f;
                    v.merge(NEG, gone);
                    const float m = es::hmax<float>(v), m0 = top[h];
                    most[h] = m;
                    simd<float, 16> w = es::exp(simd<float, 16>(v - m));
                    w.merge(0.f, gone);
                    e.template select<16, 1>(h * 16) = convert<half_t>(w);
                    const float n = m > m0 ? m : m0;
                    simd<float, 2> d; d[0] = m0 - n; d[1] = m - n;
                    d = es::exp(d);
                    sum[h] = float(sum[h]) * float(d[0]) + es::reduce<float>(w, std::plus<>()) * float(d[1]);
                    top[h] = n;
                }
                share_put(t, e);
                x::lsc_slm_block_store<float, 16>(MOST + t * 64, most);
            }
        }
        if (!ok) top = std::numeric_limits<float>::quiet_NaN();
        x::lsc_slm_block_store<float, 16>(SUMS + lid * 128, top);
        x::lsc_slm_block_store<float, 16>(SUMS + lid * 128 + 64, sum);
        barrier();
        {
            simd<float, 16 * 32> a;
#pragma unroll
            for (int i = 0; i < 8; ++i) a.template select<64, 1>(i * 64) = x::lsc_slm_block_load<float, 64>(SUMS + i * 256);
            top = a.template select<16, 1>(0);
            simd_mask<16> bad = a.template select<16, 1>(0) != a.template select<16, 1>(0);
#pragma unroll
            for (int i = 1; i < 16; ++i) { simd<float, 16> m = a.template select<16, 1>(i * 32); bad |= m != m; top = es::max(top, m); }
            sum = 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) sum += simd<float, 16>(a.template select<16, 1>(i * 32 + 16)) * es::exp(simd<float, 16>(a.template select<16, 1>(i * 32) - top));
            ok = !bad.any();
        }
        // Anteile zum Höchstwert der Zeile, gleich mit der Skala der Werte.
        for (uint32_t t = lid; t < tiles; t += THREADS) {
            simd<half_t, 192> e = share(t);
            const simd<float, 16> most = es::exp(simd<float, 16>(x::lsc_slm_block_load<float, 16>(MOST + t * 64) - top)), f = halves(scales + 4, entries(g, t, full, tail) * KV);
#pragma unroll
            for (int h = 0; h < HEADS; ++h) {
                simd<float, 16> v = convert<float>(simd<half_t, 16>(e.template select<16, 1>(h * 16)));
                e.template select<16, 1>(h * 16) = convert<half_t>(simd<float, 16>(v * (f * float(most[h]))));
            }
            share_put(t, e);
        }
        barrier();
        // 2. 32 Spalten je Thread, jede zweite Kachel.
        const uint32_t c = lid % 8, part = lid / 8;
        simd<float, 384> acc = 0.f; // [2 x 16 Spalten][12 Köpfe][16]
        if (ok) for (uint32_t t = part; t < tiles; t += 2) {
            const simd<uint32_t, 16> p = entries(g, t, full, tail) * KV;
            simd<half_t, 192> e = share(t);
            simd<uint64_t, 32> w = x::lsc_gather<uint64_t, 2, x::lsc_data_size::u64, C, C, 16, uint32_t>((const uint64_t *)vs, simd<uint32_t, 16>(p + c * 16));
            simd<uint16_t, 256> b = convert<uint16_t>(simd<uint8_t, 256>(w.template bit_cast_view<uint8_t>()));
#pragma unroll
            for (int d = 0; d < 2; ++d) {
                simd<uint16_t, 256> z;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    z.template select<16, 2>(j / 2 * 32 + j % 2) = b.template replicate_vs_w_hs<8, 1, 2, 0>((d * 16 + j) * 8) << simd<uint16_t, 16>(by.template select<16, 1>(0));
                }
                const simd<half_t, 256> kv = nibbles(z);
                simd<float, 128> u = acc.template select<128, 1>(d * 192);
                simd<float, 64> m = acc.template select<64, 1>(d * 192 + 128);
                acc.template select<128, 1>(d * 192) = xmx::dpas<8, 8, float, float, half_t, half_t>(u, kv, simd<half_t, 128>(e.template select<128, 1>(0)));
                acc.template select<64, 1>(d * 192 + 128) = xmx::dpas<8, 4, float, float, half_t, half_t>(m, kv, simd<half_t, 64>(e.template select<64, 1>(128)));
            }
        }
        barrier();
        // Thread `lid` gibt der anderen Hälfte sechs Köpfe ab und schreibt selbst sechs.
#pragma unroll
        for (int d = 0; d < 2; ++d) {
            simd<float, 96> v = acc.template select<96, 1>(d * 192 + 0);
            if (part == 0) v = acc.template select<96, 1>(d * 192 + 96);
            x::lsc_slm_block_store<float, 64>(lid * 1024 + d * 512, simd<float, 64>(v.template select<64, 1>(0)));
            x::lsc_slm_block_store<float, 32>(lid * 1024 + d * 512 + 256, simd<float, 32>(v.template select<32, 1>(64)));
        }
        barrier();
        const simd<float, 16> f = ok ? simd<float, 16>(es::inv(sum)) : simd<float, 16>(std::numeric_limits<float>::quiet_NaN());
        const uint32_t other = (lid ^ 8) * 1024;
        // Alle 12 Köpfe x 256 Werte in SLM [16384..28672) (<= SLM = 59840) sammeln, damit jeder Kopf
        // vor der komponentenweisen Gate-Multiplikation vollständig per fwht256 rücktransformiert wird.
        constexpr uint32_t HBUF = 16384;
#pragma unroll
        for (int d = 0; d < 2; ++d) {
            simd<float, 96> v = acc.template select<96, 1>(d * 192), o;
            if (part) v = acc.template select<96, 1>(d * 192 + 96);
            o.template select<64, 1>(0) = x::lsc_slm_block_load<float, 64>(other + d * 512);
            o.template select<32, 1>(64) = x::lsc_slm_block_load<float, 32>(other + d * 512 + 256);
            v += o;
#pragma unroll
            for (int h = 0; h < 6; ++h) {
                const uint32_t head = part * 6 + h, at = c * 32 + d * 16;
                x::lsc_slm_block_store<float, 16>(HBUF + head * 1024 + at * 4, simd<float, 16>(v.template select<16, 1>(h * 16)));
            }
        }
        barrier();
        if (lid < HEADS) {
            simd<float, 256> hv;
#pragma unroll
            for (int k = 0; k < 4; ++k) hv.template select<64, 1>(k * 64) = x::lsc_slm_block_load<float, 64>(HBUF + lid * 1024 + k * 256);
            simd<float, 256> y = fwht256_simd(hv) * float(f[lid]);
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const uint32_t at = k * 16;
                simd<float, 16> gate = x::lsc_block_load<float, 16, x::lsc_data_size::default_size, C, C>(q0 + lid * 512 + 256 + at);
                simd<float, 16> out16 = y.template select<16, 1>(at) * es::inv(simd<float, 16>(es::exp(simd<float, 16>(-gate)) + 1.f));
                x::lsc_block_store<float, 16, x::lsc_data_size::default_size, WB, WB>(out + ((size_t)r * 24 + kvh * HEADS + lid) * 256 + at, out16);
            }
        }
    }
};

void ikarus_instantiate_esimd_qsa_rows(sycl::queue &q) {
    sycl::nd_range<3> r({1, 1, 1}, {1, 1, 1});
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_qsa_rows>(r, ik_qsa_rows{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_qsa_split>(r, split_rows<6, 24>{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_qsa_split_slots>(r, split_slots<6, 24>{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_qsa_split16>(r, split_rows<4, 16>{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_qsa_split16_slots>(r, split_slots<4, 16>{}); });
}
#endif
