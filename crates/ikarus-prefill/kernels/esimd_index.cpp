// Gruppenwahl von Qwen4 beim Einlesen, Bewerten und Auswählen in einem Zug. Nur mit IKARUS_INDEX_FUSED=1.
// Heute schreibt `index_scores_tiled` jeden Score in den Speicher und `index_topk_wg256` liest ihn bis zu sechsmal. Hier werden nur
// Kandidaten gespeichert. Ablauf für `rows` Zeilen (Vielfaches von 8):
//   1. ik_index_sample: Scores einer Stichprobe ganzer Kacheln als FP16.
//   2. ik_index_bound:  je Zeile eine Schranke, über der voraussichtlich etwas mehr als 512 Gruppen liegen.
//   3. ik_index_filter: alle Scores, gespeichert wird nur, was die Schranke erreicht.
//   4. ik_index_select: genau die besten 512 der Kandidaten, bei Gleichstand die kleinste ID, aufsteigend.
//   5. ik_index_redo:   Rückweg, alle Scores der Zeilen mit REDO. Darauf wählt `index_topk_wg256` mit redo = 1 nur für diese Zeilen.
// Die Schranke darf beliebig falsch sein: Mit 512 oder mehr Kandidaten sind alle besten 512 samt Gleichständen dabei. Sonst, bei zu vielen
// Kandidaten oder nicht endlichen Werten schreibt Schritt 4 `REDO`, und die Zeile geht den Rückweg.
// Die Rechnung je Score ist die von `index_scores`: dieselben acht DPAS-Schritte zu 16 Werten in derselben Folge, dann dieselbe Summe.
// Vorlage für die Stichprobe: launch_topk_sample in XeStrata (qsa_select.cpp). Dort folgt sie auf vollständig gespeicherte Scores.
//   keys [Kachel][128][16] FP16, q [Zeile][4][128] FP32, bound [Zeile] FP32
//   part [Zeile][Abschnitt][room + 1][2]: vorn die Zahl der Kandidaten, dann Paare (Score, ID). room + 1 ist ein Vielfaches von 32,
//   weil die Auswahl immer 32 Paare auf einmal liest. Sonst REDO für alle Zeilen.
#include "esimd_rows.hpp"
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace x = sycl::ext::intel::experimental::esimd;
namespace es = sycl::ext::intel::esimd;
using half_t = sycl::half;
constexpr auto C = x::cache_hint::cached;
constexpr auto WB = x::cache_hint::write_back;
constexpr auto DS = x::lsc_data_size::default_size;
constexpr uint32_t ROWS = 8, TOP = 512, SAMPLE = 128, SPAN = 256, MOST = 1984, REDO = 0xfffffffeu, BAD = 0xffffffffu;
constexpr uint32_t INF = 0x7f800000u;

// Kopf h, Schritt k, Zeile r: [k][h][r][16]
ESIMD_INLINE simd<half_t, 4096> queries(const float *q) {
    simd<half_t, 4096> o;
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            simd<uint64_t, 32> v = x::lsc_block_load<uint64_t, 32, DS, C, C>((const uint64_t *)(q + r * 512 + i * 64));
            simd<half_t, 64> w = convert<half_t>(simd<float, 64>(v.template bit_cast_view<float>()));
#pragma unroll
            for (int j = 0; j < 4; ++j) o.template select<16, 1>((((i % 2) * 4 + j) * 32 + i / 2 * 8 + r) * 16) = w.template select<16, 1>(j * 16);
        }
    return o;
}

// Scores von 8 Zeilen und den 16 Gruppen einer Kachel. `bad` wird NaN, wo ein Skalarprodukt nicht endlich ist.
ESIMD_INLINE void score(simd<half_t, 4096> &q, const half_t *tile, simd<float, 128> &s, simd<float, 128> &bad) {
    simd<float, 512> a = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        simd<uint64_t, 64> l = x::lsc_block_load<uint64_t, 64, DS, C, C>((const uint64_t *)(tile + k * 256));
        simd<half_t, 256> v = l.template bit_cast_view<half_t>(), w;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            w.template select<16, 2>(p * 32) = v.template select<16, 1>(p * 32);
            w.template select<16, 2>(p * 32 + 1) = v.template select<16, 1>(p * 32 + 16);
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            simd<float, 128> t = a.template select<128, 1>(h * 128);
            simd<half_t, 128> u = q.template select<128, 1>((k * 4 + h) * 128);
            a.template select<128, 1>(h * 128) = xmx::dpas<8, 8, float, float, half_t, half_t>(t, w, u);
        }
    }
    simd<float, 128> d = a.template select<128, 1>(0);
    bad = d * 0.f;
    s = es::max(d, simd<float, 128>(0.f));
#pragma unroll
    for (int h = 1; h < 4; ++h) {
        d = a.template select<128, 1>(h * 128);
        bad += d * 0.f;
        s += es::max(d, simd<float, 128>(0.f));
    }
}

// Stichprobe eines Blocks von 8 Zeilen: `count` volle Kacheln im Abstand `step`, die für alle acht sichtbar sind.
struct plan { uint32_t groups, count, step; };
ESIMD_INLINE plan sample_of(uint32_t first, uint32_t row) {
    const uint32_t groups = (first + (row & ~7u) + 1) / 4, tiles = groups / 16;
    const uint32_t step = tiles <= SAMPLE ? 1 : (tiles + SAMPLE - 1) / SAMPLE;
    return {groups, tiles / step, step};
}

struct ik_index_sample;
struct ik_index_bound;
struct ik_index_filter;
struct ik_index_select;
struct ik_index_redo;

// Startgitter (rows / 8, 1, 1). Ausgabe [Zeile][SAMPLE][16] FP16.
struct index_sample {
    const half_t *keys; const float *q; half_t *out; uint32_t first;
    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        const uint32_t row = it.get_group(2) * ROWS;
        const plan p = sample_of(first, row);
        simd<half_t, 4096> qs = queries(q + (size_t)row * 512);
        for (uint32_t i = 0; i < p.count; ++i) {
            simd<float, 128> s, bad;
            score(qs, keys + (size_t)(i * p.step + p.step / 2) * 2048, s, bad);
            simd<half_t, 128> h = convert<half_t>(simd<float, 128>(s + bad));
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                simd<half_t, 16> v = h.template select<16, 1>(r * 16);
                x::lsc_block_store<uint64_t, 4, DS, WB, WB>((uint64_t *)(out + ((size_t)(row + r) * SAMPLE + i) * 16), simd<uint64_t, 4>(v.template bit_cast_view<uint64_t>()));
            }
        }
    }
};

// Startgitter (rows, 1, 1). `want`: so viele Kandidaten sollen es etwa werden.
struct index_bound {
    const half_t *sample; float *bound; uint32_t first, want;
    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        const uint32_t row = it.get_group(2);
        const plan p = sample_of(first, row);
        const simd<uint16_t, 32> ramp(uint16_t(0), uint16_t(1));
        simd<uint16_t, SAMPLE * 16> v = uint16_t(0);
#pragma unroll
        for (int i = 0; i < SAMPLE / 8; ++i) {
            simd<uint64_t, 32> l = x::lsc_block_load<uint64_t, 32, DS, C, C>((const uint64_t *)(sample + ((size_t)row * SAMPLE + i * 8) * 16));
            v.template select<128, 1>(i * 128) = l.template bit_cast_view<uint16_t>();
        }
        const uint32_t have = p.count * 16, rank = p.groups ? (uint32_t)((uint64_t)want * have / p.groups) : 0;
        uint32_t top = 0;
        if (p.groups > TOP && rank)
            for (int bit = 14; bit >= 0; --bit) {
                const uint16_t c = uint16_t(top | 1u << bit);
                simd<uint16_t, 32> n = uint16_t(0);
#pragma unroll
                for (uint32_t i = 0; i < SAMPLE / 2; ++i) {
                    simd<uint16_t, 32> w = v.template select<32, 1>(i * 32);
                    simd_mask<32> on = w >= c;
                    simd_mask<32> in = simd<uint16_t, 32>(ramp + uint16_t(i * 32)) < uint16_t(have);
                    n += simd<uint16_t, 32>(on & in);
                }
                if (es::reduce<uint32_t>(simd<uint32_t, 32>(n), std::plus<>()) >= rank) top = c;
            }
        // Ohne brauchbare Schranke nimmt der Filter nichts an, und die Zeile geht den Rückweg.
        simd<uint16_t, 1> t = uint16_t(top);
        simd<float, 1> b = convert<float>(simd<half_t, 1>(t.template bit_cast_view<half_t>()));
        simd<uint32_t, 1> u = b.template bit_cast_view<uint32_t>();
        if (top == 0 || top >= 0x7c00u) u = INF;
        x::lsc_block_store<uint32_t, 1, DS, WB, WB>((uint32_t *)bound + row, u);
    }
};

// Startgitter (rows / 8, Abschnitte zu SPAN Kacheln, 1): Nachbarn im Gitter lesen dieselben Schlüssel.
struct index_filter {
    const half_t *keys; const float *q; const float *bound; uint32_t *part; uint32_t first, spans, room;
    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        const uint32_t row = it.get_group(2) * ROWS, span = it.get_group(1);
        const uint32_t most = (first + row + ROWS) / 4, tiles = (most + 15) / 16;
        const uint32_t t0 = span * SPAN, t1 = es::min(t0 + SPAN, tiles);
        const uint32_t wide = (room + 1) * 8, line = wide * spans;   // Bytes je Abschnitt und je Zeile
        uint8_t *const base = (uint8_t *)part + (size_t)row * line + (size_t)span * wide;
        const simd<uint32_t, 16> lane(0u, 1u);
        const simd<uint32_t, 16> below = (simd<uint32_t, 16>(1u) << lane) - 1u;
        simd<uint32_t, 8> count = 0u, wrong = 0u;
        if (t0 < t1) {
            simd<half_t, 4096> qs = queries(q + (size_t)row * 512);
            simd<float, 8> low = x::lsc_block_load<float, 8, DS, C, C>(bound + row);
            for (uint32_t t = t0; t < t1; ++t) {
                if (t + 2 < t1)
#pragma unroll
                    for (int i = 0; i < 8; ++i) x::lsc_prefetch<uint64_t, 64, DS, C, C>((const uint64_t *)(keys + (size_t)(t + 2) * 2048 + i * 256));
                simd<float, 128> s, bad;
                score(qs, keys + (size_t)t * 2048, s, bad);
                const simd<uint32_t, 16> id = lane + t * 16;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const simd_mask<16> seen = id < (first + row + r + 1) / 4;
                    simd<float, 16> v = s.template select<16, 1>(r * 16), z = bad.template select<16, 1>(r * 16);
                    const uint32_t nan = es::pack_mask(simd_mask<16>((z != z) & seen));
                    const uint32_t hit = es::pack_mask(simd_mask<16>((v >= float(low[r])) & seen));
                    wrong[r] |= nan;
                    if (hit) {
                        const uint32_t n = count[r], more = es::cbit(hit);
                        if (n + more <= room) {
                            simd<uint32_t, 16> at = (es::cbit(simd<uint32_t, 16>(below & hit)) + n + 1u) * 8u + r * line;
                            simd<uint32_t, 32> o;
                            o.template select<16, 1>(0) = v.template bit_cast_view<uint32_t>();
                            o.template select<16, 1>(16) = id;
                            x::lsc_scatter<uint32_t, 2, x::lsc_data_size::u32, WB, WB, 16, uint32_t>((uint32_t *)base, at, o, es::unpack_mask<16>(hit));
                        } else wrong[r] = 1u;
                        count[r] = n + more;
                    }
                }
            }
        }
        count.merge(simd<uint32_t, 8>(BAD), simd_mask<8>(wrong != 0u));
        x::lsc_scatter<uint32_t, 1, x::lsc_data_size::u32, WB, WB, 8, uint32_t>((uint32_t *)base, simd<uint32_t, 8>(simd<uint32_t, 8>(0u, 1u) * line), count);
    }
};

// Startgitter (rows, 1, 1). SLM: Scores [MOST + 32], IDs [MOST + 32], zusammen unter 16 KB.
struct index_select {
    const uint32_t *part; uint32_t *ids, *counts; uint32_t spans, room;
    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        constexpr uint32_t IDS = (MOST + 32) * 4;
        slm_init<IDS * 2>();
        const uint32_t row = it.get_group(2), wide = (room + 1) * 2;
        const uint32_t *base = part + (size_t)row * wide * spans;
        uint32_t *out = ids + (size_t)row * TOP;
        uint32_t n = 0;
        bool ok = (room & 31) == 31;
        // Je acht Abschnitte: die ersten 31 Paare aller acht zugleich holen, dann der Rest.
        for (uint32_t s0 = 0; s0 < spans && ok; s0 += 8) {
            simd<uint32_t, 512> head;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t s = es::min(s0 + i, spans - 1);
                head.template select<64, 1>(i * 64) = x::lsc_block_load<uint32_t, 64, DS, C, C>(base + (size_t)s * wide);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t s = s0 + i, c = head[i * 64];
                if (s >= spans || !ok) continue;
                if (c > room || n + c > MOST) { ok = false; continue; }
                simd<uint32_t, 32> v = 0u, d = 0u;
                v.template select<31, 1>(0) = head.template select<31, 2>(i * 64 + 2);
                d.template select<31, 1>(0) = head.template select<31, 2>(i * 64 + 3);
                x::lsc_slm_block_store<uint32_t, 32>(n * 4, v);
                x::lsc_slm_block_store<uint32_t, 32>(IDS + n * 4, d);
                for (uint32_t j = 31; j < c; j += 32) {
                    simd<uint32_t, 64> l = x::lsc_block_load<uint32_t, 64, DS, C, C>(base + (size_t)s * wide + (j + 1) * 2);
                    x::lsc_slm_block_store<uint32_t, 32>((n + j) * 4, simd<uint32_t, 32>(l.template select<32, 2>(0)));
                    x::lsc_slm_block_store<uint32_t, 32>(IDS + (n + j) * 4, simd<uint32_t, 32>(l.template select<32, 2>(1)));
                }
                n += c;
            }
        }
        simd<uint32_t, 1> done = REDO;
        if (ok && n >= TOP) {
            const simd<uint32_t, 16> lane(0u, 1u);
            const simd<uint32_t, 16> below = (simd<uint32_t, 16>(1u) << lane) - 1u;
            // Jeder Score ist positiv und endlich: Seine Bits ordnen wie der Wert, 0 heißt leer.
            simd<uint32_t, MOST> v;
#pragma unroll
            for (uint32_t i = 0; i < MOST / 64; ++i) v.template select<64, 1>(i * 64) = x::lsc_slm_block_load<uint32_t, 64>(i * 256);
#pragma unroll
            for (uint32_t i = 0; i < MOST / 16; ++i) v.template select<16, 1>(i * 16).merge(simd<uint32_t, 16>(0u), simd_mask<16>((lane + i * 16) >= n));
            auto reach = [&](uint32_t c) SYCL_ESIMD_FUNCTION {
                simd<uint32_t, 16> m = 0u;
#pragma unroll
                for (uint32_t i = 0; i < MOST / 16; ++i) {
                    simd<uint32_t, 16> w = v.template select<16, 1>(i * 16);
                    m += simd<uint32_t, 16>(simd_mask<16>(w >= c));
                }
                return es::reduce<uint32_t>(m, std::plus<>());
            };
            uint32_t cut = 0;
            for (int bit = 30; bit >= 0; --bit)
                if (reach(cut | 1u << bit) >= TOP) cut |= 1u << bit;
            const uint32_t ties = TOP - reach(cut + 1);
            uint32_t written = 0, equal = 0;
            for (uint32_t i = 0; i < n; i += 16) {
                simd<uint32_t, 16> w = x::lsc_slm_block_load<uint32_t, 16>(i * 4);
                simd<uint32_t, 16> d = x::lsc_slm_block_load<uint32_t, 16>(IDS + i * 4);
                const simd_mask<16> in = (lane + i) < n;
                const uint32_t same = es::pack_mask(simd_mask<16>((w == cut) & in));
                const simd_mask<16> early = (es::cbit(simd<uint32_t, 16>(below & same)) + equal) < ties;
                const uint32_t take = es::pack_mask(simd_mask<16>((w > cut) & in)) | (same & es::pack_mask(early));
                if (take) x::lsc_scatter<uint32_t, 1, x::lsc_data_size::u32, WB, WB, 16, uint32_t>(out, simd<uint32_t, 16>((es::cbit(simd<uint32_t, 16>(below & take)) + written) * 4u), d, es::unpack_mask<16>(take));
                written += es::cbit(take);
                equal += es::cbit(same);
            }
            done = written;
        }
        x::lsc_block_store<uint32_t, 1, DS, WB, WB>(counts + row, done);
    }
};

// Startgitter (rows / 8, Abschnitte zu SPAN Kacheln, 1). Schreibt [Zeile][stride] nur für Zeilen mit REDO. Gruppen hinter dem Ende einer
// Zeile bekommen irgendeinen Wert, die Auswahl liest sie nicht.
struct index_redo {
    const half_t *keys; const float *q; const uint32_t *counts; float *out; uint32_t first, stride;
    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        const uint32_t row = it.get_group(2) * ROWS, t0 = it.get_group(1) * SPAN, t1 = es::min(t0 + SPAN, stride / 16);
        simd<uint32_t, 8> c = x::lsc_block_load<uint32_t, 8, DS, C, C>(counts + row);
        const uint32_t todo = es::pack_mask(simd_mask<8>(c == REDO));
        if (todo == 0 || (first + row + ROWS) / 4 <= t0 * 16) return;
        simd<half_t, 4096> qs = queries(q + (size_t)row * 512);
        for (uint32_t t = t0; t < t1; ++t) {
            simd<float, 128> s, bad;
            score(qs, keys + (size_t)t * 2048, s, bad);
            s += bad;
#pragma unroll
            for (int r = 0; r < 8; ++r)
                if (todo >> r & 1) x::lsc_block_store<float, 16, DS, WB, WB>(out + (size_t)(row + r) * stride + t * 16, simd<float, 16>(s.template select<16, 1>(r * 16)));
        }
    }
};

#ifndef CHECK_ON_CPU
void ikarus_instantiate_esimd_index(sycl::queue &q) {
    sycl::nd_range<3> r({1, 1, 1}, {1, 1, 1});
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_index_sample>(r, index_sample{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_index_bound>(r, index_bound{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_index_filter>(r, index_filter{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_index_select>(r, index_select{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_index_redo>(r, index_redo{}); });
}
#endif
