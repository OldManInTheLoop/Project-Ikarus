// GDN-Zustand über viele Zeilen für 48 Wertköpfe an 16 Schlüsselköpfen (Flash-Next), in Blöcken zu 16 Zeilen.
// Rechnung wie `prefill_gdn_wy_*` in scan.cl (gleiche Genauigkeit, Nachweis docs/rowsel flash-next), anders verteilt: Jeder Thread hält
// 8 Wertspalten des Zustands mit allen 128 Schlüsselzeilen. Alle Summen bleiben dadurch in einem Thread, es braucht keine Schranke und
// keinen SLM. Was nur vom Schlüsselkopf abhängt, rechnet `prep` einmal statt dreimal.
//   packed [T][10336]: q, k je [16][128], v [48][128], beta [48], decay [48]; state [48][128 k][128 v]; out [T][48][128]
//   pre [Block][16][3584] FP32-Worte: K und Q in FP16 [8 Teile][8 k-Paare][16 Zeilen][2], K als [8][8 Zeilenpaare][16 k][2],
//     dahinter K K^T [j][r] und K Q^T [j][r] in FP32
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <cstdint>
using namespace sycl::ext::intel::esimd;
namespace x = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using half_t = sycl::half;
constexpr auto C = x::cache_hint::cached;
constexpr auto WB = x::cache_hint::write_back;
constexpr uint32_t ROW = 10336, V0 = 4096, B0 = 10240, PRE = 14336, KT = 8192, KK = 12288, QK = 13312, GROUP = 24;

template<int N> ESIMD_INLINE simd<float, 16 * N> rows16(const float *p, simd<uint32_t, 16> at) { return x::lsc_gather<float, N, x::lsc_data_size::u32, C, C, 16, uint32_t>(p, at); }
ESIMD_INLINE simd<uint32_t, 16> lanes(uint32_t step) { return simd<uint32_t, 16>(0u, step); }

struct ik_gdn48_prep {
    const float *packed; uint8_t *pre; uint32_t rows;
    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        const uint32_t h = it.get_group(2), c = it.get_group(1), n = rows - c * 16 < 16 ? rows - c * 16 : 16;
        const float *p = packed + (size_t)c * 16 * ROW + h * 128;
        uint8_t *o = pre + ((size_t)c * 16 + h) * PRE;
        const simd<uint32_t, 16> t = lanes(1), at = t * (ROW * 4);
        const simd_mask<16> on = t < n;
        simd<uint32_t, 16> safe = 0u; safe.merge(at, on);
        simd<float, 256> kk = 0.f, qk = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            simd<float, 256> f[2]; // K, Q als [k][Zeile]
#pragma unroll
            for (int w = 0; w < 2; ++w) {
#pragma unroll
                for (int j = 0; j < 2; ++j) f[w].template select<128, 1>(j * 128) = rows16<8>(p + (w ? 0 : 2048) + i * 16 + j * 8, safe);
#pragma unroll
                for (int k = 0; k < 16; ++k) { simd<float, 16> z = 0.f; z.merge(f[w].template select<16, 1>(k * 16), on); f[w].template select<16, 1>(k * 16) = z; }
                simd<half_t, 256> g = convert<half_t>(f[w]), v;
#pragma unroll
                for (int k = 0; k < 16; ++k) v.template select<16, 2>(k / 2 * 32 + k % 2) = g.template select<16, 1>(k * 16);
                x::lsc_block_store<uint64_t, 64, x::lsc_data_size::default_size, WB, WB>((uint64_t *)(o + w * 4096 + i * 512), v.template bit_cast_view<uint64_t>());
                if (w == 0) {
#pragma unroll
                    for (int r = 0; r < 16; ++r) v.template select<16, 2>(r / 2 * 32 + r % 2) = g.template select<16, 16>(r);
                    x::lsc_block_store<uint64_t, 64, x::lsc_data_size::default_size, WB, WB>((uint64_t *)(o + KT + i * 512), v.template bit_cast_view<uint64_t>());
                }
            }
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                simd<float, 16> a = f[0].template select<16, 1>(k * 16), b = f[1].template select<16, 1>(k * 16);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float s = a[j];
                    kk.template select<16, 1>(j * 16) += a * s;
                    qk.template select<16, 1>(j * 16) += b * s;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            x::lsc_block_store<float, 64, x::lsc_data_size::default_size, WB, WB>((float *)(o + KK + i * 512), simd<float, 64>(kk.template select<64, 1>(i * 128)));
            x::lsc_block_store<float, 64, x::lsc_data_size::default_size, WB, WB>((float *)(o + KK + i * 512 + 256), simd<float, 64>(kk.template select<64, 1>(i * 128 + 64)));
            x::lsc_block_store<float, 64, x::lsc_data_size::default_size, WB, WB>((float *)(o + QK + i * 512), simd<float, 64>(qk.template select<64, 1>(i * 128)));
            x::lsc_block_store<float, 64, x::lsc_data_size::default_size, WB, WB>((float *)(o + QK + i * 512 + 256), simd<float, 64>(qk.template select<64, 1>(i * 128 + 64)));
        }
    }
};

template<typename T, int N> ESIMD_INLINE simd<T, N> get(const uint8_t *p) {
    simd<uint64_t, N * sizeof(T) / 8> v = x::lsc_block_load<uint64_t, N * sizeof(T) / 8, x::lsc_data_size::default_size, C, C>((const uint64_t *)p);
    return v.template bit_cast_view<T>();
}

struct ik_gdn48_scan {
    float *state; const float *packed; const uint8_t *pre; float *out; uint32_t rows;
    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        const uint32_t g = it.get_group(2), lid = it.get_local_id(2), kh = g / 2, i0 = g % 2 * GROUP + lid;
        const uint32_t vh = kh + i0 / 16 * 16, col = vh * 128 + i0 % 16 * 8, chunks = (rows + 15) / 16;
        float *st = state + (size_t)vh * 16384 + i0 % 16 * 8;
        const simd<uint32_t, 16> t = lanes(1);
        simd<float, 1024> s; // [8 Teile][8 Spalten][16 Schlüsselzeilen]
#pragma unroll
        for (int i = 0; i < 8; ++i) s.template select<128, 1>(i * 128) = rows16<8>(st + i * 16 * 128, t * 512u);
        for (uint32_t c = 0; c < chunks; ++c) {
            const uint8_t *b = pre + ((size_t)c * 16 + kh) * PRE;
            const float *p = packed + (size_t)c * 16 * ROW;
            const uint32_t n = rows - c * 16 < 16 ? rows - c * 16 : 16;
            if (c + 2 < chunks) {
                const uint8_t *nb = b + 2 * 16 * PRE;
                x::lsc_prefetch<uint64_t, 64, x::lsc_data_size::default_size, C, C>((const uint64_t *)(nb + lid * 512));
                if (lid < 4) x::lsc_prefetch<uint64_t, 64, x::lsc_data_size::default_size, C, C>((const uint64_t *)(nb + (lid + GROUP) * 512));
                x::lsc_prefetch<float, 1, x::lsc_data_size::u32, C, C, 16>(p + 32 * ROW + V0 + col, simd<uint32_t, 16>(t * (ROW * 4)));
            }
            const simd_mask<16> on = t < n;
            simd<uint32_t, 16> at = 0u; at.merge(t * (ROW * 4), on);
            simd<float, 128> v = rows16<8>(p + V0 + col, at); // [8 Spalten][16 Zeilen]
            simd<float, 16> beta = 0.f, e = 1.f;
            beta.merge(rows16<1>(p + B0 + vh, at), on);
            e.merge(rows16<1>(p + B0 + 48 + vh, at), on);
            simd<float, 256> kk, qk;
            kk.template select<128, 1>(0) = get<float, 128>(b + KK);
            kk.template select<128, 1>(128) = get<float, 128>(b + KK + 512);
            qk.template select<128, 1>(0) = get<float, 128>(b + QK);
            qk.template select<128, 1>(128) = get<float, 128>(b + QK + 512);
            // K S und Q S mit dem Zustand vor dem Block
            simd<float, 128> xs = 0.f, o = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                simd<half_t, 256> k = get<half_t, 256>(b + i * 512), q = get<half_t, 256>(b + 4096 + i * 512);
                simd<half_t, 128> a = convert<half_t>(simd<float, 128>(s.template select<128, 1>(i * 128)));
                xs = xmx::dpas<8, 8, float, float, half_t, half_t>(xs, k, a);
                o = xmx::dpas<8, 8, float, float, half_t, half_t>(o, q, a);
            }
            simd<float, 16> pr; // Produkt der Abklingwerte bis zur Zeile
            float m = 1.f;
#pragma unroll
            for (int r = 0; r < 16; ++r) { m *= float(e[r]); pr[r] = m; }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                v.template select<16, 1>(j * 16) -= xs.template select<16, 1>(j * 16) * pr;
                o.template select<16, 1>(j * 16) *= pr;
            }
            // dec[j][r] = Abklingen von Zeile j bis r, für r < j null
            simd<float, 256> dec;
            simd<float, 16> cur = 0.f, suf;
#pragma unroll
            for (int j = 15; j >= 0; --j) {
                if (j < 15) cur *= float(e[j + 1]);
                cur[j] = 1.f;
                dec.template select<16, 1>(j * 16) = cur;
                suf[j] = float(cur[15]);
            }
            // d_j = beta_j (v_j - k_j S_j), Zeile für Zeile; jede wirkt auf die späteren und auf die Ausgaben ab j.
            simd<float, 128> d;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float bj = beta[j];
                simd<float, 8> dj = v.template select<8, 16>(j) * bj;
                d.template select<8, 16>(j) = dj;
                simd<float, 16> w = dec.template select<16, 1>(j * 16), wk = w * kk.template select<16, 1>(j * 16), wq = w * qk.template select<16, 1>(j * 16);
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const float f = dj[l];
                    if (j < 15) v.template select<16, 1>(l * 16) -= wk * f;
                    o.template select<16, 1>(l * 16) += wq * f;
                }
            }
            o *= 0x1.6a09e6p-4f;
            x::lsc_scatter<float, 8, x::lsc_data_size::u32, WB, WB, 16, uint32_t>(out + (size_t)c * 16 * 6144 + col, simd<uint32_t, 16>(t * (6144u * 4u)), o, on);
#pragma unroll
            for (int j = 0; j < 8; ++j) d.template select<16, 1>(j * 16) *= suf;
            simd<half_t, 128> a = convert<half_t>(d);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                simd<half_t, 256> k = get<half_t, 256>(b + KT + i * 512);
                simd<float, 128> z = s.template select<128, 1>(i * 128) * m;
                s.template select<128, 1>(i * 128) = xmx::dpas<8, 8, float, float, half_t, half_t>(z, k, a);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) x::lsc_scatter<float, 8, x::lsc_data_size::u32, WB, WB, 16, uint32_t>(st + i * 16 * 128, simd<uint32_t, 16>(t * 512u), simd<float, 128>(s.template select<128, 1>(i * 128)));
    }
};

void ikarus_instantiate_esimd_gdn48(sycl::queue &q) {
    sycl::nd_range<3> r({1, 1, 1}, {1, 1, 1});
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_gdn48_prep>(r, ik_gdn48_prep{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_gdn48_scan>(r, ik_gdn48_scan{}); });
}
