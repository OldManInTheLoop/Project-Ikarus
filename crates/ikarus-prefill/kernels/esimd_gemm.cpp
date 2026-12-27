// FP16-Produkte des Prefills von Flash-Next über XMX (Vorlage: XeStrata, kernels/xe/xmx_gemm.cpp: 32 x 64 Ausgaben je
// Thread mit 16 Akkumulatoren, Ausgabe über 2D-Blöcke). Eingaben in den Formaten aus xmx.cl:
//   a [Zeilen/8][k/16][8][16] FP16, b [n/16][k/16] im VNNI-Format (8 x 16 Paare). Summen in FP32, je 16 K-Werte ein Schritt,
//   also bitgleich zu prefill_gemm_f16_*.
#include "esimd_iq.hpp"
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace x = sycl::ext::intel::experimental::esimd;
using half_t = sycl::half;
constexpr auto C = x::cache_hint::cached;
constexpr auto U = x::cache_hint::uncached;
constexpr auto WB = x::cache_hint::write_back;

template<int BYTES> ESIMD_INLINE simd<half_t, BYTES / 2> loadh(const half_t *p) {
    simd<uint64_t, BYTES / 8> v = x::lsc_block_load<uint64_t, BYTES / 8, x::lsc_data_size::default_size, C, C>((const uint64_t *)p);
    return v.template bit_cast_view<half_t>();
}

// 32 Zeilen und 64 Spalten je Thread. Die Eingaben des nächsten Schritts laden schon, während gerechnet wird. Kacheln hinter dem
// Rand laden die letzte gültige; ihre Ausgabe verwirft der 2D-Schreibzugriff.
ESIMD_INLINE void gemm(const half_t *a, const half_t *b, float *out, uint32_t rows, uint32_t k, uint32_t n, uint32_t m, uint32_t c) {
    const uint32_t mt = m * 4, nt = c * 4, kt = k / 16, mts = (rows + 7) / 8, nts = (n + 15) / 16;
    if (mt >= mts || nt >= nts) return;
    const half_t *pa[4], *pb[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        pa[i] = a + (size_t)(mt + i < mts ? mt + i : mts - 1) * kt * 128;
        pb[i] = b + (size_t)(nt + i < nts ? nt + i : nts - 1) * kt * 256;
    }
    simd<float, 16 * 128> acc = 0.f;
    simd<half_t, 2 * 4 * 128> av;
    simd<half_t, 4 * 256> bv;
#pragma unroll
    for (int i = 0; i < 4; ++i) { av.template select<128, 1>(i * 128) = loadh<256>(pa[i]); bv.template select<256, 1>(i * 256) = loadh<512>(pb[i]); }
    // Ein Schritt mit dem Puffer H, danach stehen im anderen die Zeilen des nächsten.
    auto step = [&]<int H>(uint32_t s) SYCL_ESIMD_FUNCTION {
        const uint32_t next = s + 1 < kt ? s + 1 : s;
#pragma unroll
        for (int i = 0; i < 4; ++i) av.template select<128, 1>((1 - H) * 512 + i * 128) = loadh<256>(pa[i] + (size_t)next * 128);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            simd<half_t, 256> w = bv.template select<256, 1>(j * 256);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                simd<float, 128> t = acc.template select<128, 1>((i * 4 + j) * 128);
                simd<half_t, 128> v = av.template select<128, 1>(H * 512 + i * 128);
                acc.template select<128, 1>((i * 4 + j) * 128) = xmx::dpas<8, 8, float, float, half_t, half_t>(t, w, v);
            }
            bv.template select<256, 1>(j * 256) = loadh<512>(pb[j] + (size_t)next * 256);
        }
    };
    uint32_t s = 0;
    for (; s + 2 <= kt; s += 2) { step.template operator()<0>(s); step.template operator()<1>(s + 1); }
    if (s < kt) step.template operator()<0>(s);
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) if (mt + i < mts && nt + j < nts) {
            simd<float, 128> t = acc.template select<128, 1>((i * 4 + j) * 128);
            x::lsc_store_2d<float, 16, 8, WB, WB>(out, n * 4 - 1, rows - 1, n * 4 - 1, (nt + j) * 16, (mt + i) * 8, t);
        }
}

// hc_up und Mix in einem: g = up · lo, x[r][i] = 0,25 · Σ_s xn[r][s][i] · σ(g[r][s][i]); xn hat `ik_hc48` schon normiert.
// Ein Thread rechnet 32 Zeilen und 16 Spalten in allen vier Strömen, g verlässt die Register nicht. Ausgaben, wo der Zeiger
// nicht 0 ist: `out` FP32, `xa` FP16 in Kacheln wie die Eingabe a von `gemm`, `xr` FP16 zeilenweise für `esimd_tiles.cpp`.
ESIMD_INLINE void up_mix(const half_t *a, const half_t *b, const half_t *xn, float *out, uint32_t rows, uint32_t rank, uint32_t h, half_t *xa, half_t *xr, uint32_t col, uint32_t m) {
    const uint32_t mt = m * 4, kt = rank / 16, mts = (rows + 7) / 8, nts = h / 16;
    if (mt >= mts || col >= nts) return;
    simd<float, 16 * 128> acc = 0.f;
    simd<half_t, 4 * 128> av = half_t(0);
    simd<half_t, 4 * 256> bv;
    for (uint32_t s = 0; s < kt; ++s) {
#pragma unroll
        for (int i = 0; i < 4; ++i) if (mt + i < mts) av.template select<128, 1>(i * 128) = loadh<256>(a + ((size_t)(mt + i) * kt + s) * 128);
#pragma unroll
        for (int j = 0; j < 4; ++j) bv.template select<256, 1>(j * 256) = loadh<512>(b + ((size_t)(j * nts + col) * kt + s) * 256);
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                simd<float, 128> t = acc.template select<128, 1>((j * 4 + i) * 128);
                simd<half_t, 256> w = bv.template select<256, 1>(j * 256);
                simd<half_t, 128> v = av.template select<128, 1>(i * 128);
                acc.template select<128, 1>((j * 4 + i) * 128) = xmx::dpas<8, 8, float, float, half_t, half_t>(t, w, v);
            }
    }
    simd<float, 512> sum = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
        for (int i = 0; i < 4; ++i) if (mt + i < mts) {
            simd<float, 128> v = convert<float>(loadh<256>(xn + (((size_t)(mt + i) * 4 + s) * nts + col) * 128));
            simd<float, 128> g = acc.template select<128, 1>((s * 4 + i) * 128);
            sum.template select<128, 1>(i * 128) += v * sycl::ext::intel::esimd::inv(sycl::ext::intel::esimd::exp(-g) + 1.f);
        }
    sum *= 0.25f;
#pragma unroll
    for (int i = 0; i < 4; ++i) if (mt + i < mts) {
        simd<float, 128> t = sum.template select<128, 1>(i * 128);
        if (out) x::lsc_store_2d<float, 16, 8, WB, WB>(out, h * 4 - 1, rows - 1, h * 4 - 1, col * 16, (mt + i) * 8, t);
        simd<half_t, 128> f = convert<half_t>(t);
        if (xa) block_store<uint64_t, 32>((uint64_t *)(xa + ((size_t)(mt + i) * nts + col) * 128), f.template bit_cast_view<uint64_t>().read());
        if (xr) x::lsc_store_2d<half_t, 16, 8, WB, WB>(xr, h * 2 - 1, rows - 1, h * 2 - 1, col * 16, (mt + i) * 8, f);
    }
}

// x läuft über Spalten-, y über Zeilenkacheln, mit `swap` umgekehrt. z zählt Blöcke von `block` Kacheln in x: Deren Eingabe
// bleibt im L2, während y durchläuft.
struct ik_fg_mm {
    const half_t *a, *b; float *out; uint32_t rows, k, n, swap, block;
    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        const uint32_t p = it.get_global_id(2) + it.get_global_id(0) * block, q = it.get_global_id(1);
        gemm(a, b, out, rows, k, n, swap ? p : q, swap ? q : p); } };
struct ik_fg_up_mix {
    const half_t *lo, *up, *xn; float *out; uint32_t rows, rank, h; half_t *xa, *xr;
    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL { up_mix(lo, up, xn, out, rows, rank, h, xa, xr, it.get_global_id(2), it.get_global_id(1)); } };
void ikarus_instantiate_esimd_gemm(sycl::queue &q) {
    sycl::nd_range<3> r({1, 1, 1}, {1, 1, 1});
#define GO(T) q.submit([&](sycl::handler &h) { h.parallel_for<T>(r, T{}); });
    GO(ik_fg_mm) GO(ik_fg_up_mix)
}
