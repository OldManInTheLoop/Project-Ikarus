// Nachbildung der LSC- und DPAS-Befehle, die esimd_vnni.hpp und esimd_direct.cpp brauchen; der Rest kommt aus dense_rows_cpu/sycl.
#pragma once
#include <sycl/ext/intel/esimd.hpp>
#define SYCL_ESIMD_FUNCTION
#define SYCL_ESIMD_KERNEL
namespace sycl::ext::oneapi { struct bfloat16 { uint16_t b; operator float() const { return std::bit_cast<float>(uint32_t(b) << 16); } }; }
namespace sycl::ext::intel::esimd {
template <class T, int N, int S, class U> void operator^=(const view<T, N, S> &a, const U &b) { simd<T, N> s(b); for (int i = 0; i < N; ++i) a[i] ^= s[i]; }
template <class T, int N, class U> void operator^=(view<T, N, 1> &&a, const U &b) { simd<T, N> s(b); for (int i = 0; i < N; ++i) a[i] ^= s[i]; }
template <class T, int N> simd<T, N> min(const simd<T, N> &a, const simd<T, N> &b) { simd<T, N> r; for (int i = 0; i < N; ++i) r[i] = a[i] < b[i] ? a[i] : b[i]; return r; }
template <class T, int N> simd<T, N> max(const simd<T, N> &a, const simd<T, N> &b) { simd<T, N> r; for (int i = 0; i < N; ++i) r[i] = a[i] > b[i] ? a[i] : b[i]; return r; }
template <class T> T min(T a, T b) { return a < b ? a : b; }
template <class T, int N> T hmax(const simd<T, N> &a) { T m = a[0]; for (int i = 1; i < N; ++i) m = a[i] > m ? a[i] : m; return m; }
namespace xmx {
// M Zeilen, 16 Spalten, 16 K-Werte. Summe Paar für Paar; nur der Vergleich gegen dieselbe Folge zählt.
template <int, int M, class R, class A, class B, class V> simd<float, M * 16> dpas(const simd<float, M * 16> &t, const simd<half, 256> &w, const simd<half, M * 16> &v) {
    simd<float, M * 16> r = t;
    for (int m = 0; m < M; ++m) for (int c = 0; c < 16; ++c) for (int k = 0; k < 16; ++k) r[m * 16 + c] = std::fma(float(v[m * 16 + k]), float(w[k / 2 * 32 + c * 2 + k % 2]), r[m * 16 + c]);
    return r;
}
}
}
namespace sycl::ext::intel::experimental::esimd {
namespace es = sycl::ext::intel::esimd;
enum class cache_hint { cached, uncached, write_back }; enum class lsc_data_size { default_size, u16u32, u32, u64 };
template <class T, int N, lsc_data_size, cache_hint, cache_hint> es::simd<T, N> lsc_block_load(const T *p) { es::simd<T, N> r; memcpy(r.v, p, sizeof r.v); return r; }
template <class T, int E, lsc_data_size DS, cache_hint, cache_hint, int L, class O> es::simd<T, E * L> lsc_gather(const T *p, const es::simd<O, L> &at) {
    es::simd<T, E * L> r;
    if constexpr (DS == lsc_data_size::u16u32) {
        for (int e = 0; e < E; ++e) for (int l = 0; l < L; ++l) { if (at[l] % 2) __builtin_trap(); uint16_t u = 0; memcpy(&u, (const char *)p + at[l] + e * 2, 2); r.v[e * L + l] = T(u); }
        return r;
    }
    for (int e = 0; e < E; ++e) for (int l = 0; l < L; ++l) { if (at[l] % sizeof(T)) __builtin_trap(); memcpy(&r.v[e * L + l], (const char *)p + at[l] + e * sizeof(T), sizeof(T)); }
    return r;
}
template <class T, int N> es::simd<T, N> lsc_slm_block_load(uint32_t o) { return es::slm_block_load<T, N>(o); }
template <class T, int N> void lsc_slm_block_store(uint32_t o, const es::simd<T, N> &v) { es::slm_block_store<T, N>(o, v); }
template <class T, int, lsc_data_size, cache_hint, cache_hint, int L> void lsc_prefetch(const T *p, const es::simd<uint32_t, L> &at) { for (int l = 0; l < L; ++l) if (at[l] % 4) __builtin_trap(); }
template <class T, int, lsc_data_size, cache_hint, cache_hint> void lsc_prefetch(const T *) {}
template <class T, int W, int H, cache_hint, cache_hint> void lsc_store_2d(T *p, unsigned w, unsigned h, unsigned pitch, int x, int y, const es::simd<T, W * H> &v) {
    for (int j = 0; j < H; ++j) for (int i = 0; i < W; ++i) if ((x + i) * sizeof(T) <= w && unsigned(y + j) <= h) memcpy((char *)p + (size_t)(y + j) * (pitch + 1) + (x + i) * sizeof(T), &v.v[j * W + i], sizeof(T));
}
}
