// Nachbildung der wenigen ESIMD-Befehle aus `tile` in esimd_nano.cpp für die CPU, ein Faden je Gruppe. Nur zum Prüfen der Rechnung.
#pragma once
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, #c); abort(); } } while (0)
#define ESIMD_INLINE inline
namespace sycl { using half = _Float16;
template <int> struct nd_item { unsigned thread, group; unsigned get_local_range(int) const { return 1; } unsigned get_local_id(int) const { return 0; } unsigned get_group(int) const { return group; } unsigned get_global_id(int) const { return thread; } }; }
template <typename T, int N> struct simd;
template <typename T, int N, int S> struct view {
    char *p;
    T at(int i) const { T v; memcpy(&v, p + (size_t)i * S * sizeof(T), sizeof(T)); return v; }
    void to(int i, T v) { memcpy(p + (size_t)i * S * sizeof(T), &v, sizeof(T)); }
    view &operator=(const simd<T, N> &v) { for (int i = 0; i < N; ++i) to(i, v.d[i]); return *this; }
    view &operator=(const view &o) { return *this = simd<T, N>(o); }
};
// Nur für den Zweig von up, den diese Prüfung nicht rechnet.
template <typename U, int H, int W> struct Flat { template <int, int, int, int> simd<U, 256> select(int, int) { abort(); } };
template <typename T, int N> struct simd {
    T d[N];
    simd() { memset(d, 0xa5, sizeof d); } // Unbeschriebenes fällt auf
    simd(T v) { for (T &x : d) x = v; }
    template <typename U> simd(const simd<U, N> &o) { for (int i = 0; i < N; ++i) d[i] = T(o.d[i]); }
    template <int S> simd(const view<T, N, S> &o) { for (int i = 0; i < N; ++i) d[i] = o.at(i); }
    template <int M, int S> view<T, M, S> select(int o) { CHECK(o >= 0 && o + (M - 1) * S < N); return {(char *)(d + o)}; }
    template <typename U> view<U, int(N * sizeof(T) / sizeof(U)), 1> bit_cast_view() { return {(char *)d}; }
    template <typename U, int H, int W> Flat<U, H, W> bit_cast_view() { return {}; }
    T operator[](int i) const { return d[i]; }
    simd<int, N> operator<(T v) const { simd<int, N> r; for (int i = 0; i < N; ++i) r.d[i] = d[i] < v; return r; }
    void merge(T v, simd<int, N> m) { for (int i = 0; i < N; ++i) if (m.d[i]) d[i] = v; }
};
#define OP(o) \
    template <typename T, typename U, int N> auto operator o(const simd<T, N> &a, const simd<U, N> &b) { simd<decltype(T() o U()), N> r; for (int i = 0; i < N; ++i) r.d[i] = a.d[i] o b.d[i]; return r; } \
    template <typename T, typename U, int N> requires(std::is_arithmetic_v<U>) auto operator o(const simd<T, N> &a, U b) { simd<decltype(T() o U()), N> r; for (int i = 0; i < N; ++i) r.d[i] = a.d[i] o b; return r; } \
    template <typename T, int N> auto operator o(float b, const simd<T, N> &a) { simd<float, N> r; for (int i = 0; i < N; ++i) if constexpr (std::is_same_v<T, float>) r.d[i] = b o a.d[i]; return r; }
#define OPI(o) template <typename T, typename U, int N> auto operator o(const simd<T, N> &a, U b) { simd<decltype(T() o U()), N> r; for (int i = 0; i < N; ++i) r.d[i] = a.d[i] o b; return r; }
template <typename T, int M, int S, int N> auto operator*(const view<T, M, S> &a, const simd<T, N> &b) { return simd<T, M>(a) * b; }
OP(+) OP(-) OP(*) OPI(<<) OPI(>>) OPI(&)
template <typename U, typename T, int N> simd<U, N> convert(const simd<T, N> &a) { return simd<U, N>(a); }
inline uint8_t slm[128 << 10];
inline void barrier() {}
template <int N> void slm_init() { memset(slm, 0xa5, sizeof slm); }
template <int N> struct Align {}; template <int N> constexpr Align<N> alignment{};
template <typename T> struct properties { properties(T) {} };
template <typename T, int N, typename P> simd<T, N> block_load(const T *p, P) { simd<T, N> r; memcpy(r.d, p, sizeof r.d); return r; }
namespace sycl::ext::intel::esimd {
template <typename T, int N> simd<T, N> max(simd<T, N> a, simd<T, N> b) { for (int i = 0; i < N; ++i) if (b.d[i] > a.d[i]) a.d[i] = b.d[i]; return a; }
template <int N> simd<float, N> inv(simd<float, N> a) { for (float &x : a.d) x = 1 / x; return a; }
template <int N> simd<float, N> exp(simd<float, N> a) { for (float &x : a.d) x = std::exp(x); return a; }
namespace xmx {
template <int, int M, typename T, typename CT, typename BT, typename AT> simd<float, 128> dpas(simd<float, 128> c, simd<BT, 256> b, simd<AT, 128> a) {
    for (int m = 0; m < M; ++m) for (int n = 0; n < 16; ++n) for (int k = 0; k < 16; ++k) c.d[m * 16 + n] = std::fma(float(a.d[m * 16 + k]), float(b.d[k / 2 * 32 + n * 2 + k % 2]), c.d[m * 16 + n]);
    return c;
} } }
namespace sycl::ext::intel::experimental::esimd {
enum class cache_hint { cached, write_back }; enum class lsc_data_size { default_size };
inline const uint8_t *lo, *hi; // erlaubter Bereich für Gewichte
template <typename T, int N, lsc_data_size, cache_hint, cache_hint> simd<T, N> lsc_block_load(const T *p) { CHECK((uintptr_t)p % 8 == 0); simd<T, N> r; memcpy(r.d, p, sizeof r.d); return r; }
template <typename T, int N, lsc_data_size, cache_hint, cache_hint> void lsc_block_store(T *p, simd<T, N> v) { memcpy(p, v.d, sizeof v.d); }
template <typename T, int N> void lsc_slm_block_store(uint32_t o, simd<T, N> v) { CHECK(o % 8 == 0 && o + sizeof v.d <= sizeof slm); memcpy(slm + o, v.d, sizeof v.d); }
template <typename T, int N> simd<T, N> lsc_slm_block_load(uint32_t o) { simd<T, N> r; CHECK(o % 8 == 0 && o + sizeof r.d <= sizeof slm); memcpy(r.d, slm + o, sizeof r.d); return r; }
// Regeln der Karte: Beginn auf 64 Bytes, Breite und Zeilenabstand mindestens 64 Bytes, höchstens 64 Bytes je Zeile und 32 Zeilen.
template <typename T, int W, int H, int, bool TURN, bool, cache_hint, cache_hint> simd<T, W * H> lsc_load_2d(const T *p, unsigned w, unsigned h, unsigned pitch, unsigned x, unsigned y) {
    CHECK((uintptr_t)p % 64 == 0 && w >= 63 && pitch >= w && (pitch + 1) % 16 == 0 && W * sizeof(T) <= 64 && H <= 32);
    CHECK((x + W) * sizeof(T) <= w + 1 && y + H <= h + 1);
    simd<T, W * H> r;
    for (int j = 0; j < H; ++j) for (int i = 0; i < W; ++i) { const uint8_t *q = (const uint8_t *)p + (y + j) * size_t(pitch + 1) + (x + i) * sizeof(T); CHECK(q >= lo && q + sizeof(T) <= hi); memcpy(&r.d[TURN ? i * H + j : j * W + i], q, sizeof(T)); }
    return r;
} }
