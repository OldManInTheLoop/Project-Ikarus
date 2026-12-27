#pragma once
#include <sycl/sycl.hpp>
namespace sycl::ext::intel::esimd {
template <class T, int N> struct simd;
template <class T, int N, int S> struct view {
    T *p;
    using E = T; static constexpr int L = N;
    T &operator[](int i) const { return p[i * S]; }
    template <class U> const view &operator=(const U &u) const { simd<T, N> s(u); for (int i = 0; i < N; ++i) p[i * S] = s.v[i]; return *this; }
    const view &operator=(const view &u) const { return *this = simd<T, N>(u); }
    template <class U> const view &operator+=(const U &u) const { return *this = simd<T, N>(*this) + u; }
    template <class U> const view &operator|=(const U &u) const { return *this = simd<T, N>(*this) | u; }
    template <class U> auto bit_cast_view() const { return simd<T, N>(*this).template bit_cast_view<U>(); }
    template <class M> void merge(const simd<T, N> &a, const M &m) const { for (int i = 0; i < N; ++i) if (m.v[i]) p[i * S] = a.v[i]; }
};
template <class X> struct is_v : std::false_type {};
template <class T, int N> struct is_v<simd<T, N>> : std::true_type {};
template <class T, int N, int S> struct is_v<view<T, N, S>> : std::true_type {};
template <class T, int N> struct simd {
    T v[N]; using E = T; static constexpr int L = N;
    simd() { memset(v, 0x5a, sizeof v); }          // nicht belegt: auffälliger Inhalt
    template <class U> requires std::is_arithmetic_v<U> || std::is_same_v<U, half> simd(U s) { for (auto &x : v) x = T(s); }
    simd(T a, T step) { for (int i = 0; i < N; ++i) { v[i] = a; a = T(a + step); } }
    template <class U> simd(const simd<U, N> &o) { for (int i = 0; i < N; ++i) v[i] = T(o.v[i]); }
    template <class U, int S> simd(const view<U, N, S> &o) { for (int i = 0; i < N; ++i) v[i] = T(o[i]); }
    T &operator[](int i) { return v[i]; } const T &operator[](int i) const { return v[i]; }
    template <int M, int S> view<T, M, S> select(int o) { if (o + (M - 1) * S >= N) __builtin_trap(); return {v + o}; }
    template <int M, int S> view<const T, M, S> select(int o) const { if (o + (M - 1) * S >= N) __builtin_trap(); return {v + o}; }
    template <class U> simd<U, N * int(sizeof(T)) / int(sizeof(U))> bit_cast_view() const { simd<U, N * int(sizeof(T)) / int(sizeof(U))> r; static_assert(sizeof r.v == sizeof v); memcpy(r.v, v, sizeof v); return r; }
    template <int R> simd<T, N * R> replicate() const { simd<T, N * R> r; for (int i = 0; i < N * R; ++i) r.v[i] = v[i % N]; return r; }
    template <int R, int V, int W, int H> simd<T, R * W> replicate_vs_w_hs(int o) const { simd<T, R * W> r; for (int i = 0; i < R; ++i) for (int j = 0; j < W; ++j) r.v[i * W + j] = v[o + i * V + j * H]; return r; }
    template <class M> void merge(const simd &a, const M &m) { for (int i = 0; i < N; ++i) if (m.v[i]) v[i] = a.v[i]; }
    bool any() const { for (auto &x : v) if (x) return true; return false; }
    simd operator-() const { simd r; for (int i = 0; i < N; ++i) r.v[i] = -v[i]; return r; }
    template <class U> simd &operator+=(const U &u) { return *this = simd(*this + u); }
    template <class U> simd &operator*=(const U &u) { return *this = simd(*this * u); }
    template <class U> simd &operator|=(const U &u) { return *this = simd(*this | u); }
};
template <class X> auto at(const X &x, int i) { if constexpr (is_v<X>::value) return std::remove_const_t<typename X::E>(x[i]); else return x; }
template <class A, class B> constexpr int len() { if constexpr (is_v<A>::value) return A::L; else return B::L; }
#define OP(o) template <class A, class B> requires (is_v<A>::value || is_v<B>::value) auto operator o(const A &a, const B &b) { \
    constexpr int N = len<A, B>(); if constexpr (is_v<A>::value && is_v<B>::value) static_assert(A::L == B::L); \
    simd<decltype(at(a, 0) o at(b, 0)), N> r; for (int i = 0; i < N; ++i) r.v[i] = at(a, i) o at(b, i); return r; }
OP(+) OP(-) OP(*) OP(/) OP(&) OP(|) OP(^) OP(>>) OP(<<)
#undef OP
#define CMP(o) template <class A, class B> requires (is_v<A>::value || is_v<B>::value) auto operator o(const A &a, const B &b) { \
    constexpr int N = len<A, B>(); simd<uint16_t, N> r; for (int i = 0; i < N; ++i) r.v[i] = at(a, i) o at(b, i); return r; }
CMP(>=) CMP(!=)
#undef CMP
template <int N> using simd_mask = simd<uint16_t, N>;
template <class U, class T, int N> simd<U, N> convert(const simd<T, N> &s) { return simd<U, N>(s); }
template <class U, class T, int N, int S> simd<U, N> convert(const view<T, N, S> &s) { return simd<U, N>(s); }
template <class T, int N> simd<uint32_t, N> cbit(const simd<T, N> &s) { simd<uint32_t, N> r; for (int i = 0; i < N; ++i) r.v[i] = std::popcount(s.v[i]); return r; }
template <int N> simd<uint16_t, N> unpack_mask(uint32_t m) { simd<uint16_t, N> r; for (int i = 0; i < N; ++i) r.v[i] = m >> i & 1; return r; }
// Wie die Karte paarweise: Hälften addieren.
template <class R, class T, int N, class F> R reduce(const simd<T, N> &s, F) { if constexpr (N == 1) return s.v[0]; else { simd<T, N / 2> h; for (int i = 0; i < N / 2; ++i) h.v[i] = s.v[i] + s.v[i + N / 2]; return reduce<R>(h, F{}); } }
template <int> struct alignment_t {}; template <int A> inline constexpr alignment_t<A> alignment{};
enum class cache_hint { cached }; template <cache_hint> struct ch {}; template <cache_hint C> inline constexpr ch<C> cache_hint_L1{}; template <cache_hint C> inline constexpr ch<C> cache_hint_L2{};
struct properties { template <class... A> properties(A...) {} };
template <class T, int N> simd<T, N> block_load(const T *p, properties = {}) { simd<T, N> r; memcpy(r.v, p, sizeof r.v); return r; }
template <class T, int N> void block_store(T *p, const simd<T, N> &s, properties = {}) { memcpy(p, s.v, sizeof s.v); }
template <class T, int N> void prefetch(const T *, properties = {}) {}
template <class T, int N> simd<T, N> gather(const T *p, const simd<uint32_t, N> &o) { simd<T, N> r; for (int i = 0; i < N; ++i) memcpy(&r.v[i], (const char *)p + o.v[i], sizeof(T)); return r; }
template <int B> void slm_init() {}
template <class T, int N> void slm_block_store(uint32_t o, const simd<T, N> &s) { memcpy(grp->slm.data() + o, s.v, sizeof s.v); }
template <class T, int N> simd<T, N> slm_block_load(uint32_t o) { simd<T, N> r; memcpy(r.v, grp->slm.data() + o, sizeof r.v); return r; }
template <class T, int N> simd<T, N> exp(const simd<T, N> &s) { simd<T, N> r; for (int i = 0; i < N; ++i) r.v[i] = std::exp(s.v[i]); return r; }
inline void barrier() { grp->bar.arrive_and_wait(); }
}
