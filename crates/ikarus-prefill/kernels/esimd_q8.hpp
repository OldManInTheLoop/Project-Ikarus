// Q8_0 für 1 bis 8 Zeilen im Decode von Qwen4: HC up und Shared Expert (gate/up, down).
// Rechnung wie decode_q8_0_hc_up_mix, decode_q8_0_gu_swiglu_ks und decode_q8_0_gemv (decode_ops.cl).
// Gewichte einmal laden, dann auf alle Zeilen anwenden. Eine Zeile rechnet allein bitgleich wie neben anderen.
// 256 Gewichte sind 272 Bytes ab einer durch 4 teilbaren Adresse. Kein Zugriff liest hinter die Matrix.
#pragma once
#include "esimd_dense.hpp"

constexpr int Q8 = 272;
ESIMD_INLINE void q8_fetch(const uint8_t *p) {
    prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(p), properties{alignment<4>, cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>});
}
ESIMD_INLINE void q8_unpack(const uint8_t *p, simd<float, 256> &w) {
    simd<uint8_t, Q8> raw;
    raw.template select<256, 1>(0) = load<64>(p);
    raw.template select<16, 1>(256) = load<4>(p + 256);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float d = simd<float, 1>(simd<sycl::half, 1>(raw.template select<2, 1>(i * 34).template bit_cast_view<sycl::half>()))[0];
        simd<uint8_t, 32> c = raw.template select<32, 1>(i * 34 + 2);
        simd<int8_t, 32> q = c.template bit_cast_view<int8_t>();
        w.template select<32, 1>(i * 32) = convert<float>(q) * d;
    }
}
template <int T> ESIMD_INLINE void q8_rows(const float *x, uint32_t k, simd<float, 256> (&a)[T]) {
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        a[t].template select<128, 1>(0) = block_load<float, 128>(x + (uint64_t)t * k, properties{alignment<4>});
        a[t].template select<128, 1>(128) = block_load<float, 128>(x + (uint64_t)t * k + 128, properties{alignment<4>});
    }
}
template <int T> ESIMD_INLINE void q8_add(simd<float, 256> &w, simd<float, 256> (&a)[T], simd<float, 32> *acc) {
    #pragma unroll
    for (int t = 0; t < T; ++t)
        #pragma unroll
        for (int c = 0; c < 8; ++c) acc[t] += w.template select<32, 1>(c * 32) * a[t].template select<32, 1>(c * 32);
}
// Summen [T][R] über die Eingaben from bis to (durch 256 teilbar), Matrixzeilen `row` Bytes auseinander.
template <int T, int R> ESIMD_INLINE simd<float, T * R> q8_sum(const uint8_t *w0, int64_t row, const float *x, uint32_t k, uint32_t from, uint32_t to) {
    simd<float, 32> acc[R][T];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0;
    for (uint32_t b = from / 256 + 1; b < to / 256; ++b)
        #pragma unroll
        for (int r = 0; r < R; ++r) q8_fetch(w0 + r * row + b * Q8);
    for (uint32_t b = from / 256; b < to / 256; ++b) {
        simd<float, 256> a[T], w;
        q8_rows<T>(x + b * 256, k, a);
        #pragma unroll
        for (int r = 0; r < R; ++r) { q8_unpack(w0 + r * row + b * Q8, w); q8_add<T>(w, a, acc[r]); }
    }
    simd<float, T * R> y;
    #pragma unroll
    for (int t = 0; t < T; ++t)
        #pragma unroll
        for (int r = 0; r < R; ++r) y[t * R + r] = reduce<float>(acc[r][t], std::plus<>());
    return y;
}
constexpr int q8_pad(int n) { return n <= 4 ? 4 : n <= 8 ? 8 : n <= 16 ? 16 : 32; }
// S Threads einer Gruppe summieren Teile von k, der erste addiert sie. Liefert nur in Thread 0 die Summe.
template <int N, int S> ESIMD_INLINE void q8_join(uint32_t me, simd<float, N> &y) {
    constexpr int P = q8_pad(N);
    simd<float, P> v = 0;
    v.template select<N, 1>(0) = y;
    slm_block_store<float, P>(me * P * 4, v);
    barrier();
    if (me) return;
    #pragma unroll
    for (int j = 1; j < S; ++j) { v = slm_block_load<float, P>(j * P * 4); y += v.template select<N, 1>(0); }
}
template <int N> ESIMD_INLINE simd<float, N> q8_silu(simd<float, N> u) { return u * (1.0f / (1.0f + exp(simd<float, N>(-u)))); }

// HC up mit Mischen: x [T][2048] = 1/4 Σ über s von xn[s] · σ(W_up[s] · lo). C Spalten je Thread, Startgitter 2048 / C.
template <int T, int C> ESIMD_INLINE void q8_hc_up(sycl::nd_item<1> it, const uint8_t *w, const float *lo, const float *xn, float *out) {
    constexpr uint32_t DIM = 2048;
    const uint32_t c0 = it.get_group(0) * C;
    #pragma unroll
    for (int s = 0; s < 4; ++s)
        #pragma unroll
        for (int o = 0; o < C * Q8; o += 256) q8_fetch(w + (uint64_t)(s * DIM + c0) * Q8 + (o + 256 <= C * Q8 ? o : C * Q8 - 256));
    simd<float, 256> a[T], v;
    q8_rows<T>(lo, 256, a);
    simd<float, C> mix[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) mix[t] = 0;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        simd<float, C> g[T];
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            simd<float, 32> acc[T];
            #pragma unroll
            for (int t = 0; t < T; ++t) acc[t] = 0;
            q8_unpack(w + (uint64_t)(s * DIM + c0 + c) * Q8, v);
            q8_add<T>(v, a, acc);
            #pragma unroll
            for (int t = 0; t < T; ++t) g[t][c] = reduce<float>(acc[t], std::plus<>());
        }
        #pragma unroll
        for (int t = 0; t < T; ++t)
            mix[t] += block_load<float, C>(xn + (uint64_t)t * 4 * DIM + s * DIM + c0, properties{alignment<4>}) * (1.0f / (1.0f + exp(simd<float, C>(-g[t]))));
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) block_store<float, C>(out + (uint64_t)t * DIM + c0, simd<float, C>(mix[t] * 0.25f), properties{alignment<4>});
}
// Shared Expert: silu(gate · x) · (up · x), 512 Ausgaben aus 2048 Eingaben, S Threads je Ausgabe.
template <int T, int S> ESIMD_INLINE void q8_gate_up(sycl::nd_item<1> it, const uint8_t *g, const uint8_t *u, const float *x, float *out) {
    constexpr uint32_t K = 2048, N = 512, ROW = K / 256 * Q8;
    slm_init<S * q8_pad(2 * T) * 4>();
    const uint32_t n = it.get_group(0), me = it.get_local_id(0);
    // Die zweite Matrix als zweite Matrixzeile: Abstand der Zeiger statt Zeilenlänge.
    simd<float, 2 * T> y = q8_sum<T, 2>(g + (uint64_t)n * ROW, int64_t(uint64_t(u)) - int64_t(uint64_t(g)), x, K, me * (K / S), (me + 1) * (K / S));
    q8_join<2 * T, S>(me, y);
    if (me) return;
    const simd<float, T> gate = y.template select<T, T == 1 ? 1 : 2>(0), up = y.template select<T, T == 1 ? 1 : 2>(1);
    const simd<float, T> r = q8_silu<T>(gate) * up;
    dense_store<T, 1>(out + n, N, r);
}
// Shared Expert, down: 2048 Ausgaben aus 512 Eingaben, R je Thread. Startgitter 2048 / R.
template <int T, int R> ESIMD_INLINE void q8_down(sycl::nd_item<1> it, const uint8_t *w, const float *x, float *out) {
    constexpr uint32_t K = 512, N = 2048, ROW = K / 256 * Q8;
    const uint32_t n0 = it.get_group(0) * R;
    dense_store<T, R>(out + n0, N, q8_sum<T, R>(w + (uint64_t)n0 * ROW, ROW, x, K, 0, K));
}
// Aufteilungen auf der B70 gemessen (qwen4_q8_bench, 25.12.2026): Größere Aufträge je Thread waren langsamer. Ein HC down nach
// demselben Muster war bei 2 bis 4 und 8 Zeilen langsamer als decode_q8_0_hc_down_pre_ks und fehlt deshalb.
#define Q8(T) \
    struct ik_q8_hcu_t##T { const uint8_t *w; const float *lo, *xn; float *out; \
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { q8_hc_up<T, 2>(it, w, lo, xn, out); } }; \
    struct ik_q8_gu_t##T { const uint8_t *g, *u; const float *x; float *out; \
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { q8_gate_up<T, 2>(it, g, u, x, out); } }; \
    struct ik_q8_dn_t##T { const uint8_t *w; const float *x; float *out; \
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { q8_down<T, 2>(it, w, x, out); } };
#define Q8_GO(T) GO(ik_q8_hcu_t##T) GO(ik_q8_gu_t##T) GO(ik_q8_dn_t##T)
