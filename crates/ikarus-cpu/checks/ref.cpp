// Der Kartenkernel der Experten (ikarus-prefill/kernels/esimd_experts.cpp), auf der CPU nachgebildet, als Vergleich für
// examples/experts_check.rs. Der Maschinencode für bmg-g31 rechnet `mla` als `mad` mit einer Rundung, hier steht dafür fma.
#include <sycl/ext/intel/esimd.hpp>
#include <type_traits>
#include <utility>
namespace sycl::ext::intel::esimd {
template <class T, int N> simd<T, N> min(const simd<T, N> &a, T b) { simd<T, N> r; for (int i = 0; i < N; ++i) r.v[i] = a.v[i] < b ? a.v[i] : b; return r; }
template <class T, int N> simd<T, N> max(const simd<T, N> &a, T b) { simd<T, N> r; for (int i = 0; i < N; ++i) r.v[i] = a.v[i] > b ? a.v[i] : b; return r; }
template <class T, int N> simd<T, N> rnde(const simd<T, N> &a) { simd<T, N> r; for (int i = 0; i < N; ++i) r.v[i] = std::nearbyint(a.v[i]); return r; }
inline uint32_t fbl(uint32_t v) { return std::countr_zero(v); }
template <class T, int N> uint32_t pack_mask(const simd<T, N> &s) { uint32_t m = 0; for (int i = 0; i < N; ++i) m |= uint32_t(s.v[i] != 0) << i; return m; }
template <class T, int N> simd<uint16_t, N> operator==(const simd<T, N> &a, T b) { simd<uint16_t, N> r; for (int i = 0; i < N; ++i) r.v[i] = a.v[i] == b; return r; }
}
#define SYCL_ESIMD_KERNEL
#define MLA
namespace sycl::ext::intel::esimd { template <int N, class B> simd<float, N> mla(simd<float, N> a, B b, simd<float, N> c) { simd<float, N> r; for (int i = 0; i < N; ++i) r.v[i] = std::fma(a.v[i], float(at(b, i)), c.v[i]); return r; } }
namespace sycl {
template <int> struct range { range(std::initializer_list<int>) {} };
template <int D> struct nd_range { nd_range(range<D>, range<D>) {} };
struct handler { template <class T, class R> void parallel_for(R, T) {} };
struct queue { template <class F> void submit(F) {} };
}
#include "esimd_experts.cpp"

template <Fmt F> static void gu(const uint8_t *w, uint32_t ou, const float *x, const uint8_t *tab, float *mid, int g) {
    simd<uint32_t, SHARE> e; for (int t = 0; t < 4; ++t) e[t] = t * TOP;
    for (uint32_t i = 0; i < 640; i += 2) {
        if (g == 1) gate_up_rows<F, 1, 2, 512>(w, 0, ou, x, e, tab, mid, 640, 2560, i);
        else if (g == 2) gate_up_rows<F, 2, 2, 256>(w, 0, ou, x, e, tab, mid, 640, 2560, i);
        else for (uint32_t j = i; j < i + 2; ++j) gate_up_rows<F, 4, 1, 256>(w, 0, ou, x, e, tab, mid, 640, 2560, j);
    }
}
// g: 1, 2 oder 4 Token. mid und out in der Ablage der Karte: Token t liegt bei t * 10 Plätzen.
extern "C" void ref_gate_up(int f, const uint8_t *w, uint32_t ou, const float *x, const uint8_t *tab, float *mid, int g) {
    if (f == 0) gu<XXS2>(w, ou, x, tab, mid, g); else if (f == 1) gu<XS2>(w, ou, x, tab, mid, g); else if (f == 2) gu<S2>(w, ou, x, tab, mid, g);
    else if (f == 3) gu<XXS3>(w, ou, x, tab, mid, g); else gu<S3>(w, ou, x, tab, mid, g);
}
extern "C" void ref_down(int two_bit, const uint8_t *w, const float *mid, float *out, int g) {
    for (int t = 0; t < g; t += 2) for (uint32_t i = 0; i < 2560; i += 16) {
        simd<uint32_t, 2> e(t * TOP, TOP);
        if (g == 1) { if (two_bit) down_rows<true, 1>(w, mid, e, out, 2560, i); else down_rows<false, 1>(w, mid, e, out, 2560, i); }
        else if (two_bit) down_rows<true, 2>(w, mid, e, out, 2560, i); else down_rows<false, 2>(w, mid, e, out, 2560, i);
    }
}
