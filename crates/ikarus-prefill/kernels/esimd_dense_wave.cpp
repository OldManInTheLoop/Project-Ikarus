// Qwen3.8-Flash-Next: große dichte Matrizen (ab 6144 Ausgaben) für 1 bis 4 Zeilen, dieselbe Rechnung wie esimd_dense_rows.cpp.
//
// Mit großem Registersatz hat die Karte 1024 Threads. Hier füllt ein Start sie genau einmal: Jeder Thread rechnet
// n / 1024 Ausgaben nacheinander, je zwei zugleich. Mit einem Thread je vier Ausgaben waren es 2,5 Wellen, die letzte halb
// leer, und vier Ausgaben zugleich lagern Register aus. Prüfstand: examples/dense_rate_bench.rs.
#include "esimd_dense.hpp"

#define V(F, T) struct ik_dp_##F##_t##T { const uint8_t *w; const float *x; float *out; uint32_t n, k; const uint8_t *tab; \
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { pair<F, T>(it, w, x, out, tab, n, k); } }; \
    struct ik_dw_##F##_t##T { const uint8_t *w; const float *x; float *out; uint32_t n, k; const uint8_t *tab; \
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { wave<F, T>(it, w, x, out, tab, n, k); } };
#define EACH_T(M, F) M(F, 1) M(F, 2) M(F, 3) M(F, 4)
#define EACH(M) EACH_T(M, Q6K) EACH_T(M, Q5K) EACH_T(M, Q4K) EACH_T(M, XS4) EACH_T(M, S3)
EACH(V)

void ikarus_instantiate_esimd_dense_wave(sycl::queue &q) {
    sycl::nd_range<1> r(1, 1);
#define GO(F, T) q.submit([&](sycl::handler &h) { h.parallel_for<ik_dw_##F##_t##T>(r, ik_dw_##F##_t##T{}); }); \
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_dp_##F##_t##T>(r, ik_dp_##F##_t##T{}); });
    EACH(GO)
}
