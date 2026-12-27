// Qwen3.8-Flash-Next: dichte Projektionen für 5 bis 8 Zeilen, dieselbe Rechnung wie esimd_dense_rows.cpp und
// esimd_dense_wave.cpp. Bei acht Slots liest ein Start die Gewichte einmal, zwei Starts zu vier Zeilen lesen sie zweimal.
//
// Alles mit großem Registersatz: Die Eingaben von acht Zeilen belegen allein 128 Register (acht mal 256 FP32-Werte).
#include "esimd_dense.hpp"

#define D(F, T) struct ik_de_##F##_t##T { const uint8_t *w; const float *x; float *out; uint32_t n, k; const uint8_t *tab; \
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { dense<F, T, 1>(it, w, x, out, tab, n, k); } }; \
    struct ik_dp_##F##_t##T { const uint8_t *w; const float *x; float *out; uint32_t n, k; const uint8_t *tab; \
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { pair<F, T>(it, w, x, out, tab, n, k); } }; \
    struct ik_dw_##F##_t##T { const uint8_t *w; const float *x; float *out; uint32_t n, k; const uint8_t *tab; \
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { wave<F, T>(it, w, x, out, tab, n, k); } };
#define B(T) struct ik_de_BF16_t##T { const uint16_t *w; const float *x; float *out; uint32_t n, k; \
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { dense_bf16<T, 1>(it, w, x, out, n, k); } }; \
    struct ik_df_BF16_t##T { const uint16_t *w; const float *x; float *out; uint32_t n, k; \
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { dense_bf16<T, 4>(it, w, x, out, n, k); } }; \
    struct ik_de_wide_t##T { const uint16_t *w; const float *x; float *out; uint32_t n, k; \
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { wide_bf16<T>(it, w, x, out, n, k); } }; \
    struct ik_de_Q2_t##T { const uint8_t *w; const float *x; float *out; uint32_t n; \
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { shared_down<true, T>(it, w, x, out, n); } }; \
    struct ik_de_NL4_t##T { const uint8_t *w; const float *x; float *out; uint32_t n; \
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { shared_down<false, T>(it, w, x, out, n); } };
#define EACH_T(M, F) M(F, 5) M(F, 6) M(F, 7) M(F, 8)
#define EACH(M) EACH_T(M, Q6K) EACH_T(M, Q5K) EACH_T(M, Q4K) EACH_T(M, XS4) EACH_T(M, S3)
EACH(D)
B(5) B(6) B(7) B(8)

void ikarus_instantiate_esimd_dense_eight(sycl::queue &q) {
    sycl::nd_range<1> r(1, 1);
#define GO(T) q.submit([&](sycl::handler &h) { h.parallel_for<T>(r, T{}); });
#define GD(F, T) GO(ik_de_##F##_t##T) GO(ik_dp_##F##_t##T) GO(ik_dw_##F##_t##T)
#define GB(T) GO(ik_de_BF16_t##T) GO(ik_df_BF16_t##T) GO(ik_de_wide_t##T) GO(ik_de_Q2_t##T) GO(ik_de_NL4_t##T)
    EACH(GD)
    GB(5) GB(6) GB(7) GB(8)
}
