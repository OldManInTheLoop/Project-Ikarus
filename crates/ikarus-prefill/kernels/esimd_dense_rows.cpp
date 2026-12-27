// Qwen3.8-Flash-Next: dichte Projektionen für 1 bis 4 Zeilen (Decode und Prüfschritt), FP32, native ESIMD.
//
// Jeder Gewichtsblock wird einmal geladen und zu FP32 entpackt und dann auf alle Zeilen angewendet (Vorbild XeStrata,
// `load` und `apply` in iq_kernels.cpp). Eine Zeile rechnet allein bitgleich wie neben anderen: gleiche Folge derselben
// Operationen, darum -fp-model=precise. Rechenweg der Formate wie ikarus_decode::reference.
// Lesezugriffe reichen bis 128 Bytes hinter den Tensor.
#include "esimd_dense.hpp"

constexpr int H = 2560, EXPERTS = 512, TOP = 10;
template <int N> ESIMD_INLINE simd<float, N> fetch(const float *p) {
    simd<float, N> v;
    #pragma unroll
    for (int i = 0; i < N; i += 64) v.template select<64, 1>(i) = block_load<float, 64>(p + i, properties{alignment<4>});
    return v;
}
// Router wie ik_router_top8 (glue.cl), Startgitter (2, R): Thread 0 wählt die Top 10 (Gleichstand: kleinere ID zuerst) und
// rechnet ihr Softmax, Thread 1 das Gewicht des Shared Expert.
ESIMD_INLINE void route(sycl::nd_item<2> it, const float *logits, const float *x, const float *wsh, uint32_t *ids, float *top, float *shared) {
    const uint32_t r = it.get_group(0);
    if (it.get_group(1)) {
        simd<float, 64> d = 0;
        for (int i = 0; i < H; i += 512) {
            const simd<float, 512> a = fetch<512>(x + (uint64_t)r * H + i), b = fetch<512>(wsh + i);
            simd<float, 512> p = a * b;
            #pragma unroll
            for (int j = 0; j < 512; j += 64) d += p.select<64, 1>(j);
        }
        const float v = reduce<float>(d, std::plus<>());
        simd<float, 1> y = 1.0f / (1.0f + exp(simd<float, 1>(-v)));
        block_store<float, 1>(shared + r, y);
        return;
    }
    simd<float, EXPERTS> v = fetch<EXPERTS>(logits + (uint64_t)r * EXPERTS);
    simd<uint32_t, TOP> id = ~0u;
    simd<float, TOP> val = -__builtin_inff();
    for (int k = 0; k < TOP; ++k) {
        simd<float, 64> m = v.select<64, 1>(0);
        #pragma unroll
        for (int j = 64; j < EXPERTS; j += 64) m = max(m, simd<float, 64>(v.select<64, 1>(j)));
        const float best = hmax<float>(m);
        for (int j = 0; j < EXPERTS; j += 32) {
            const uint32_t hit = pack_mask(v.select<32, 1>(j) == best);
            if (!hit) continue;
            id[k] = j + fbl(hit);
            break;
        }
        val[k] = best;
        if (id[k] < EXPERTS) v[id[k]] = -__builtin_inff();
    }
    simd<float, TOP> e = exp(simd<float, TOP>(val - float(val[0])));
    e = e / reduce<float>(e, std::plus<>());
    ids += r * TOP; top += r * TOP;
    block_store<uint32_t, 8>(ids, id.select<8, 1>(0), properties{alignment<4>});
    block_store<uint32_t, 2>(ids + 8, id.select<2, 1>(8), properties{alignment<4>});
    block_store<float, 8>(top, e.select<8, 1>(0), properties{alignment<4>});
    block_store<float, 2>(top + 8, e.select<2, 1>(8), properties{alignment<4>});
}
// Bei T = 1 rechnet nur die Grenzprüfung mit n, ohne sie fiele das Argument weg.
// Die Tabelle steht zuletzt: Ungenutzte Argumente lässt der Compiler weg, `set` in row_dense.rs übergeht sie.
#define D(F, T, R) struct ik_dr_##F##_t##T##_r##R { const uint8_t *w; const float *x; float *out; uint32_t n, k; const uint8_t *tab; \
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { dense<F, T, R>(it, w, x, out, tab, n, k); } };
#define B(T, R) struct ik_dr_BF16_t##T##_r##R { const uint16_t *w; const float *x; float *out; uint32_t n, k; \
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { dense_bf16<T, R>(it, w, x, out, n, k); } };
#define W(T) struct ik_dr_wide_t##T { const uint16_t *w; const float *x; float *out; uint32_t n, k; \
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { wide_bf16<T>(it, w, x, out, n, k); } };
#define S(T) struct ik_dr_Q2_t##T { const uint8_t *w; const float *x; float *out; uint32_t n; \
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { shared_down<true, T>(it, w, x, out, n); } }; \
    struct ik_dr_NL4_t##T { const uint8_t *w; const float *x; float *out; uint32_t n; \
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { shared_down<false, T>(it, w, x, out, n); } };
struct ik_dr_route { const float *logits, *x, *wsh; uint32_t *ids; float *top, *shared;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL { route(it, logits, x, wsh, ids, top, shared); } };
#define EACH_T(M, ...) M(__VA_ARGS__, 1, 1) M(__VA_ARGS__, 2, 1) M(__VA_ARGS__, 3, 1) M(__VA_ARGS__, 4, 1)
EACH_T(D, Q6K) EACH_T(D, Q5K) EACH_T(D, Q4K) EACH_T(D, XS4) EACH_T(D, S3)
B(1, 1) B(2, 1) B(3, 1) B(4, 1) B(1, 4) B(2, 4) B(3, 4) B(4, 4)
W(1) W(2) W(3) W(4)
S(1) S(2) S(3) S(4)

void ikarus_instantiate_esimd_dense_rows(sycl::queue &q) {
    sycl::nd_range<1> r(1, 1);
#define GO(T) q.submit([&](sycl::handler &h) { h.parallel_for<T>(r, T{}); });
#define GD(F, T, R) GO(ik_dr_##F##_t##T##_r##R)
#define GB(T, R) GO(ik_dr_BF16_t##T##_r##R)
#define GT(T) GO(ik_dr_wide_t##T) GO(ik_dr_Q2_t##T) GO(ik_dr_NL4_t##T)
    EACH_T(GD, Q6K) EACH_T(GD, Q5K) EACH_T(GD, Q4K) EACH_T(GD, XS4) EACH_T(GD, S3)
    GB(1, 1) GB(2, 1) GB(3, 1) GB(4, 1) GB(1, 4) GB(2, 4) GB(3, 4) GB(4, 4)
    GT(1) GT(2) GT(3) GT(4)
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_dr_route>(sycl::nd_range<2>({1, 1}, {1, 1}), ik_dr_route{}); });
}
