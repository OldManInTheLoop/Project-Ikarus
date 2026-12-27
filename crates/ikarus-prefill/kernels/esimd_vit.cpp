// Bildkodierer für Xe2: FP16-Eingänge auf XMX, Summen in FP32. Aufbau wie XeStrata core/vision.cpp.
//   qwen3vl_merger (Qwen4, Qwen3.8 Flash Next), Rechenvorschrift nach transformers qwen4_exp. Steuerung: src/vit.rs.
//   -DPIXTRAL: Mistral 5 Nano, Rechenvorschrift nach vLLM models/pixtral.py. Steuerung: src/pixtral.rs.
//   ln     LayerNorm (Pixtral: RMSNorm) je Zeile, FP32 -> FP16
//   pre    Pixtral: dieselbe Norm in FP32 am Platz
//   glu    Pixtral: Y = silu(X links) * X rechts / 16. Das Produkt erreicht in der letzten Schicht 69 000 und passt so in FP16;
//          die folgende Matrix ist dafür mit 16 malgenommen (`GLU` in src/pixtral.rs).
//   mm     Y = X * W + b, W gepackt als [n/16][k/16][8 Paare][16 Spalten]; Ziel FP32, addiert oder FP16 mit GELU
//   split  QKV -> Q [Kopf][Zeile][80], K und V als VNNI-Kacheln [Kopf][16 Zeilen][5][8 Paare][16], 2D-RoPE auf Q und K
//   attn   volle Attention, 16 Anfragen eines Kopfs je Thread, Softmax fortlaufend
// Alle Zeilenpuffer sind auf 16 Zeilen aufgerundet; Zeilen hinter dem Bild werden gerechnet und nie gelesen.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using half = sycl::half;

#ifdef PIXTRAL
static constexpr uint32_t E = 2048, H = 16, D = 128, DP = 128, FF = 6144;
static constexpr float HEAD_SCALE = 0.08838834764831845f; // 1/sqrt(128)
#else
static constexpr uint32_t E = 1152, H = 16, D = 72, DP = 80;
static constexpr float HEAD_SCALE = 0.11785113019775793f; // 1/sqrt(72)
#endif
static constexpr uint32_t DC = DP / 16, TILE = 16 * DP, R = D / 2, EB = E / 128;

template <typename T, int N> ESIMD_INLINE simd<T, N> get(const T *p) { return block_load<T, N>(p, properties{alignment<sizeof(T) < 4 ? 4 : sizeof(T)>}); }
template <typename T, int N> ESIMD_INLINE void put(T *p, simd<T, N> v) { block_store<T, N>(p, v, properties{alignment<sizeof(T) < 4 ? 4 : sizeof(T)>}); }

#ifdef PIXTRAL
template <typename T> ESIMD_INLINE void rms_row(sycl::nd_item<1> it, const float *x, const float *w, T *y) {
    const uint32_t r = it.get_group(0);
    x += (uint64_t)r * E;
    y += (uint64_t)r * E;
    simd<float, E> v;
    simd<float, 128> s = 0;
    #pragma unroll
    for (int i = 0; i < EB; ++i) { simd<float, 128> d = get<float, 128>(x + i * 128); v.template select<128, 1>(i * 128) = d; s += d * d; }
    const float scale = rsqrt(simd<float, 1>(reduce<float>(s, std::plus<>()) / E + 1e-5f))[0];
    #pragma unroll
    for (int i = 0; i < EB; ++i) {
        simd<float, 128> o = v.template select<128, 1>(i * 128) * scale * get<float, 128>(w + i * 128);
        put<T, 128>(y + i * 128, convert<T>(o));
    }
}
ESIMD_INLINE void glu_row(sycl::nd_item<1> it, const half *x, half *y) {
    const uint32_t r = it.get_group(0);
    x += (uint64_t)r * 2 * FF;
    y += (uint64_t)r * FF;
    for (uint32_t i = 0; i < FF; i += 128) {
        simd<float, 128> g = convert<float>(get<half, 128>(x + i)), u = convert<float>(get<half, 128>(x + FF + i));
        // silu(g) = g / (1 + exp(-g))
        simd<float, 128> e = exp2(max(min(g, simd<float, 128>(80.0f)), simd<float, 128>(-80.0f)) * -1.4426950408889634f);
        put<half, 128>(y + i, convert<half>(simd<float, 128>(g * inv(1.0f + e) * u * 0.0625f)));
    }
}
#else
ESIMD_INLINE void ln_row(sycl::nd_item<1> it, const float *x, const float *w, half *y) {
    const uint32_t r = it.get_group(0);
    x += (uint64_t)r * E;
    y += (uint64_t)r * E;
    simd<float, E> v;
    #pragma unroll
    for (int i = 0; i < EB; ++i) v.template select<128, 1>(i * 128) = get<float, 128>(x + i * 128);
    simd<float, 128> s = 0;
    #pragma unroll
    for (int i = 0; i < EB; ++i) s += v.template select<128, 1>(i * 128);
    const float mean = reduce<float>(s, std::plus<>()) / E;
    s = 0;
    #pragma unroll
    for (int i = 0; i < EB; ++i) { simd<float, 128> d = v.template select<128, 1>(i * 128) - mean; s += d * d; }
    const float scale = rsqrt(simd<float, 1>(reduce<float>(s, std::plus<>()) / E + 1e-6f))[0];
    // w: Faktoren, dahinter Verschiebungen.
    #pragma unroll
    for (int i = 0; i < EB; ++i) {
        simd<float, 128> o = (v.template select<128, 1>(i * 128) - mean) * scale * get<float, 128>(w + i * 128) + get<float, 128>(w + E + i * 128);
        put<half, 128>(y + i * 128, convert<half>(o));
    }
}
#endif

enum Out { ADD, HALF, TANH, ERF, STORE };

template <int N> ESIMD_INLINE simd<float, N> gelu_tanh(simd<float, N> x) {
    simd<float, N> u = 0.79788456080286535588f * x * (1.0f + 0.044715f * x * x);
    // 0.5 (1 + tanh u) = 1 / (1 + exp(-2u))
    u = max(min(u, simd<float, N>(20.0f)), simd<float, N>(-20.0f));
    return x * inv(1.0f + exp2(u * -2.8853900817779268f));
}
// erf nach Abramowitz/Stegun 7.1.26, absoluter Fehler 1,5e-7.
template <int N> ESIMD_INLINE simd<float, N> gelu_erf(simd<float, N> x) {
    simd<float, N> a = min(abs(x) * 0.70710678118654752440f, simd<float, N>(9.0f));
    simd<float, N> t = inv(1.0f + 0.3275911f * a);
    simd<float, N> p = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    simd<float, N> q = 0.5f * p * exp2(a * a * -1.4426950408889634f);
    simd<float, N> r = x * (1.0f - q);
    r.merge(x * q, x < 0.0f);
    return r;
}

// Je Thread 16 Zeilen mal bis zu 64 Spalten. Startgitter: Zeilen/16, n/64 aufgerundet.
template <Out O, int C> ESIMD_INLINE void mm_tile(const half *x, const half *w, const float *b, void *out, uint32_t r, uint32_t c, uint32_t n, uint32_t k) {
    simd<float, 128> acc[2 * C];
    #pragma unroll
    for (int j = 0; j < C; ++j) {
        simd<float, 16> bias = get<float, 16>(b + (c + j) * 16);
        acc[2 * j] = bias.template replicate_w<8, 16>(0);
        acc[2 * j + 1] = acc[2 * j];
    }
    for (uint32_t i = 0; i < k / 16; ++i) {
        simd<half, 256> a = load_2d<half, 16, 16>(x, k * 2 - 1, r + 15, k * 2 - 1, i * 16, r);
        #pragma unroll
        for (int j = 0; j < C; ++j) {
            simd<half, 256> t = get<half, 256>(w + ((uint64_t)(c + j) * (k / 16) + i) * 256);
            simd<half, 128> a0 = a.template select<128, 1>(0), a1 = a.template select<128, 1>(128);
            acc[2 * j] = xmx::dpas<8, 8, float, float, half, half>(acc[2 * j], t, a0);
            acc[2 * j + 1] = xmx::dpas<8, 8, float, float, half, half>(acc[2 * j + 1], t, a1);
        }
    }
    #pragma unroll
    for (int j = 0; j < C; ++j)
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            simd<float, 16> y = acc[2 * j + i / 8].template select<16, 1>(i % 8 * 16);
            const uint64_t at = (uint64_t)(r + i) * n + (c + j) * 16;
            if constexpr (O == ADD) { float *p = static_cast<float *>(out) + at; put<float, 16>(p, get<float, 16>(p) + y); }
            else if constexpr (O == STORE) put<float, 16>(static_cast<float *>(out) + at, y);
            else {
                if constexpr (O == TANH) y = gelu_tanh(y);
                if constexpr (O == ERF) y = gelu_erf(y);
                put<half, 16>(static_cast<half *>(out) + at, convert<half>(y));
            }
        }
}
template <Out O> ESIMD_INLINE void mm(sycl::nd_item<2> it, const half *x, const half *w, const float *b, void *out, uint32_t n, uint32_t k) {
    const uint32_t r = it.get_group(0) * 16, c = it.get_group(1) * 4, left = n / 16 - c;
    if (left >= 4) mm_tile<O, 4>(x, w, b, out, r, c, n, k);
    else if (left == 3) mm_tile<O, 3>(x, w, b, out, r, c, n, k);
    else if (left == 2) mm_tile<O, 2>(x, w, b, out, r, c, n, k);
    else mm_tile<O, 1>(x, w, b, out, r, c, n, k);
}

// 16 Zeilen eines Kopfs. rope: je Zeile cos[R], sin[R]. Drehpaare: (k, k + R), bei Pixtral (2k, 2k + 1). `first`: erste Zeile dieses Abschnitts, `stride`: Zeilen je Kopf in q/k/v.
ESIMD_INLINE void split_tile(sycl::nd_item<2> it, const half *qkv, const float *rope, half *q, half *k, half *v, uint32_t first, uint32_t stride) {
    const uint32_t r = it.get_group(0) * 16, h = it.get_group(1);
    const uint64_t base = ((uint64_t)h * stride + first + r) * DP;
    simd<half, TILE> t[2];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float *cs = rope + (uint64_t)(first + r + i) * D;
        simd<float, R> c = get<float, R>(cs), s = get<float, R>(cs + R);
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            simd<half, D> in = get<half, D>(qkv + (uint64_t)(r + i) * 3 * E + j * E + h * D);
            simd<half, DP> o = half(0);
            if (j == 2) o.template select<D, 1>(0) = in;
            else {
                simd<float, D> f = convert<float>(in), g;
#ifdef PIXTRAL
                simd<float, R> a = f.template select<R, 2>(0), b = f.template select<R, 2>(1);
                g.template select<R, 2>(0) = a * c - b * s;
                g.template select<R, 2>(1) = b * c + a * s;
#else
                simd<float, R> a = f.template select<R, 1>(0), b = f.template select<R, 1>(R);
                g.template select<R, 1>(0) = a * c - b * s;
                g.template select<R, 1>(R) = b * c + a * s;
#endif
                o.template select<D, 1>(0) = convert<half>(g);
            }
            if (j == 0) put<half, DP>(q + base + i * DP, o);
            else t[j - 1].template select<DP, 1>(i * DP) = o;
        }
    }
    // K für S = Q K^T: 16 Schlüssel als Spalten, je zwei Dimensionen ein Paar. V für O = P V: 16 Dimensionen als Spalten, je zwei Zeilen ein Paar.
    #pragma unroll
    for (int d = 0; d < DC; ++d) {
        simd<half, 256> a, b;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            a.template select<16, 2>(p * 32) = t[0].template select<16, DP>(d * 16 + p * 2);
            a.template select<16, 2>(p * 32 + 1) = t[0].template select<16, DP>(d * 16 + p * 2 + 1);
            b.template select<16, 2>(p * 32) = t[1].template select<16, 1>(p * 2 * DP + d * 16);
            b.template select<16, 2>(p * 32 + 1) = t[1].template select<16, 1>((p * 2 + 1) * DP + d * 16);
        }
        put<half, 256>(k + base + d * 256, a);
        put<half, 256>(v + base + d * 256, b);
    }
}

ESIMD_INLINE void attn_tile(sycl::nd_item<2> it, const half *q, const half *k, const half *v, half *out, uint32_t head0, uint32_t rows, uint32_t stride) {
    const uint32_t head = head0 + it.get_group(1), r = it.get_group(0) * 16;
    const uint64_t base = (uint64_t)head * stride * DP;
    k += base;
    v += base;
    simd<half, TILE> qr;
    #pragma unroll
    for (int d = 0; d < DC; ++d)
        qr.template select<256, 1>(d * 256) = load_2d<half, 16, 16>(q + base, DP * 2 - 1, r + 15, DP * 2 - 1, d * 16, r);
    simd<float, 128> o[2 * DC];
    #pragma unroll
    for (int i = 0; i < 2 * DC; ++i) o[i] = 0;
    simd<float, 16> top = -1e30f, sum = 0;
    for (uint32_t t = 0; t < rows; t += 16) {
        simd<float, 256> s = 0;
        #pragma unroll
        for (int d = 0; d < DC; ++d) {
            simd<half, 256> kt = get<half, 256>(k + (uint64_t)t * DP + d * 256);
            simd<half, 128> q0 = qr.template select<128, 1>(d * 256), q1 = qr.template select<128, 1>(d * 256 + 128);
            s.template select<128, 1>(0) = xmx::dpas<8, 8, float, float, half, half>(simd<float, 128>(s.template select<128, 1>(0)), kt, q0);
            s.template select<128, 1>(128) = xmx::dpas<8, 8, float, float, half, half>(simd<float, 128>(s.template select<128, 1>(128)), kt, q1);
        }
        s *= HEAD_SCALE * 1.4426950408889634f; // Exponent zur Basis 2
        if (rows - t < 16) {
            simd<uint32_t, 16> id(0, 1);
            simd_mask<16> gone = id >= rows - t;
            #pragma unroll
            for (int i = 0; i < 16; ++i) s.template select<16, 1>(i * 16).merge(simd<float, 16>(-1e30f), gone);
        }
        simd<float, 16> m = top;
        #pragma unroll
        for (int i = 0; i < 16; ++i) m = max(m, simd<float, 16>(s.template select<16, 16>(i)));
        simd<float, 16> keep = exp2(max(top - m, simd<float, 16>(-200.0f)));
        if (hmax<float>(simd<float, 16>(m - top)) > 0.0f) {
            #pragma unroll
            for (int d = 0; d < DC; ++d)
                #pragma unroll
                for (int i = 0; i < 16; ++i) o[2 * d + i / 8].template select<16, 1>(i % 8 * 16) *= float(keep[i]);
            sum *= keep;
        }
        top = m;
        simd<half, 256> p;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            simd<float, 16> e = exp2(max(simd<float, 16>(s.template select<16, 1>(i * 16)) - float(m[i]), simd<float, 16>(-200.0f)));
            p.template select<16, 1>(i * 16) = convert<half>(e);
            sum[i] += reduce<float>(e, std::plus<>());
        }
        simd<half, 128> p0 = p.template select<128, 1>(0), p1 = p.template select<128, 1>(128);
        #pragma unroll
        for (int d = 0; d < DC; ++d) {
            simd<half, 256> vt = get<half, 256>(v + (uint64_t)t * DP + d * 256);
            o[2 * d] = xmx::dpas<8, 8, float, float, half, half>(o[2 * d], vt, p0);
            o[2 * d + 1] = xmx::dpas<8, 8, float, float, half, half>(o[2 * d + 1], vt, p1);
        }
    }
    sum = inv(sum);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        simd<float, DP> y;
        #pragma unroll
        for (int d = 0; d < DC; ++d) y.template select<16, 1>(d * 16) = o[2 * d + i / 8].template select<16, 1>(i % 8 * 16) * float(sum[i]);
        simd<half, D> z = convert<half>(simd<float, D>(y.template select<D, 1>(0)));
        put<half, D>(out + (uint64_t)(r + i) * E + head * D, z);
    }
}

#ifdef PIXTRAL
struct ik_vit_ln { const float *x; const float *w; half *y;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { rms_row<half>(it, x, w, y); } };
struct ik_vit_pre { const float *x; const float *w; float *y;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { rms_row<float>(it, x, w, y); } };
struct ik_vit_glu { const half *x; half *y;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { glu_row(it, x, y); } };
#else
struct ik_vit_ln { const float *x; const float *w; half *y;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { ln_row(it, x, w, y); } };
#endif
#define M(N, O) struct ik_vit_mm_##N { const half *x; const half *w; const float *b; void *out; uint32_t n, k; \
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL { mm<O>(it, x, w, b, out, n, k); } };
M(add, ADD) M(half, HALF) M(tanh, TANH) M(erf, ERF) M(store, STORE)
struct ik_vit_split { const half *qkv; const float *rope; half *q; half *k; half *v; uint32_t first, stride;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL { split_tile(it, qkv, rope, q, k, v, first, stride); } };
struct ik_vit_attn { const half *q; const half *k; const half *v; half *out; uint32_t head, rows, stride;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL { attn_tile(it, q, k, v, out, head, rows, stride); } };

void ikarus_instantiate_esimd_vit(sycl::queue &q) {
    sycl::nd_range<1> a(1, 1);
    sycl::nd_range<2> b({1, 1}, {1, 1});
#define GO(R, T) q.submit([&](sycl::handler &h) { h.parallel_for<T>(R, T{}); });
    GO(a, ik_vit_ln) GO(b, ik_vit_mm_add) GO(b, ik_vit_mm_half) GO(b, ik_vit_mm_tanh) GO(b, ik_vit_mm_erf) GO(b, ik_vit_mm_store) GO(b, ik_vit_split) GO(b, ik_vit_attn)
#ifdef PIXTRAL
    GO(a, ik_vit_pre) GO(a, ik_vit_glu)
#endif
}
