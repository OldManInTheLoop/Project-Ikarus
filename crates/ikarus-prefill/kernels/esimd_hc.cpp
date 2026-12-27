// HC-Schritt von Flash-Next über viele Zeilen, Rechnung wie `ik_hc_update` in glue.cl. Eine Gruppe je Zeile, ein Thread je Strom:
// Der Strom (2560 Werte) bleibt in den Registern, er wird nur einmal gelesen. Die Summe der Experten bilden die vier Threads gemeinsam im SLM.
//   flags 1: hc += y · 2σ(inj/4), 2: y ist erst die Summe shared_w · y + Σ top_w · eo, 8: eo in FP16, 4: Norm nach xn16 [R/8][640][8][16],
//   128: hc nicht schreiben, 256: den so ausgelassenen Schritt (y0, inj0) zuerst nachholen
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <cstdint>
using namespace sycl::ext::intel::esimd;
namespace x = sycl::ext::intel::experimental::esimd;
namespace es = sycl::ext::intel::esimd;
using half_t = sycl::half;
constexpr auto C = x::cache_hint::cached;
constexpr auto U = x::cache_hint::uncached;
constexpr auto WB = x::cache_hint::write_back;
constexpr uint32_t H = 2560, TOP = 10;

ESIMD_INLINE simd<float, 128> load(const float *p) {
    simd<uint64_t, 64> v = x::lsc_block_load<uint64_t, 64, x::lsc_data_size::default_size, C, C>((const uint64_t *)p);
    return v.template bit_cast_view<float>();
}
ESIMD_INLINE simd<float, 128> loadh(const half_t *p) {
    simd<uint64_t, 32> v = x::lsc_block_load<uint64_t, 32, x::lsc_data_size::default_size, C, C>((const uint64_t *)p);
    simd<half_t, 128> h = v.template bit_cast_view<half_t>();
    return convert<float>(h);
}
ESIMD_INLINE float gate(const float *inj, uint32_t at) {
    simd<float, 1> g = block_load<float, 1>(inj + at) * -0.25f;
    return 2.f * float(es::inv(simd<float, 1>(es::exp(g) + 1.f))[0]);
}

struct ik_hc48 {
    float *hc; const float *y, *inj; const void *eo; const float *top_w, *shared_w, *nw; half_t *xn16; float *inv; const float *y0, *inj0; uint32_t flags;
    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        slm_init<H * 4>();
        const uint32_t r = it.get_group(1), s = it.get_local_id(2);
        float *hs = hc + ((size_t)r * 4 + s) * H;
        const float *yr = y + (size_t)r * H;
        simd<float, H> h;
#pragma unroll
        for (int i = 0; i < 20; ++i) h.template select<128, 1>(i * 128) = load(hs + i * 128);
        if (flags & 256) {
            const float g = gate(inj0, r * 4 + s);
#pragma unroll
            for (int i = 0; i < 20; ++i) h.template select<128, 1>(i * 128) += load(y0 + (size_t)r * H + i * 128) * g;
        }
        if (flags & 1) {
            const float g = gate(inj, r * 4 + s);
            if (flags & 2) {
                const float sw = block_load<float, 1>(shared_w + r)[0];
                simd<float, 16> w = 0.f;
                w.template select<8, 1>(0) = block_load<float, 8>(top_w + r * TOP, properties{alignment<4>});
                w.template select<2, 1>(8) = block_load<float, 2>(top_w + r * TOP + 8, properties{alignment<4>});
                for (uint32_t i = s; i < 20; i += 4) {
                    simd<float, 128> v = load(yr + i * 128) * sw;
#pragma unroll
                    for (int k = 0; k < int(TOP); ++k) {
                        const size_t at = ((size_t)r * TOP + k) * H + i * 128;
                        const float f = w[k];
                        if (flags & 8) v += loadh((const half_t *)eo + at) * f; else v += load((const float *)eo + at) * f;
                    }
                    x::lsc_slm_block_store<float, 64>(i * 512, simd<float, 64>(v.template select<64, 1>(0)));
                    x::lsc_slm_block_store<float, 64>(i * 512 + 256, simd<float, 64>(v.template select<64, 1>(64)));
                }
                barrier();
#pragma unroll
                for (int i = 0; i < 20; ++i) {
                    simd<uint64_t, 64> v = x::lsc_slm_block_load<uint64_t, 64>(i * 512);
                    h.template select<128, 1>(i * 128) += simd<float, 128>(v.template bit_cast_view<float>()) * g;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 20; ++i) h.template select<128, 1>(i * 128) += load(yr + i * 128) * g;
            }
            if (!(flags & 128)) {
#pragma unroll
                for (int i = 0; i < 20; ++i)
                    x::lsc_block_store<uint64_t, 64, x::lsc_data_size::default_size, U, WB>((uint64_t *)(hs + i * 128), simd<uint64_t, 64>(h.template select<128, 1>(i * 128).template bit_cast_view<uint64_t>()));
            }
        }
        if (!(flags & 4)) return;
        simd<float, 64> q = 0.f;
#pragma unroll
        for (int i = 0; i < 40; ++i) { simd<float, 64> v = h.template select<64, 1>(i * 64); q += v * v; }
        const float f = float(es::rsqrt(simd<float, 1>(es::reduce<float>(q, std::plus<>()) * (1.f / H) + 1e-6f))[0]);
        block_store<float, 1>(inv + r * 4 + s, simd<float, 1>(f));
        const float *nr = nw + s * H;
        uint8_t *o = (uint8_t *)xn16 + (((size_t)(r / 8) * 4 + s) * (H / 16) * 256 + r % 8 * 32);
        const simd<uint32_t, 16> at(0u, 256u);
#pragma unroll
        for (int i = 0; i < 10; ++i) {
            simd<half_t, 256> v;
#pragma unroll
            for (int j = 0; j < 2; ++j) v.template select<128, 1>(j * 128) = convert<half_t>(simd<float, 128>(h.template select<128, 1>(i * 256 + j * 128) * load(nr + i * 256 + j * 128) * f));
            simd<uint64_t, 64> a = v.template bit_cast_view<uint64_t>(), b;
#pragma unroll
            for (int j = 0; j < 4; ++j) b.template select<16, 1>(j * 16) = a.template select<16, 4>(j);
            x::lsc_scatter<uint64_t, 4, x::lsc_data_size::u64, U, WB, 16, uint32_t>((uint64_t *)(o + i * 4096), at, b);
        }
    }
};

void ikarus_instantiate_esimd_hc(sycl::queue &q) {
    sycl::nd_range<3> r({1, 1, 1}, {1, 1, 1});
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_hc48>(r, ik_hc48{}); });
}
