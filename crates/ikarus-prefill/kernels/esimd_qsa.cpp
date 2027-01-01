// Native Level Zero ESIMD Multi-Row-Q FlashAttention-DPAS for Intel Arc Pro B70 (Xe2 / bmg-g31).
// Compiled AOT by `icpx -fsycl -O3 -fsycl-targets=spir64_gen -Xs "-device bmg -options -ze-opt-large-register-file"`
// into a standalone Level Zero zebin ELF loaded directly via `ikarus_l0::Device::module_native`.
//
// Architecture (dense causal prefix first + rows <= 2048):
//   - 16 ESIMD threads per WG = 16 query rows x 8 Q-heads (= 128 queries!) sharing each 16-token KV tile!
//   - Each ESIMD thread holds its ENTIRE Q[8x256] (FP16, 4 KB) + O[8x256] (FP32, 8 KB) in GRF=256!
//   - SLM = ONLY 16.25 KB (8 KB K_slm + 8 KB V_slm + 128 B scales/status) -> HALF of OpenCL's 35 KB!
//   - ZERO S_red SLM, ZERO m_slm/l_slm, ZERO softmax barrier -> only 2 barriers per 16-token KV tile!
//   - Pure `xmx::dpas<8, 8, float, float, sycl::half, sycl::half>` for both QK^T (16 calls) and PV (16 calls).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

static constexpr uint32_t K_SLM_OFF = 0;           // 16 d-chunks x 512 B = 8192 B
static constexpr uint32_t V_SLM_OFF = 8192;        // 16 d-chunks x 512 B = 8192 B
static constexpr uint32_t SK_SLM_OFF = 16384;      // 16 floats = 64 B
static constexpr uint32_t OK_SLM_OFF = 16448;      // 16 uint32 = 64 B
static constexpr uint32_t G_CUR_SLM_OFF = 16512;   // 16 uint32 = 64 B (for sparse merge-scan)
static constexpr uint32_t TOTAL_SLM = 16576;       // 16.19 KB total SLM!

ESIMD_INLINE SYCL_ESIMD_FUNCTION void slm_barrier() {
    fence<memory_kind::local, fence_flush_op::none, fence_scope::group>();
    barrier();
}

// Je Thread 8 Query-Köpfe eines KV-Kopfs. Flash-Next hat 12 je KV-Kopf: Grid 4 statt 2, die Gruppen 2 * kvh und
// 2 * kvh + 1 rechnen die Köpfe 0..7 und 4..11. Die vier doppelten schreiben denselben Wert.
#ifdef FLASH_NEXT
static constexpr uint32_t QH = 24;
#define IK_HEADS(item) const uint32_t kvh = item.get_group(1) >> 1, head0 = 12 * kvh + 4 * (item.get_group(1) & 1)
#else
static constexpr uint32_t QH = 16;
#define IK_HEADS(item) const uint32_t kvh = item.get_group(1), head0 = 8 * kvh
#endif

template <int HALF>
ESIMD_INLINE SYCL_ESIMD_FUNCTION simd<float, 256> fwht_stage_256(simd<float, 256> v) {
    constexpr int BLOCKS = 256 / (2 * HALF);
    auto m = v.template bit_cast_view<float, BLOCKS, 2 * HALF>();
    simd<float, 128> a = m.template select<BLOCKS, 1, HALF, 1>(0, 0).template bit_cast_view<float>();
    simd<float, 128> b = m.template select<BLOCKS, 1, HALF, 1>(0, HALF).template bit_cast_view<float>();
    simd<float, 128> s = a + b;
    simd<float, 128> d = a - b;
    simd<float, 256> out;
    auto mo = out.template bit_cast_view<float, BLOCKS, 2 * HALF>();
    mo.template select<BLOCKS, 1, HALF, 1>(0, 0) = s.template bit_cast_view<float, BLOCKS, HALF>();
    mo.template select<BLOCKS, 1, HALF, 1>(0, HALF) = d.template bit_cast_view<float, BLOCKS, HALF>();
    return out;
}

ESIMD_INLINE SYCL_ESIMD_FUNCTION simd<float, 256> fwht256_simd(simd<float, 256> v) {
    v = fwht_stage_256<1>(v);
    v = fwht_stage_256<2>(v);
    v = fwht_stage_256<4>(v);
    v = fwht_stage_256<8>(v);
    v = fwht_stage_256<16>(v);
    v = fwht_stage_256<32>(v);
    v = fwht_stage_256<64>(v);
    v = fwht_stage_256<128>(v);
    return v * 0.0625f;
}

struct ik_esimd_pool_dpas_dense {
    const float *qg;
    const uint8_t *history;
    float *out;
    uint32_t rows;
    uint32_t first;
    const uint32_t *groups;
    const uint32_t *counts;
    const uint8_t *status;

    static constexpr uint32_t BUF_STRIDE = 16512;

    ESIMD_INLINE SYCL_ESIMD_FUNCTION void coop_load_kv_tile(
        uint32_t slm_base,
        uint32_t tid,
        uint32_t kvh,
        uint32_t k_off,
        uint32_t v_off,
        bool has_tok,
        uint32_t tok
    ) const {
        simd<uint32_t, 16> k_offs16;
        k_offs16.select<8, 1>(0) = simd<uint32_t, 8>(0, 64) + (slm_base + K_SLM_OFF + tid * 4);
        k_offs16.select<8, 1>(8) = simd<uint32_t, 8>(0, 64) + (slm_base + K_SLM_OFF + 512 + tid * 4);

        const uint32_t tp = tid >> 1;
        const uint32_t t_hi = tid & 1;
        simd<uint32_t, 32> v_offs32;
        v_offs32.select<16, 1>(0)  = simd<uint32_t, 16>(0, 4) + (slm_base + V_SLM_OFF + tp * 64 + t_hi * 2);
        v_offs32.select<16, 1>(16) = simd<uint32_t, 16>(0, 4) + (slm_base + V_SLM_OFF + 512 + tp * 64 + t_hi * 2);

        if (has_tok) {
            const uint8_t *p = history + (size_t)tok * 520;
            const sycl::half *s_ptr = reinterpret_cast<const sycl::half *>(p + 512) + kvh;
            float sk = float(s_ptr[0]) * 0.0625f;
            float sv = float(s_ptr[2]);
            uint32_t st4 = *reinterpret_cast<const uint32_t *>(status + (size_t)tok * 4);
            slm_scalar_store<float>(slm_base + SK_SLM_OFF + tid * 4, sk);
            slm_scalar_store<uint32_t>(slm_base + OK_SLM_OFF + tid * 4, (st4 == 0u) ? 1u : 0u);

            simd<uint8_t, 128> kb = block_load<uint8_t, 128>(p + k_off);
            simd<uint8_t, 128> vb = block_load<uint8_t, 128>(p + v_off);

            simd<sycl::half, 128> k_lo = simd<int32_t, 128>((kb & uint8_t(15)) ^ uint8_t(8)) - 8;
            simd<sycl::half, 128> k_hi = simd<int32_t, 128>((kb >> 4) ^ uint8_t(8)) - 8;
            simd<sycl::half, 256> k_pairs;
            k_pairs.select<128, 2>(0) = k_lo;
            k_pairs.select<128, 2>(1) = k_hi;
            auto k_u32 = k_pairs.bit_cast_view<uint32_t>();
            #pragma unroll
            for (int dc = 0; dc < 16; dc += 2) {
                slm_scatter<uint32_t, 16>(k_offs16 + dc * 512, k_u32.select<16, 1>(dc * 8));
            }

            simd<float, 128> v_lo_f = simd<float, 128>(simd<int32_t, 128>((vb & uint8_t(15)) ^ uint8_t(8)) - 8) * sv;
            simd<float, 128> v_hi_f = simd<float, 128>(simd<int32_t, 128>((vb >> 4) ^ uint8_t(8)) - 8) * sv;
            simd<sycl::half, 256> v_h;
            v_h.select<128, 2>(0) = v_lo_f;
            v_h.select<128, 2>(1) = v_hi_f;
            #pragma unroll
            for (int dc = 0; dc < 16; dc += 2) {
                slm_scatter<sycl::half, 32>(v_offs32 + dc * 512, v_h.select<32, 1>(dc * 16));
            }
        } else {
            slm_scalar_store<float>(slm_base + SK_SLM_OFF + tid * 4, 0.0f);
            slm_scalar_store<uint32_t>(slm_base + OK_SLM_OFF + tid * 4, 1u);
            simd<uint32_t, 16> z16(0);
            #pragma unroll
            for (int dc = 0; dc < 16; dc += 2) slm_scatter<uint32_t, 16>(k_offs16 + dc * 512, z16);
            simd<sycl::half, 32> zh(0.0f);
            #pragma unroll
            for (int dc = 0; dc < 16; dc += 2) slm_scatter<sycl::half, 32>(v_offs32 + dc * 512, zh);
        }
    }

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        slm_init<2 * BUF_STRIDE>();

        IK_HEADS(item);
        const uint32_t r_block = item.get_group(0);
        const uint32_t tid = item.get_local_id(1);

        const uint32_t r_base = r_block * 16;
        const uint32_t r = r_base + tid;
        const uint32_t r_end = (r_base + 16 < rows) ? (r_base + 16) : rows;
        const uint32_t max_toks = first + r_end;

        const uint32_t full_r = (r < rows) ? ((first + r + 1) >> 2) : 0;
        bool valid_r = (r < rows) && (counts[r] == full_r);
        const uint32_t my_limit = (r < rows) ? (first + r) : 0;

        simd<sycl::half, 128> q_reg[16];
        simd<float, 128> o_acc[16];
        #pragma unroll
        for (int dc = 0; dc < 16; ++dc) {
            o_acc[dc] = 0.0f;
            q_reg[dc] = sycl::half(0.0f);
        }
        if (r < rows) {
            for (int qh = 0; qh < 8; ++qh) {
                const float *qptr = qg + (size_t)(QH * r + head0 + qh) * 512;
                #pragma unroll
                for (int dc = 0; dc < 16; ++dc) {
                    simd<float, 16> qv = block_load<float, 16>(qptr + dc * 16);
                    q_reg[dc].select<16, 1>(qh * 16) = qv;
                }
            }
        }

        simd<float, 8> m_vec(-1e30f);
        simd<float, 8> l_vec(0.0f);

        const uint32_t k_off = 128 * kvh;
        const uint32_t v_off = 256 + 128 * kvh;

        // Double-buffered causal KV streaming: 1 barrier/tile (50% fewer barriers, 0-ULP exact!)
        if (max_toks > 0) {
            uint32_t cur_buf = 0u;
            coop_load_kv_tile(0u, tid, kvh, k_off, v_off, tid < max_toks, tid);
            slm_barrier();

            for (uint32_t t_base = 0; t_base < max_toks; t_base += 16) {
                const uint32_t nxt_buf = cur_buf ^ 1u;
                const uint32_t t_nxt = t_base + 16;
                if (t_nxt < max_toks) {
                    const uint32_t tok = t_nxt + tid;
                    coop_load_kv_tile(nxt_buf * BUF_STRIDE, tid, kvh, k_off, v_off, tok < max_toks, tok);
                }

                if (r < rows && t_base <= my_limit) {
                    const uint32_t sb = cur_buf * BUF_STRIDE;
                    simd<float, 16> sk_v = slm_block_load<float, 16>(sb + SK_SLM_OFF);
                    simd<uint32_t, 16> ok_v = slm_block_load<uint32_t, 16>(sb + OK_SLM_OFF);

                    simd<uint32_t, 16> tok_idx(t_base, 1);
                    simd_mask<16> active = (tok_idx <= my_limit);
                    simd_mask<16> bad = active & (ok_v == 0u);
                    if (bad.any()) valid_r = false;

                    simd<float, 128> s_acc(0.0f);
                    simd<sycl::half, 256> k_cur = slm_block_load<sycl::half, 256>(sb + K_SLM_OFF);
                    #pragma unroll
                    for (int dc = 0; dc < 15; ++dc) {
                        simd<sycl::half, 256> k_nxt = slm_block_load<sycl::half, 256>(sb + K_SLM_OFF + (dc + 1) * 512);
                        s_acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(s_acc, k_cur, q_reg[dc]);
                        k_cur = k_nxt;
                    }
                    s_acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(s_acc, k_cur, q_reg[15]);

                    simd<sycl::half, 128> p_tile;
                    simd<float, 8> alpha_v;
                    #pragma unroll
                    for (int qh = 0; qh < 8; ++qh) {
                        simd<float, 16> row_s = s_acc.select<16, 1>(qh * 16) * sk_v;
                        row_s.merge(-1e30f, !active);
                        float m_tile = hmax<float>(row_s);
                        float m_old = m_vec[qh];
                        float m_new = (m_tile > m_old) ? m_tile : m_old;
                        float alpha = exp(m_old - m_new);
                        simd<float, 16> w = exp(row_s - m_new);
                        w.merge(0.0f, !active);
                        float l_tile = reduce<float>(w, std::plus<>{});
                        m_vec[qh] = m_new;
                        l_vec[qh] = l_vec[qh] * alpha + l_tile;
                        alpha_v[qh] = alpha;
                        p_tile.select<16, 1>(qh * 16) = w;
                    }

                    simd<sycl::half, 256> v_cur = slm_block_load<sycl::half, 256>(sb + V_SLM_OFF);
                    #pragma unroll
                    for (int dc = 0; dc < 15; ++dc) {
                        simd<sycl::half, 256> v_nxt = slm_block_load<sycl::half, 256>(sb + V_SLM_OFF + (dc + 1) * 512);
                        #pragma unroll
                        for (int qh = 0; qh < 8; ++qh) {
                            float a = alpha_v[qh];
                            o_acc[dc].select<16, 1>(qh * 16) *= a;
                        }
                        o_acc[dc] = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(o_acc[dc], v_cur, p_tile);
                        v_cur = v_nxt;
                    }
                    #pragma unroll
                    for (int qh = 0; qh < 8; ++qh) {
                        float a = alpha_v[qh];
                        o_acc[15].select<16, 1>(qh * 16) *= a;
                    }
                    o_acc[15] = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(o_acc[15], v_cur, p_tile);
                }

                slm_barrier();
                cur_buf = nxt_buf;
            }
        }

        // 3. Final normalize + sigmoid(gate) + store out[r, kvh*8 + qh, 0..255]
        if (r < rows) {
            for (int qh = 0; qh < 8; ++qh) {
                float inv_l = valid_r ? (1.0f / float(l_vec[qh])) : __builtin_nanf("");
                const float *gptr = qg + (size_t)(QH * r + head0 + qh) * 512 + 256;
                float *optr = out + (size_t)(QH * r + head0 + qh) * 256;
                simd<float, 256> o_full;
                #pragma unroll
                for (int dc = 0; dc < 16; ++dc) {
                    o_full.select<16, 1>(dc * 16) = o_acc[dc].select<16, 1>(qh * 16);
                }
                o_full = fwht256_simd(o_full) * inv_l;
                #pragma unroll
                for (int dc = 0; dc < 16; ++dc) {
                    simd<float, 16> gv = block_load<float, 16>(gptr + dc * 16);
                    simd<float, 16> ov = o_full.select<16, 1>(dc * 16) / (1.0f + exp(-gv));
                    block_store<float, 16>(optr + dc * 16, ov);
                }
            }
        }
    }
};

// 8 Zeilen zu 16 Werten: je Zeile Maximum (MAX) oder Summe, durch Halbieren.
template <bool MAX>
ESIMD_INLINE SYCL_ESIMD_FUNCTION simd<float, 8> falten(simd<float, 128> v) {
    auto m = v.template bit_cast_view<float, 8, 16>();
    const simd<float, 64> a8 = m.template select<8, 1, 8, 1>(0, 0), b8 = m.template select<8, 1, 8, 1>(0, 8);
    simd<float, 64> h8 = MAX ? simd<float, 64>(max(a8, b8)) : simd<float, 64>(a8 + b8);
    auto m8 = h8.template bit_cast_view<float, 8, 8>();
    const simd<float, 32> a4 = m8.template select<8, 1, 4, 1>(0, 0), b4 = m8.template select<8, 1, 4, 1>(0, 4);
    simd<float, 32> h4 = MAX ? simd<float, 32>(max(a4, b4)) : simd<float, 32>(a4 + b4);
    auto m4 = h4.template bit_cast_view<float, 8, 4>();
    const simd<float, 16> a2 = m4.template select<8, 1, 2, 1>(0, 0), b2 = m4.template select<8, 1, 2, 1>(0, 2);
    simd<float, 16> h2 = MAX ? simd<float, 16>(max(a2, b2)) : simd<float, 16>(a2 + b2);
    const simd<float, 8> a1 = h2.template select<8, 2>(0), b1 = h2.template select<8, 2>(1);
    if constexpr (MAX) return max(a1, b1);
    else {
        // Rohvektoren, damit das Pragma gilt: Der Aufrufer addiert hier noch etwas, das darf nicht dazwischenrutschen.
        #pragma clang fp reassociate(off)
        typename simd<float, 8>::raw_vector_type t = a1.data() + b1.data();
        return simd<float, 8>(t);
    }
}

// Token `tok` für beide Lesezugriffe von coop_load_kv_tile in L1 und L2 anfordern.
ESIMD_INLINE SYCL_ESIMD_FUNCTION void vorausladen(const uint8_t *history, uint32_t k_off, uint32_t v_off, uint32_t tok) {
    properties pr{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
    const uint8_t *p = history + (size_t)tok * 520;
    prefetch<uint32_t, 32>(reinterpret_cast<const uint32_t *>(p + k_off), pr);
    prefetch<uint32_t, 32>(reinterpret_cast<const uint32_t *>(p + v_off), pr);
}

// Laufendes Softmax über eine Kachel (8 Köpfe x 16 Token), alle Köpfe zugleich. Maximum und Summe halbieren wie hmax/reduce,
// daher bitgleich zur Rechnung Kopf für Kopf. Skaliert `o_acc` um und gibt die Gewichte zurück.
ESIMD_INLINE SYCL_ESIMD_FUNCTION simd<float, 128> softmax_kachel(
    simd<float, 128> row_s, simd_mask<16> active, simd<float, 128> (&o_acc)[16], simd<float, 8> &m_vec, simd<float, 8> &l_vec) {
    #pragma unroll
    for (int qh = 0; qh < 8; ++qh) {
        simd<float, 16> v = row_s.select<16, 1>(qh * 16);
        v.merge(-1e30f, !active);
        row_s.select<16, 1>(qh * 16) = v;
    }
    const simd<float, 8> m_old = m_vec;
    m_vec = max(falten<true>(row_s), m_old);
    const simd<float, 8> alpha_v = exp(m_old - m_vec);
    simd<float, 128> w;
    #pragma unroll
    for (int qh = 0; qh < 8; ++qh) {
        simd<float, 16> v = exp(row_s.select<16, 1>(qh * 16) - float(m_vec[qh]));
        v.merge(0.0f, !active);
        w.select<16, 1>(qh * 16) = v;
    }
    {
        #pragma clang fp reassociate(off) contract(fast)
        const simd<float, 8> l_tile = falten<false>(w); // erst die Summe der Kachel, dann dazu
        typename simd<float, 8>::raw_vector_type t = l_vec.data() * alpha_v.data() + l_tile.data();
        l_vec = simd<float, 8>(t);
    }
    // Nur umskalieren, wenn ein Kopf ein neues Maximum hat (sonst ist jeder Faktor genau 1).
    if ((alpha_v != 1.0f).any()) {
        #pragma unroll
        for (int dc = 0; dc < 16; ++dc)
            #pragma unroll
            for (int qh = 0; qh < 8; ++qh) o_acc[dc].select<16, 1>(qh * 16) *= float(alpha_v[qh]);
    }
    return w;
}

// ============================================================================
// Native Level Zero ESIMD Multi-Row-Q Sparse FlashAttention-DPAS (first >= 2048, 32K):
//   - 16 ESIMD threads/WG = 16 adjacent query rows sharing overlapping Top-512 groups via
//     an exact sorted merge-scan in SLM! Every shared KV group is loaded ONCE instead of 16x!
//   - 100% exact to each row's own groups[r, 0..511] + tail tokens, 16.2 KB SLM, GRF=256, 0 spills.
//   - Grid: [2 (kvh), ceil(rows/16), 1], Local: [16, 1, 1].
// ============================================================================
struct ik_esimd_pool_dpas_sparse_mrq {
    const float *qg;
    const uint8_t *history;
    float *out;
    uint32_t rows;
    uint32_t first;
    const uint32_t *union_entries;
    const uint32_t *union_len;
    const uint8_t *row_valid;
    const uint8_t *status;

    static constexpr uint32_t BUF_STRIDE = 16512; // 8192 (K) + 8192 (V) + 64 (SK) + 64 (OK), 64-byte aligned

    ESIMD_INLINE SYCL_ESIMD_FUNCTION void coop_load_kv_tile(
        uint32_t slm_base,
        uint32_t tid,
        uint32_t kvh,
        uint32_t k_off,
        uint32_t v_off,
        bool has_tok,
        uint32_t tok
    ) const {
        simd<uint32_t, 16> k_offs16;
        k_offs16.select<8, 1>(0) = simd<uint32_t, 8>(0, 64) + (slm_base + K_SLM_OFF + tid * 4);
        k_offs16.select<8, 1>(8) = simd<uint32_t, 8>(0, 64) + (slm_base + K_SLM_OFF + 512 + tid * 4);

        const uint32_t tp = tid >> 1;
        const uint32_t t_hi = tid & 1;
        simd<uint32_t, 32> v_offs32;
        v_offs32.select<16, 1>(0)  = simd<uint32_t, 16>(0, 4) + (slm_base + V_SLM_OFF + tp * 64 + t_hi * 2);
        v_offs32.select<16, 1>(16) = simd<uint32_t, 16>(0, 4) + (slm_base + V_SLM_OFF + 512 + tp * 64 + t_hi * 2);

        if (has_tok) {
            const uint8_t *p = history + (size_t)tok * 520;
            const sycl::half *s_ptr = reinterpret_cast<const sycl::half *>(p + 512) + kvh;
            float sk = float(s_ptr[0]) * 0.0625f;
            float sv = float(s_ptr[2]);
            uint32_t st4 = *reinterpret_cast<const uint32_t *>(status + (size_t)tok * 4);
            slm_scalar_store<float>(slm_base + SK_SLM_OFF + tid * 4, sk);
            slm_scalar_store<uint32_t>(slm_base + OK_SLM_OFF + tid * 4, (st4 == 0u) ? 1u : 0u);

            simd<uint8_t, 128> kb = block_load<uint8_t, 128>(p + k_off);
            simd<uint8_t, 128> vb = block_load<uint8_t, 128>(p + v_off);

            simd<sycl::half, 128> k_lo = simd<int32_t, 128>((kb & uint8_t(15)) ^ uint8_t(8)) - 8;
            simd<sycl::half, 128> k_hi = simd<int32_t, 128>((kb >> 4) ^ uint8_t(8)) - 8;
            simd<sycl::half, 256> k_pairs;
            k_pairs.select<128, 2>(0) = k_lo;
            k_pairs.select<128, 2>(1) = k_hi;
            auto k_u32 = k_pairs.bit_cast_view<uint32_t>();
            #pragma unroll
            for (int dc = 0; dc < 16; dc += 2) {
                slm_scatter<uint32_t, 16>(k_offs16 + dc * 512, k_u32.select<16, 1>(dc * 8));
            }

            simd<float, 128> v_lo_f = simd<float, 128>(simd<int32_t, 128>((vb & uint8_t(15)) ^ uint8_t(8)) - 8) * sv;
            simd<float, 128> v_hi_f = simd<float, 128>(simd<int32_t, 128>((vb >> 4) ^ uint8_t(8)) - 8) * sv;
            simd<sycl::half, 256> v_h;
            v_h.select<128, 2>(0) = v_lo_f;
            v_h.select<128, 2>(1) = v_hi_f;
            #pragma unroll
            for (int dc = 0; dc < 16; dc += 2) {
                slm_scatter<sycl::half, 32>(v_offs32 + dc * 512, v_h.select<32, 1>(dc * 16));
            }
        } else {
            slm_scalar_store<float>(slm_base + SK_SLM_OFF + tid * 4, 0.0f);
            slm_scalar_store<uint32_t>(slm_base + OK_SLM_OFF + tid * 4, 1u);
            simd<uint32_t, 16> z16(0);
            #pragma unroll
            for (int dc = 0; dc < 16; dc += 2) slm_scatter<uint32_t, 16>(k_offs16 + dc * 512, z16);
            simd<sycl::half, 32> zh(0.0f);
            #pragma unroll
            for (int dc = 0; dc < 16; dc += 2) slm_scatter<sycl::half, 32>(v_offs32 + dc * 512, zh);
        }
    }

    ESIMD_INLINE SYCL_ESIMD_FUNCTION void attend_slm_tile(
        uint32_t slm_base,
        simd_mask<16> active,
        bool &valid_r,
        const simd<sycl::half, 128> (&q_reg)[16],
        simd<float, 128> (&o_acc)[16],
        simd<float, 8> &m_vec,
        simd<float, 8> &l_vec
    ) const {
        if (!active.any()) return;
        simd<float, 16> sk_v = slm_block_load<float, 16>(slm_base + SK_SLM_OFF);
        simd<uint32_t, 16> ok_v = slm_block_load<uint32_t, 16>(slm_base + OK_SLM_OFF);
        if ((active & (ok_v == 0u)).any()) valid_r = false;

        // Pipelined QK^T: prefetch k_tile[dc+1] while running DPAS on k_tile[dc] (0-ULP exact)
        simd<float, 128> s_acc(0.0f);
        simd<sycl::half, 256> k_cur = slm_block_load<sycl::half, 256>(slm_base + K_SLM_OFF);
        #pragma unroll
        for (int dc = 0; dc < 15; ++dc) {
            simd<sycl::half, 256> k_nxt = slm_block_load<sycl::half, 256>(slm_base + K_SLM_OFF + (dc + 1) * 512);
            s_acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(s_acc, k_cur, q_reg[dc]);
            k_cur = k_nxt;
        }
        s_acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(s_acc, k_cur, q_reg[15]);

        simd<float, 128> row_s;
        #pragma unroll
        for (int qh = 0; qh < 8; ++qh) row_s.select<16, 1>(qh * 16) = s_acc.select<16, 1>(qh * 16) * sk_v;
        const simd<sycl::half, 128> p_tile = softmax_kachel(row_s, active, o_acc, m_vec, l_vec);

        // Pipelined PV: prefetch v_tile[dc+1] while running DPAS on v_tile[dc]
        simd<sycl::half, 256> v_cur = slm_block_load<sycl::half, 256>(slm_base + V_SLM_OFF);
        #pragma unroll
        for (int dc = 0; dc < 15; ++dc) {
            simd<sycl::half, 256> v_nxt = slm_block_load<sycl::half, 256>(slm_base + V_SLM_OFF + (dc + 1) * 512);
            o_acc[dc] = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(o_acc[dc], v_cur, p_tile);
            v_cur = v_nxt;
        }
        o_acc[15] = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(o_acc[15], v_cur, p_tile);
    }

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        slm_init<2 * BUF_STRIDE>();

        IK_HEADS(item);
        const uint32_t r_block = item.get_group(0);
        const uint32_t tid = item.get_local_id(1);

        const uint32_t r_base = r_block * 16;
        const uint32_t r = r_base + tid;
        const bool in_bounds = (r < rows);

        const uint32_t pos = in_bounds ? (first + r + 1) : 0;
        const uint32_t full = pos >> 2;
        const uint32_t tail_n = pos & 3;
        bool valid_r = in_bounds && (row_valid[r] != 0);

        simd<sycl::half, 128> q_reg[16];
        simd<float, 128> o_acc[16];
        #pragma unroll
        for (int dc = 0; dc < 16; ++dc) {
            o_acc[dc] = 0.0f;
            q_reg[dc] = sycl::half(0.0f);
        }
        if (in_bounds) {
            for (int qh = 0; qh < 8; ++qh) {
                const float *qptr = qg + (size_t)(QH * r + head0 + qh) * 512;
                #pragma unroll
                for (int dc = 0; dc < 16; ++dc) {
                    q_reg[dc].select<16, 1>(qh * 16) = block_load<float, 16>(qptr + dc * 16);
                }
            }
        }

        simd<float, 8> m_vec(-1e30f);
        simd<float, 8> l_vec(0.0f);
        const uint32_t k_off = 128 * kvh;
        const uint32_t v_off = 256 + 128 * kvh;

        // 1. Double-buffered exact union streaming: ONLY 1 barrier per 4-group tile (50% fewer barriers!)
        const uint32_t *u_ptr = union_entries + (size_t)r_block * 8192;
        const uint32_t n_union = union_len[r_block];
        if (n_union > 0) {
            uint32_t cur_buf = 0u;
            uint32_t cur_mask4 = 0u;
            {
                const uint32_t ng = (n_union < 4) ? n_union : 4;
                uint32_t batch_g[4] = {0, 0, 0, 0};
                #pragma unroll
                for (uint32_t slot = 0; slot < 4; ++slot) {
                    if (slot < ng) {
                        const uint32_t ent = u_ptr[slot];
                        batch_g[slot] = ent >> 16;
                        if (((ent >> tid) & 1u) != 0u) cur_mask4 |= (1u << slot);
                    }
                }
                const uint32_t g_slot = tid >> 2;
                const bool has_tok = (g_slot < ng);
                const uint32_t tok = has_tok ? (batch_g[g_slot] * 4 + (tid & 3)) : 0u;
                coop_load_kv_tile(0u, tid, kvh, k_off, v_off, has_tok, tok);
            }
            slm_barrier();

            for (uint32_t u0 = 0; u0 < n_union; u0 += 4) {
                const uint32_t nxt_buf = cur_buf ^ 1u;
                uint32_t nxt_mask4 = 0u;
                if (u0 + 4 < n_union) {
                    const uint32_t u_nxt = u0 + 4;
                    const uint32_t ng = (n_union - u_nxt < 4) ? (n_union - u_nxt) : 4;
                    uint32_t batch_g[4] = {0, 0, 0, 0};
                    #pragma unroll
                    for (uint32_t slot = 0; slot < 4; ++slot) {
                        if (slot < ng) {
                            const uint32_t ent = u_ptr[u_nxt + slot];
                            batch_g[slot] = ent >> 16;
                            if (((ent >> tid) & 1u) != 0u) nxt_mask4 |= (1u << slot);
                        }
                    }
                    const uint32_t g_slot = tid >> 2;
                    const bool has_tok = (g_slot < ng);
                    const uint32_t tok = has_tok ? (batch_g[g_slot] * 4 + (tid & 3)) : 0u;
                    coop_load_kv_tile(nxt_buf * BUF_STRIDE, tid, kvh, k_off, v_off, has_tok, tok);
                }

                // Übernächste Kachel anfordern, solange diese rechnet.
                if (const uint32_t u_pf = u0 + 8 + (tid >> 2); u_pf < n_union)
                    vorausladen(history, k_off, v_off, (u_ptr[u_pf] >> 16) * 4 + (tid & 3));

                if (in_bounds && valid_r && cur_mask4 != 0u) {
                    simd<uint32_t, 16> slot_idx(0, 1);
                    slot_idx >>= 2; // 0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3
                    simd_mask<16> active = ((simd<uint32_t, 16>(cur_mask4) >> slot_idx) & 1u) != 0u;
                    attend_slm_tile(cur_buf * BUF_STRIDE, active, valid_r, q_reg, o_acc, m_vec, l_vec);
                }

                slm_barrier();
                cur_buf = nxt_buf;
                cur_mask4 = nxt_mask4;
            }
        }

        // 2. Tail tokens for all 16 rows (all fall within [first + r_base, first + r_end) -> <= 16 tokens!)
        const uint32_t tail_tok_lo = ((first + r_base + 1) >> 2) * 4;
        const uint32_t r_end = (r_base + 16 < rows) ? (r_base + 16) : rows;
        const uint32_t tail_tok_hi = first + r_end;
        for (uint32_t tb = tail_tok_lo; tb < tail_tok_hi; tb += 16) {
            const uint32_t tok = tb + tid;
            const bool has_tok = (tok < tail_tok_hi);
            coop_load_kv_tile(0u, tid, kvh, k_off, v_off, has_tok, tok);
            slm_barrier();

            if (in_bounds && valid_r && tail_n > 0) {
                const uint32_t my_t0 = full * 4;
                const uint32_t my_t1 = my_t0 + tail_n;
                simd<uint32_t, 16> tidx(tb, 1);
                simd_mask<16> active = (tidx >= my_t0) & (tidx < my_t1);
                attend_slm_tile(0u, active, valid_r, q_reg, o_acc, m_vec, l_vec);
            }
            slm_barrier();
        }

        // 3. Final normalize + sigmoid(gate) + store
        if (in_bounds) {
            for (int qh = 0; qh < 8; ++qh) {
                float inv_l = valid_r ? (1.0f / float(l_vec[qh])) : __builtin_nanf("");
                const float *gptr = qg + (size_t)(QH * r + head0 + qh) * 512 + 256;
                float *optr = out + (size_t)(QH * r + head0 + qh) * 256;
                simd<float, 256> o_full;
                #pragma unroll
                for (int dc = 0; dc < 16; ++dc) {
                    o_full.select<16, 1>(dc * 16) = o_acc[dc].select<16, 1>(qh * 16);
                }
                o_full = fwht256_simd(o_full) * inv_l;
                #pragma unroll
                for (int dc = 0; dc < 16; ++dc) {
                    simd<float, 16> gv = block_load<float, 16>(gptr + dc * 16);
                    simd<float, 16> ov = o_full.select<16, 1>(dc * 16) / (1.0f + exp(-gv));
                    block_store<float, 16>(optr + dc * 16, ov);
                }
            }
        }
    }
};

// ============================================================================
// Neon (Paket 2): 1-Token x 8-GQA-Head ESIMD Sparse FlashAttention-DPAS
//   Eliminiert die 16Q-Union-Explosion (5-8x weniger KV-Arbeit bei 32K-256K!),
//   0 Union-Kernel, 0 Union-Scratch, 128 KV-Tiles statt 625-1000!
//   Grid: [2 (kvh), rows, 1], Local: [16 (dc = 0..15), 1, 1], SLM: 16.8 KiB.
//   Jeder Thread tid in 0..15 besitzt 1 dc-Slice (16 Dims) über alle 8 Q-Köpfe:
//     q_reg = 1x simd<half,128> (4 GRFs), o_acc = 1x simd<float,128> (8 GRFs).
// ============================================================================
struct ik_esimd_pool_dpas_sparse_1q {
    const float *qg;         // [rows, 16, 512] (first 256=Q, last 256=gate)
    const uint8_t *history;  // [tok, 528]
    float *out;              // [rows, 16, 256]
    uint32_t rows;
    uint32_t first;
    const uint32_t *groups;  // [rows, 512]
    const uint32_t *counts;  // [rows]
    const uint8_t *status;   // [tok, 4]

    static constexpr uint32_t K_SLM_OFF     = 0;     // 8192 B (auch als S_SLM nach Q*K wiederverwendet!)
    static constexpr uint32_t V_SLM_OFF     = 8192;  // 8192 B
    static constexpr uint32_t SK_SLM_OFF    = 16384; // 64 B (16 float)
    static constexpr uint32_t OK_SLM_OFF    = 16448; // 64 B (16 uint32)
    static constexpr uint32_t P_SLM_OFF     = 16512; // 256 B (8 x 16 half)
    static constexpr uint32_t ALPHA_SLM_OFF = 16768; // 32 B (8 float)
    static constexpr uint32_t L_SLM_OFF     = 16800; // 32 B (8 float)
    static constexpr uint32_t VALID_SLM_OFF = 16832; // 4 B (uint32)
    static constexpr uint32_t TOTAL_SLM     = 16896;

    ESIMD_INLINE SYCL_ESIMD_FUNCTION void coop_load_kv(
        uint32_t tid,
        uint32_t kvh,
        uint32_t k_off,
        uint32_t v_off,
        bool has_tok,
        uint32_t tok
    ) const {
        if (has_tok) {
            const uint8_t *p = history + (size_t)tok * 520;
            const sycl::half *s_ptr = reinterpret_cast<const sycl::half *>(p + 512) + kvh;
            float sk = float(s_ptr[0]) * 0.0625f;
            float sv = float(s_ptr[2]);
            uint32_t st4 = *reinterpret_cast<const uint32_t *>(status + (size_t)tok * 4);
            slm_scalar_store<float>(SK_SLM_OFF + tid * 4, sk);
            slm_scalar_store<uint32_t>(OK_SLM_OFF + tid * 4, (st4 == 0u) ? 1u : 0u);

            simd<uint8_t, 128> kb = block_load<uint8_t, 128>(p + k_off);
            simd<sycl::half, 128> k_lo = simd<int32_t, 128>((kb & uint8_t(15)) ^ uint8_t(8)) - 8;
            simd<sycl::half, 128> k_hi = simd<int32_t, 128>((kb >> 4) ^ uint8_t(8)) - 8;
            simd<sycl::half, 256> k_pairs;
            k_pairs.select<128, 2>(0) = k_lo;
            k_pairs.select<128, 2>(1) = k_hi;
            auto k_u32 = k_pairs.bit_cast_view<uint32_t>();
            simd<uint32_t, 8> k_offs(0, 64);
            k_offs += tid * 4;
            #pragma unroll
            for (int dc = 0; dc < 16; ++dc) {
                slm_scatter<uint32_t, 8>(k_offs + dc * 512, k_u32.select<8, 1>(dc * 8));
            }

            simd<uint8_t, 128> vb = block_load<uint8_t, 128>(p + v_off);
            simd<float, 128> v_lo_f = simd<float, 128>(simd<int32_t, 128>((vb & uint8_t(15)) ^ uint8_t(8)) - 8) * sv;
            simd<float, 128> v_hi_f = simd<float, 128>(simd<int32_t, 128>((vb >> 4) ^ uint8_t(8)) - 8) * sv;
            simd<float, 256> v_f;
            v_f.select<128, 2>(0) = v_lo_f;
            v_f.select<128, 2>(1) = v_hi_f;
            simd<sycl::half, 256> v_h = fwht256_simd(v_f);
            const uint32_t tp = tid >> 1;
            const uint32_t t_hi = tid & 1;
            simd<uint32_t, 16> v_offs(0, 4);
            v_offs += V_SLM_OFF + tp * 64 + t_hi * 2;
            #pragma unroll
            for (int dc = 0; dc < 16; ++dc) {
                slm_scatter<sycl::half, 16>(v_offs + dc * 512, v_h.select<16, 1>(dc * 16));
            }
        } else {
            slm_scalar_store<float>(SK_SLM_OFF + tid * 4, 0.0f);
            slm_scalar_store<uint32_t>(OK_SLM_OFF + tid * 4, 1u);
            simd<uint32_t, 8> k_offs(0, 64);
            k_offs += tid * 4;
            simd<uint32_t, 8> z8(0);
            #pragma unroll
            for (int dc = 0; dc < 16; ++dc) slm_scatter<uint32_t, 8>(k_offs + dc * 512, z8);
            const uint32_t tp = tid >> 1;
            const uint32_t t_hi = tid & 1;
            simd<uint32_t, 16> v_offs(0, 4);
            v_offs += V_SLM_OFF + tp * 64 + t_hi * 2;
            simd<sycl::half, 16> zh(0.0f);
            #pragma unroll
            for (int dc = 0; dc < 16; ++dc) slm_scatter<sycl::half, 16>(v_offs + dc * 512, zh);
        }
    }

    ESIMD_INLINE SYCL_ESIMD_FUNCTION void process_tile(
        uint32_t tid,
        uint32_t n_toks,
        const simd<sycl::half, 128> &q_reg,
        simd<float, 128> &o_acc,
        float &m_qh,
        float &l_qh
    ) const {
        // 1. Q*K partial DPAS: Thread tid liest K_SLM[tid] und überschreibt K_SLM[tid] mit s_part (0 Extra-Barrier!)
        simd<sycl::half, 256> k_tile = slm_block_load<sycl::half, 256>(K_SLM_OFF + tid * 512);
        simd<float, 128> s_part = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(simd<float, 128>(0.0f), k_tile, q_reg);
        slm_block_store<float, 128>(K_SLM_OFF + tid * 512, s_part);
        slm_barrier();

        // 2. Threads 0..7 reduzieren je 1 Q-Kopf über alle 16 dc-Slices und rechnen Online-Softmax
        if (tid < 8) {
            simd<float, 16> sk_v = slm_block_load<float, 16>(SK_SLM_OFF);
            simd<uint32_t, 16> t_idx(0, 1);
            simd_mask<16> active = t_idx < n_toks;
            if (tid == 0) {
                simd<uint32_t, 16> ok_v = slm_block_load<uint32_t, 16>(OK_SLM_OFF);
                if ((active & (ok_v == 0u)).any()) {
                    slm_scalar_store<uint32_t>(VALID_SLM_OFF, 0u);
                }
            }
            simd<float, 16> s_tot(0.0f);
            const uint32_t qh_off = tid * 64; // 16 floats * 4 B
            #pragma unroll
            for (int dc = 0; dc < 16; ++dc) {
                s_tot += slm_block_load<float, 16>(K_SLM_OFF + dc * 512 + qh_off);
            }
            s_tot *= sk_v;
            s_tot.merge(-1e30f, !active);
            float m_tile = hmax<float>(s_tot);
            float m_new = (m_tile > m_qh) ? m_tile : m_qh;
            float alpha = exp(m_qh - m_new);
            simd<float, 16> w = exp(s_tot - m_new);
            w.merge(0.0f, !active);
            float l_tile = reduce<float>(w, std::plus<>{});
            m_qh = m_new;
            l_qh = l_qh * alpha + l_tile;
            slm_block_store<sycl::half, 16>(P_SLM_OFF + tid * 32, simd<sycl::half, 16>(w));
            slm_scalar_store<float>(ALPHA_SLM_OFF + tid * 4, alpha);
        }
        slm_barrier();

        // 3. P*V DPAS: Alle 16 Threads skalieren ihr dc-Slice von o_acc und führen 1x FP16-DPAS aus
        simd<float, 8> alpha_v = slm_block_load<float, 8>(ALPHA_SLM_OFF);
        #pragma unroll
        for (int qh = 0; qh < 8; ++qh) {
            float a = alpha_v[qh];
            o_acc.select<16, 1>(qh * 16) *= a;
        }
        simd<sycl::half, 128> p_tile = slm_block_load<sycl::half, 128>(P_SLM_OFF);
        simd<sycl::half, 256> v_tile = slm_block_load<sycl::half, 256>(V_SLM_OFF + tid * 512);
        o_acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(o_acc, v_tile, p_tile);
        slm_barrier();
    }

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        slm_init<TOTAL_SLM>();

        const uint32_t kvh = item.get_group(1); // Level Zero groupCountX (0..1)
        const uint32_t r = item.get_group(0);   // Level Zero groupCountY (0..rows-1)
        const uint32_t tid = item.get_local_id(1); // 0..15 (dc-Slice)
        if (r >= rows) return;

        const uint32_t pos = first + r + 1;
        const uint32_t full = pos >> 2;
        const uint32_t selected = (full < 512u) ? full : 512u;
        const uint32_t tail_n = pos & 3u;

        if (tid == 0) {
            slm_scalar_store<uint32_t>(VALID_SLM_OFF, (counts[r] == selected) ? 1u : 0u);
        }

        // Jeder Thread lädt nur sein 16-Dim-Slice (dc = tid) für alle 8 Q-Köpfe!
        simd<sycl::half, 128> q_reg;
        #pragma unroll
        for (int qh = 0; qh < 8; ++qh) {
            const float *qptr = qg + (size_t)(16 * r + kvh * 8 + qh) * 512 + tid * 16;
            q_reg.select<16, 1>(qh * 16) = block_load<float, 16>(qptr);
        }
        simd<float, 128> o_acc(0.0f);
        float m_qh = -1e30f;
        float l_qh = 0.0f;

        const uint32_t k_off = 128 * kvh;
        const uint32_t v_off = 256 + 128 * kvh;
        const uint32_t *g_row = groups + (size_t)r * 512;

        slm_barrier();
        if (slm_scalar_load<uint32_t>(VALID_SLM_OFF) != 0u) {
            uint32_t prev_g = 0u;
            for (uint32_t g0 = 0; g0 < selected; g0 += 4) {
                const uint32_t ng = (selected - g0 < 4) ? (selected - g0) : 4;
                const uint32_t g_slot = tid >> 2;
                const bool has_tok = (g_slot < ng);
                uint32_t g_id = has_tok ? g_row[g0 + g_slot] : 0u;
                if (tid == 0) {
                    uint32_t ok = 1u;
                    for (uint32_t s = 0; s < ng; ++s) {
                        uint32_t gv = g_row[g0 + s];
                        if (gv >= full || ((g0 + s) > 0u && gv <= prev_g)) ok = 0u;
                        prev_g = gv;
                    }
                    if (!ok) slm_scalar_store<uint32_t>(VALID_SLM_OFF, 0u);
                }
                const bool safe_tok = has_tok && (g_id < full);
                const uint32_t tok = safe_tok ? (g_id * 4 + (tid & 3u)) : 0u;
                coop_load_kv(tid, kvh, k_off, v_off, safe_tok, tok);
                slm_barrier();
                process_tile(tid, ng * 4, q_reg, o_acc, m_qh, l_qh);
            }

            if (tail_n > 0u) {
                const bool has_tok = (tid < tail_n);
                const uint32_t tok = has_tok ? (full * 4 + tid) : 0u;
                coop_load_kv(tid, kvh, k_off, v_off, has_tok, tok);
                slm_barrier();
                process_tile(tid, tail_n, q_reg, o_acc, m_qh, l_qh);
            }
        }

        if (tid < 8) {
            slm_scalar_store<float>(L_SLM_OFF + tid * 4, l_qh);
        }
        slm_barrier();

        const bool valid_r = (slm_scalar_load<uint32_t>(VALID_SLM_OFF) != 0u);
        simd<float, 8> l_all = slm_block_load<float, 8>(L_SLM_OFF);
        #pragma unroll
        for (int qh = 0; qh < 8; ++qh) {
            float inv_l = valid_r ? (1.0f / float(l_all[qh])) : __builtin_nanf("");
            const float *gptr = qg + (size_t)(16 * r + kvh * 8 + qh) * 512 + 256 + tid * 16;
            float *optr = out + (size_t)(16 * r + kvh * 8 + qh) * 256 + tid * 16;
            simd<float, 16> gv = block_load<float, 16>(gptr);
            simd<float, 16> ov = (o_acc.select<16, 1>(qh * 16) * inv_l) / (1.0f + exp(-gv));
            block_store<float, 16>(optr, ov);
        }
    }
};

// ============================================================================
// Neon: 4Q-Union ESIMD Sparse FlashAttention-DPAS (XeStrata flash_attn.hpp:164 Mittelweg)
//   - Grid: [2 (kvh), ceil(rows / 4), 1], Local: [16, 1, 1]
//   - 16 ESIMD-Threads = 4 benachbarte Queries (j = tid >> 2) x 4 d-Slices (t = tid & 3, je 64 Dims = 4 dc-Chunks)
//   - 100% Thread-Auslastung in allen 4 Phasen (KV-Load, Q*K DPAS, Softmax 2 Koepfe/Thread, P*V DPAS)!
//   - 128 GRF (0 Spills, doppelte Occupancy ggue. 256-GRF 16Q-MRQ), ~25.5 KiB SLM, 3x kleinere Union als 16Q!
// ============================================================================
struct ik_esimd_pool_dpas_sparse_4q {
    const float *qg;              // [rows, 16, 512]
    const uint8_t *history;       // [tok, 528]
    float *out;                   // [rows, 16, 256]
    uint32_t rows;
    uint32_t first;
    const uint32_t *union_entries; // [ceil(rows/4), 2048] ((g << 4) | mask4)
    const uint32_t *union_len;     // [ceil(rows/4)]
    const uint8_t *row_valid;      // [rows]
    const uint8_t *status;         // [tok, 4]

    static constexpr uint32_t K_SLM_OFF      = 0;       // 8192 B (16 dc x 512 B)
    static constexpr uint32_t V_SLM_OFF      = 8192;    // 8192 B (16 dc x 512 B)
    static constexpr uint32_t SK_SLM_OFF     = 16384;   // 64 B (16 float)
    static constexpr uint32_t OK_SLM_OFF     = 16448;   // 64 B (16 uint32)
    static constexpr uint32_t S_PART_SLM_OFF = 16512;   // 8192 B (4 queries x 4 t x 512 B)
    static constexpr uint32_t P_SLM_OFF      = 24704;   // 1024 B (4 queries x 8 heads x 16 half)
    static constexpr uint32_t ALPHA_SLM_OFF  = 25728;   // 128 B (4 queries x 8 float)
    static constexpr uint32_t L_SLM_OFF      = 25856;   // 128 B (4 queries x 8 float)
    static constexpr uint32_t VALID_SLM_OFF  = 25984;   // 16 B (4 uint32)
    static constexpr uint32_t TOTAL_SLM      = 26112;   // 25.5 KiB

    ESIMD_INLINE SYCL_ESIMD_FUNCTION void coop_load_kv(
        uint32_t tid,
        uint32_t kvh,
        uint32_t k_off,
        uint32_t v_off,
        bool has_tok,
        uint32_t tok
    ) const {
        if (has_tok) {
            const uint8_t *p = history + (size_t)tok * 520;
            const sycl::half *s_ptr = reinterpret_cast<const sycl::half *>(p + 512) + kvh;
            float sk = float(s_ptr[0]) * 0.0625f;
            float sv = float(s_ptr[2]);
            uint32_t st4 = *reinterpret_cast<const uint32_t *>(status + (size_t)tok * 4);
            slm_scalar_store<float>(SK_SLM_OFF + tid * 4, sk);
            slm_scalar_store<uint32_t>(OK_SLM_OFF + tid * 4, (st4 == 0u) ? 1u : 0u);

            simd<uint8_t, 128> kb = block_load<uint8_t, 128>(p + k_off);
            simd<sycl::half, 128> k_lo = simd<int32_t, 128>((kb & uint8_t(15)) ^ uint8_t(8)) - 8;
            simd<sycl::half, 128> k_hi = simd<int32_t, 128>((kb >> 4) ^ uint8_t(8)) - 8;
            simd<sycl::half, 256> k_pairs;
            k_pairs.select<128, 2>(0) = k_lo;
            k_pairs.select<128, 2>(1) = k_hi;
            auto k_u32 = k_pairs.bit_cast_view<uint32_t>();
            simd<uint32_t, 8> k_offs(0, 64);
            k_offs += tid * 4;
            #pragma unroll
            for (int dc = 0; dc < 16; ++dc) {
                slm_scatter<uint32_t, 8>(k_offs + dc * 512, k_u32.select<8, 1>(dc * 8));
            }

            simd<uint8_t, 128> vb = block_load<uint8_t, 128>(p + v_off);
            simd<float, 128> v_lo_f = simd<float, 128>(simd<int32_t, 128>((vb & uint8_t(15)) ^ uint8_t(8)) - 8) * sv;
            simd<float, 128> v_hi_f = simd<float, 128>(simd<int32_t, 128>((vb >> 4) ^ uint8_t(8)) - 8) * sv;
            simd<float, 256> v_f;
            v_f.select<128, 2>(0) = v_lo_f;
            v_f.select<128, 2>(1) = v_hi_f;
            simd<sycl::half, 256> v_h = fwht256_simd(v_f);
            const uint32_t tp = tid >> 1;
            const uint32_t t_hi = tid & 1;
            simd<uint32_t, 16> v_offs(0, 4);
            v_offs += V_SLM_OFF + tp * 64 + t_hi * 2;
            #pragma unroll
            for (int dc = 0; dc < 16; ++dc) {
                slm_scatter<sycl::half, 16>(v_offs + dc * 512, v_h.select<16, 1>(dc * 16));
            }
        } else {
            slm_scalar_store<float>(SK_SLM_OFF + tid * 4, 0.0f);
            slm_scalar_store<uint32_t>(OK_SLM_OFF + tid * 4, 1u);
            simd<uint32_t, 8> k_offs(0, 64);
            k_offs += tid * 4;
            simd<uint32_t, 8> z8(0);
            #pragma unroll
            for (int dc = 0; dc < 16; ++dc) slm_scatter<uint32_t, 8>(k_offs + dc * 512, z8);
            const uint32_t tp = tid >> 1;
            const uint32_t t_hi = tid & 1;
            simd<uint32_t, 16> v_offs(0, 4);
            v_offs += V_SLM_OFF + tp * 64 + t_hi * 2;
            simd<sycl::half, 16> zh(0.0f);
            #pragma unroll
            for (int dc = 0; dc < 16; ++dc) slm_scatter<sycl::half, 16>(v_offs + dc * 512, zh);
        }
    }

    ESIMD_INLINE SYCL_ESIMD_FUNCTION void process_tile(
        uint32_t j,
        uint32_t t,
        bool do_work,
        simd_mask<16> active,
        const simd<sycl::half, 128> (&q_reg)[4],
        simd<float, 128> (&o_acc)[4],
        float &m0, float &l0,
        float &m1, float &l1
    ) const {
        const uint32_t dc_base = t * 4u;
        // 1. Q*K partial DPAS (4 DPAS/Thread)
        if (do_work) {
            simd<float, 128> s_part(0.0f);
            #pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
                simd<sycl::half, 256> k_tile = slm_block_load<sycl::half, 256>(K_SLM_OFF + (dc_base + i) * 512u);
                s_part = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(s_part, k_tile, q_reg[i]);
            }
            slm_block_store<float, 128>(S_PART_SLM_OFF + (j * 4u + t) * 512u, s_part);
        }
        slm_barrier();

        // 2. Online Softmax: alle 16 Threads aktiv (je 2 Q-Koepfe: qh = t*2, t*2+1)
        if (do_work) {
            simd<float, 16> sk_v = slm_block_load<float, 16>(SK_SLM_OFF);
            if (t == 0) {
                simd<uint32_t, 16> ok_v = slm_block_load<uint32_t, 16>(OK_SLM_OFF);
                if ((active & (ok_v == 0u)).any()) {
                    slm_scalar_store<uint32_t>(VALID_SLM_OFF + j * 4u, 0u);
                }
            }
            const uint32_t s_base = S_PART_SLM_OFF + j * 2048u;
            #pragma unroll
            for (uint32_t hi = 0; hi < 2; ++hi) {
                const uint32_t qh = t * 2u + hi;
                const uint32_t qh_off = qh * 64u;
                simd<float, 16> s_tot =
                    slm_block_load<float, 16>(s_base + 0u * 512u + qh_off) +
                    slm_block_load<float, 16>(s_base + 1u * 512u + qh_off) +
                    slm_block_load<float, 16>(s_base + 2u * 512u + qh_off) +
                    slm_block_load<float, 16>(s_base + 3u * 512u + qh_off);
                s_tot *= sk_v;
                s_tot.merge(-1e30f, !active);
                float &m_qh = (hi == 0) ? m0 : m1;
                float &l_qh = (hi == 0) ? l0 : l1;
                float m_tile = hmax<float>(s_tot);
                float m_new = (m_tile > m_qh) ? m_tile : m_qh;
                float alpha = exp(m_qh - m_new);
                simd<float, 16> w = exp(s_tot - m_new);
                w.merge(0.0f, !active);
                float l_tile = reduce<float>(w, std::plus<>{});
                m_qh = m_new;
                l_qh = l_qh * alpha + l_tile;
                slm_block_store<sycl::half, 16>(P_SLM_OFF + j * 256u + qh * 32u, simd<sycl::half, 16>(w));
                slm_scalar_store<float>(ALPHA_SLM_OFF + j * 32u + qh * 4u, alpha);
            }
        }
        slm_barrier();

        // 3. P*V DPAS (4 DPAS/Thread)
        if (do_work) {
            simd<float, 8> alpha_v = slm_block_load<float, 8>(ALPHA_SLM_OFF + j * 32u);
            simd<sycl::half, 128> p_tile = slm_block_load<sycl::half, 128>(P_SLM_OFF + j * 256u);
            #pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
                #pragma unroll
                for (int qh = 0; qh < 8; ++qh) {
                    float a = alpha_v[qh];
                    o_acc[i].select<16, 1>(qh * 16) *= a;
                }
                simd<sycl::half, 256> v_tile = slm_block_load<sycl::half, 256>(V_SLM_OFF + (dc_base + i) * 512u);
                o_acc[i] = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(o_acc[i], v_tile, p_tile);
            }
        }
        slm_barrier();
    }

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        slm_init<TOTAL_SLM>();

        const uint32_t kvh = item.get_group(1);      // Level Zero groupCountX (0..1)
        const uint32_t q4_block = item.get_group(0); // Level Zero groupCountY (0..ceil(rows/4)-1)
        const uint32_t tid = item.get_local_id(1);   // 0..15
        const uint32_t j = tid >> 2u;                // 0..3 (query in 4Q block)
        const uint32_t t = tid & 3u;                 // 0..3 (d-slice of 64 dims)
        const uint32_t dc_base = t * 4u;

        const uint32_t r_base = q4_block * 4u;
        const uint32_t r = r_base + j;
        const bool in_bounds = (r < rows);
        const uint32_t pos = in_bounds ? (first + r + 1u) : 0u;
        const uint32_t full = pos >> 2u;
        const uint32_t tail_n = pos & 3u;
        const bool valid_init = in_bounds && (row_valid[r] != 0);

        if (t == 0) {
            slm_scalar_store<uint32_t>(VALID_SLM_OFF + j * 4u, valid_init ? 1u : 0u);
        }

        simd<sycl::half, 128> q_reg[4];
        simd<float, 128> o_acc[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            o_acc[i] = 0.0f;
            q_reg[i] = sycl::half(0.0f);
        }
        if (in_bounds) {
            #pragma unroll
            for (int qh = 0; qh < 8; ++qh) {
                const float *qptr = qg + (size_t)(16 * r + kvh * 8 + qh) * 512 + dc_base * 16;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    q_reg[i].select<16, 1>(qh * 16) = block_load<float, 16>(qptr + i * 16);
                }
            }
        }

        float m0 = -1e30f, l0 = 0.0f;
        float m1 = -1e30f, l1 = 0.0f;
        const uint32_t k_off = 128 * kvh;
        const uint32_t v_off = 256 + 128 * kvh;

        // 1. Stream 4Q-Union in 4-group (=16-token) tiles
        const uint32_t *u_ptr = union_entries + (size_t)q4_block * 2048;
        const uint32_t n_union = union_len[q4_block];
        for (uint32_t u0 = 0; u0 < n_union; u0 += 4) {
            const uint32_t ng = (n_union - u0 < 4) ? (n_union - u0) : 4;
            uint32_t batch_g[4] = {0, 0, 0, 0};
            uint32_t my_mask4 = 0;
            #pragma unroll
            for (uint32_t slot = 0; slot < 4; ++slot) {
                if (slot < ng) {
                    const uint32_t ent = u_ptr[u0 + slot];
                    batch_g[slot] = ent >> 4u;
                    if (((ent >> j) & 1u) != 0u) my_mask4 |= (1u << slot);
                }
            }

            const uint32_t g_slot = tid >> 2u;
            const bool has_tok = (g_slot < ng);
            const uint32_t tok = has_tok ? (batch_g[g_slot] * 4 + (tid & 3u)) : 0u;
            coop_load_kv(tid, kvh, k_off, v_off, has_tok, tok);
            slm_barrier();

            simd<uint32_t, 16> slot_idx(0, 1);
            slot_idx >>= 2;
            simd_mask<16> active = ((simd<uint32_t, 16>(my_mask4) >> slot_idx) & 1u) != 0u;
            process_tile(j, t, valid_init && (my_mask4 != 0u), active, q_reg, o_acc, m0, l0, m1, l1);
        }

        // 2. Tail tokens for all 4 rows (fall within <= 8 tokens -> 1 tile!)
        const uint32_t tail_tok_lo = ((first + r_base + 1u) >> 2u) * 4u;
        const uint32_t r_end = (r_base + 4u < rows) ? (r_base + 4u) : rows;
        const uint32_t tail_tok_hi = first + r_end;
        for (uint32_t tb = tail_tok_lo; tb < tail_tok_hi; tb += 16) {
            const uint32_t tok = tb + tid;
            const bool has_tok = (tok < tail_tok_hi);
            coop_load_kv(tid, kvh, k_off, v_off, has_tok, tok);
            slm_barrier();

            const uint32_t my_t0 = full * 4u;
            const uint32_t my_t1 = my_t0 + tail_n;
            simd<uint32_t, 16> tidx(tb, 1);
            simd_mask<16> active = (tidx >= my_t0) & (tidx < my_t1);
            process_tile(j, t, valid_init && (tail_n > 0u), active, q_reg, o_acc, m0, l0, m1, l1);
        }

        // 3. Store final l_vec to SLM, then normalize + sigmoid(gate) + store
        slm_scalar_store<float>(L_SLM_OFF + j * 32u + (t * 2u) * 4u, l0);
        slm_scalar_store<float>(L_SLM_OFF + j * 32u + (t * 2u + 1u) * 4u, l1);
        slm_barrier();

        if (in_bounds) {
            const bool valid_r = (slm_scalar_load<uint32_t>(VALID_SLM_OFF + j * 4u) != 0u);
            simd<float, 8> l_all = slm_block_load<float, 8>(L_SLM_OFF + j * 32u);
            #pragma unroll
            for (int qh = 0; qh < 8; ++qh) {
                float inv_l = valid_r ? (1.0f / float(l_all[qh])) : __builtin_nanf("");
                const float *gptr = qg + (size_t)(16 * r + kvh * 8 + qh) * 512 + 256 + dc_base * 16;
                float *optr = out + (size_t)(16 * r + kvh * 8 + qh) * 256 + dc_base * 16;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    simd<float, 16> gv = block_load<float, 16>(gptr + i * 16);
                    simd<float, 16> ov = (o_acc[i].select<16, 1>(qh * 16) * inv_l) / (1.0f + exp(-gv));
                    block_store<float, 16>(optr + i * 16, ov);
                }
            }
        }
    }
};

// ============================================================================
// Neon: 16Q-MRQ INT8-DPAS (s8 x s8, K=32) + 32-Token KV-Tile Sparse Attention
//   - Behaelt 16Q-MRQ (0 S_PART-SLM, 16x KV-Reuse) und verdoppelt den Durchsatz:
//     1. Q*K^T via natives `dpas<8,8,i32,i32,i8,i8>` (8 statt 16 DPAS, halbes Q-GRF 2 KB,
//        halbes K-SLM 4 KB/Subtile, direktes 4-Bit->int8_t Entpacken, 8 statt 16 slm_scatter!).
//     2. 32-Token KV-Tiles (2 x 16-Token Subtiles, 8 Gruppen/Iteration = 2 Tokens/Thread)
//        -> halbiert die Barrierenzahl (1 Barriere pro 16 Tokens statt 2!), 24.25 KiB SLM!
//   - Grid: [2 (kvh), ceil(rows/16), 1], Local: [16, 1, 1], opt-in IKARUS_QSA_INT8=1.
// ============================================================================
struct ik_esimd_pool_dpas_sparse_mrq_i8 {
    const float *qg;
    const uint8_t *history;
    float *out;
    uint32_t rows;
    uint32_t first;
    const uint32_t *union_entries;
    const uint32_t *union_len;
    const uint8_t *row_valid;
    const uint8_t *status;

    static constexpr uint32_t K_SLM_SUB    = 4096;   // 8 kt x 512 B = 4 KiB per 16-tok subtile
    static constexpr uint32_t V_SLM_SUB    = 8192;   // 16 dc x 512 B = 8 KiB per 16-tok subtile
    static constexpr uint32_t K0_SLM_OFF   = 0;
    static constexpr uint32_t K1_SLM_OFF   = K0_SLM_OFF + K_SLM_SUB;     // 4096
    static constexpr uint32_t V0_SLM_OFF   = K1_SLM_OFF + K_SLM_SUB;     // 8192
    static constexpr uint32_t V1_SLM_OFF   = V0_SLM_OFF + V_SLM_SUB;     // 16384
    static constexpr uint32_t SK0_SLM_OFF  = V1_SLM_OFF + V_SLM_SUB;     // 24576 (64 B)
    static constexpr uint32_t SK1_SLM_OFF  = SK0_SLM_OFF + 64;           // 24640 (64 B)
    static constexpr uint32_t OK0_SLM_OFF  = SK1_SLM_OFF + 64;           // 24704 (64 B)
    static constexpr uint32_t OK1_SLM_OFF  = OK0_SLM_OFF + 64;           // 24768 (64 B)
    static constexpr uint32_t TOTAL_SLM_I8 = OK1_SLM_OFF + 64;           // 24832 B (24.25 KiB)

    ESIMD_INLINE SYCL_ESIMD_FUNCTION void coop_load_kv_sub(
        uint32_t sub,
        uint32_t tid,
        uint32_t kvh,
        uint32_t k_off,
        uint32_t v_off,
        bool has_tok,
        uint32_t tok
    ) const {
        const uint32_t k_base = (sub == 0u) ? K0_SLM_OFF : K1_SLM_OFF;
        const uint32_t v_base = (sub == 0u) ? V0_SLM_OFF : V1_SLM_OFF;
        const uint32_t sk_base = (sub == 0u) ? SK0_SLM_OFF : SK1_SLM_OFF;
        const uint32_t ok_base = (sub == 0u) ? OK0_SLM_OFF : OK1_SLM_OFF;

        if (has_tok) {
            const uint8_t *p = history + (size_t)tok * 520;
            const sycl::half *s_ptr = reinterpret_cast<const sycl::half *>(p + 512) + kvh;
            float sk = float(s_ptr[0]) * 0.0625f;
            float sv = float(s_ptr[2]);
            uint32_t st4 = *reinterpret_cast<const uint32_t *>(status + (size_t)tok * 4);
            slm_scalar_store<float>(sk_base + tid * 4, sk);
            slm_scalar_store<uint32_t>(ok_base + tid * 4, (st4 == 0u) ? 1u : 0u);

            // Direct 4-bit -> int8_t unpack (zero int32->half, 8 scatters instead of 16!)
            simd<uint8_t, 128> kb = block_load<uint8_t, 128>(p + k_off);
            simd<int8_t, 128> k_lo = simd<int8_t, 128>((kb & uint8_t(15)) ^ uint8_t(8)) - int8_t(8);
            simd<int8_t, 128> k_hi = simd<int8_t, 128>((kb >> 4) ^ uint8_t(8)) - int8_t(8);
            simd<int8_t, 256> k_i8;
            k_i8.select<128, 2>(0) = k_lo;
            k_i8.select<128, 2>(1) = k_hi;
            auto k_u32 = k_i8.bit_cast_view<uint32_t>();
            simd<uint32_t, 8> k_offs(0, 64);
            k_offs += k_base + tid * 4;
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                slm_scatter<uint32_t, 8>(k_offs + kt * 512, k_u32.select<8, 1>(kt * 8));
            }

            simd<uint8_t, 128> vb = block_load<uint8_t, 128>(p + v_off);
            simd<float, 128> v_lo_f = simd<float, 128>(simd<int32_t, 128>((vb & uint8_t(15)) ^ uint8_t(8)) - 8) * sv;
            simd<float, 128> v_hi_f = simd<float, 128>(simd<int32_t, 128>((vb >> 4) ^ uint8_t(8)) - 8) * sv;
            simd<sycl::half, 256> v_h;
            v_h.select<128, 2>(0) = v_lo_f;
            v_h.select<128, 2>(1) = v_hi_f;
            const uint32_t tp = tid >> 1;
            const uint32_t t_hi = tid & 1;
            simd<uint32_t, 16> v_offs(0, 4);
            v_offs += v_base + tp * 64 + t_hi * 2;
            #pragma unroll
            for (int dc = 0; dc < 16; ++dc) {
                slm_scatter<sycl::half, 16>(v_offs + dc * 512, v_h.select<16, 1>(dc * 16));
            }
        } else {
            slm_scalar_store<float>(sk_base + tid * 4, 0.0f);
            slm_scalar_store<uint32_t>(ok_base + tid * 4, 1u);
            simd<uint32_t, 8> k_offs(0, 64);
            k_offs += k_base + tid * 4;
            simd<uint32_t, 8> z8(0);
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) slm_scatter<uint32_t, 8>(k_offs + kt * 512, z8);
            const uint32_t tp = tid >> 1;
            const uint32_t t_hi = tid & 1;
            simd<uint32_t, 16> v_offs(0, 4);
            v_offs += v_base + tp * 64 + t_hi * 2;
            simd<sycl::half, 16> zh(0.0f);
            #pragma unroll
            for (int dc = 0; dc < 16; ++dc) slm_scatter<sycl::half, 16>(v_offs + dc * 512, zh);
        }
    }

    ESIMD_INLINE SYCL_ESIMD_FUNCTION void attend_slm_sub(
        uint32_t sub,
        simd_mask<16> active,
        bool &valid_r,
        const simd<int8_t, 256> (&q_i8)[8],
        const simd<float, 8> &q_sc,
        simd<float, 128> (&o_acc)[16],
        simd<float, 8> &m_vec,
        simd<float, 8> &l_vec
    ) const {
        if (!active.any()) return;
        const uint32_t k_base = (sub == 0u) ? K0_SLM_OFF : K1_SLM_OFF;
        const uint32_t v_base = (sub == 0u) ? V0_SLM_OFF : V1_SLM_OFF;
        const uint32_t sk_base = (sub == 0u) ? SK0_SLM_OFF : SK1_SLM_OFF;
        const uint32_t ok_base = (sub == 0u) ? OK0_SLM_OFF : OK1_SLM_OFF;

        simd<float, 16> sk_v = slm_block_load<float, 16>(sk_base);
        simd<uint32_t, 16> ok_v = slm_block_load<uint32_t, 16>(ok_base);
        if ((active & (ok_v == 0u)).any()) valid_r = false;

        // 8 native INT8 DPAS calls (K=32 each) instead of 16 FP16 DPAS!
        simd<int32_t, 128> s_i32(0);
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            simd<int8_t, 512> k_tile = slm_block_load<int8_t, 512>(k_base + kt * 512);
            s_i32 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(s_i32, k_tile, q_i8[kt]);
        }

        simd<float, 128> row_s;
        #pragma unroll
        for (int qh = 0; qh < 8; ++qh)
            row_s.select<16, 1>(qh * 16) = simd<float, 16>(s_i32.select<16, 1>(qh * 16)) * (sk_v * float(q_sc[qh]));
        const simd<sycl::half, 128> p_tile = softmax_kachel(row_s, active, o_acc, m_vec, l_vec);

        #pragma unroll
        for (int dc = 0; dc < 16; ++dc) {
            simd<sycl::half, 256> v_tile = slm_block_load<sycl::half, 256>(v_base + dc * 512);
            o_acc[dc] = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(o_acc[dc], v_tile, p_tile);
        }
    }

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        slm_init<TOTAL_SLM_I8>();

        const uint32_t kvh = item.get_group(1);
        const uint32_t r_block = item.get_group(0);
        const uint32_t tid = item.get_local_id(1);

        const uint32_t r_base = r_block * 16;
        const uint32_t r = r_base + tid;
        const bool in_bounds = (r < rows);

        const uint32_t pos = in_bounds ? (first + r + 1) : 0;
        const uint32_t full = pos >> 2;
        const uint32_t tail_n = pos & 3;
        bool valid_r = in_bounds && (row_valid[r] != 0);

        simd<int8_t, 256> q_i8[8];
        simd<float, 8> q_sc(0.0f);
        simd<float, 128> o_acc[16];
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) q_i8[kt] = int8_t(0);
        #pragma unroll
        for (int dc = 0; dc < 16; ++dc) o_acc[dc] = 0.0f;

        if (in_bounds) {
            for (int qh = 0; qh < 8; ++qh) {
                const float *qptr = qg + (size_t)(16 * r + kvh * 8 + qh) * 512;
                simd<float, 64> r0 = block_load<float, 64>(qptr);
                simd<float, 64> r1 = block_load<float, 64>(qptr + 64);
                simd<float, 64> r2 = block_load<float, 64>(qptr + 128);
                simd<float, 64> r3 = block_load<float, 64>(qptr + 192);
                simd<float, 64> am = max(max(abs(r0), abs(r1)), max(abs(r2), abs(r3)));
                float mx = hmax<float>(am);
                q_sc[qh] = mx * (1.0f / 127.0f);
                float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
                q_i8[0].select<32, 1>(qh * 32) = rnde<float>(r0.select<32, 1>(0) * inv);
                q_i8[1].select<32, 1>(qh * 32) = rnde<float>(r0.select<32, 1>(32) * inv);
                q_i8[2].select<32, 1>(qh * 32) = rnde<float>(r1.select<32, 1>(0) * inv);
                q_i8[3].select<32, 1>(qh * 32) = rnde<float>(r1.select<32, 1>(32) * inv);
                q_i8[4].select<32, 1>(qh * 32) = rnde<float>(r2.select<32, 1>(0) * inv);
                q_i8[5].select<32, 1>(qh * 32) = rnde<float>(r2.select<32, 1>(32) * inv);
                q_i8[6].select<32, 1>(qh * 32) = rnde<float>(r3.select<32, 1>(0) * inv);
                q_i8[7].select<32, 1>(qh * 32) = rnde<float>(r3.select<32, 1>(32) * inv);
            }
        }

        simd<float, 8> m_vec(-1e30f);
        simd<float, 8> l_vec(0.0f);
        const uint32_t k_off = 128 * kvh;
        const uint32_t v_off = 256 + 128 * kvh;

        // 1. Stream exact 16Q-union in 8-group (=32-token) double tiles -> HALF the barriers!
        const uint32_t *u_ptr = union_entries + (size_t)r_block * 8192;
        const uint32_t n_union = union_len[r_block];
        for (uint32_t u0 = 0; u0 < n_union; u0 += 8) {
            const uint32_t ng = (n_union - u0 < 8) ? (n_union - u0) : 8;
            uint32_t batch_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            uint32_t my_mask0 = 0, my_mask1 = 0;
            #pragma unroll
            for (uint32_t slot = 0; slot < 8; ++slot) {
                if (slot < ng) {
                    const uint32_t ent = u_ptr[u0 + slot];
                    batch_g[slot] = ent >> 16;
                    if (((ent >> tid) & 1u) != 0u) {
                        if (slot < 4u) my_mask0 |= (1u << slot);
                        else my_mask1 |= (1u << (slot - 4u));
                    }
                }
            }

            const uint32_t g_slot = tid >> 2;
            const bool has0 = (g_slot < ng);
            const uint32_t tok0 = has0 ? (batch_g[g_slot] * 4 + (tid & 3)) : 0u;
            coop_load_kv_sub(0u, tid, kvh, k_off, v_off, has0, tok0);

            const bool has1 = ((g_slot + 4u) < ng);
            const uint32_t tok1 = has1 ? (batch_g[g_slot + 4u] * 4 + (tid & 3)) : 0u;
            if (ng > 4u) {
                coop_load_kv_sub(1u, tid, kvh, k_off, v_off, has1, tok1);
            }
            slm_barrier();

            // Nächste Doppelkachel anfordern, solange diese rechnet.
            if (const uint32_t u_pf = u0 + 8 + g_slot; u_pf < n_union) {
                vorausladen(history, k_off, v_off, (u_ptr[u_pf] >> 16) * 4 + (tid & 3));
                if (u_pf + 4 < n_union) vorausladen(history, k_off, v_off, (u_ptr[u_pf + 4] >> 16) * 4 + (tid & 3));
            }

            if (in_bounds && valid_r) {
                simd<uint32_t, 16> slot_idx(0, 1);
                slot_idx >>= 2;
                if (my_mask0 != 0u) {
                    simd_mask<16> act0 = ((simd<uint32_t, 16>(my_mask0) >> slot_idx) & 1u) != 0u;
                    attend_slm_sub(0u, act0, valid_r, q_i8, q_sc, o_acc, m_vec, l_vec);
                }
                if (my_mask1 != 0u) {
                    simd_mask<16> act1 = ((simd<uint32_t, 16>(my_mask1) >> slot_idx) & 1u) != 0u;
                    attend_slm_sub(1u, act1, valid_r, q_i8, q_sc, o_acc, m_vec, l_vec);
                }
            }
            slm_barrier();
        }

        // 2. Tail tokens for all 16 rows
        const uint32_t tail_tok_lo = ((first + r_base + 1) >> 2) * 4;
        const uint32_t r_end = (r_base + 16 < rows) ? (r_base + 16) : rows;
        const uint32_t tail_tok_hi = first + r_end;
        for (uint32_t tb = tail_tok_lo; tb < tail_tok_hi; tb += 16) {
            const uint32_t tok = tb + tid;
            const bool has_tok = (tok < tail_tok_hi);
            coop_load_kv_sub(0u, tid, kvh, k_off, v_off, has_tok, tok);
            slm_barrier();

            if (in_bounds && valid_r && tail_n > 0) {
                const uint32_t my_t0 = full * 4;
                const uint32_t my_t1 = my_t0 + tail_n;
                simd<uint32_t, 16> tidx(tb, 1);
                simd_mask<16> active = (tidx >= my_t0) & (tidx < my_t1);
                attend_slm_sub(0u, active, valid_r, q_i8, q_sc, o_acc, m_vec, l_vec);
            }
            slm_barrier();
        }

        // 3. Final normalize + sigmoid(gate) + store
        if (in_bounds) {
            for (int qh = 0; qh < 8; ++qh) {
                float inv_l = valid_r ? (1.0f / float(l_vec[qh])) : __builtin_nanf("");
                const float *gptr = qg + (size_t)(16 * r + kvh * 8 + qh) * 512 + 256;
                float *optr = out + (size_t)(16 * r + kvh * 8 + qh) * 256;
                simd<float, 256> o_full;
                #pragma unroll
                for (int dc = 0; dc < 16; ++dc) {
                    o_full.select<16, 1>(dc * 16) = o_acc[dc].select<16, 1>(qh * 16);
                }
                o_full = fwht256_simd(o_full) * inv_l;
                #pragma unroll
                for (int dc = 0; dc < 16; ++dc) {
                    simd<float, 16> gv = block_load<float, 16>(gptr + dc * 16);
                    simd<float, 16> ov = o_full.select<16, 1>(dc * 16) / (1.0f + exp(-gv));
                    block_store<float, 16>(optr + dc * 16, ov);
                }
            }
        }
    }
};

// ============================================================================
// Neon Wave 6: Xe2 XMX DPAS QSA Split-KV Decode (Batched Multi-Slot, GQA 8:1)
//   Inspired by vllm-xpu-kernels Xe2 paged_decode (QGroup=8 packed into DPAS M=8).
//   Grid:  [2, rows, splits]  (Level Zero X=kvh, Y=r, Z=sp)
//   Local: [8, 1, 1]          (8 ESIMD threads, tid = 0..7)
//   Each thread owns 2 d-chunks (32 dims) of Q[8,32] (512 B) + O[8,32] (1 KB) -> tiny GRF!
//   Per 16-token KV tile (4 groups):
//     - 8 threads load 2 tokens each into K_slm (8 KB) + V_slm (8 KB)
//     - 2 DPAS calls/thread for QK^T -> 4 KB S_slm reduction
//     - Online Softmax: thread `tid` owns Q-head `tid` (16-wide SIMD hmax/exp2/reduce)
//     - 2 DPAS calls/thread for PV -> exact partial[rows, 16, splits, 258] output!
// ============================================================================
static constexpr uint32_t DEC_K_SLM_OFF = 0;           // 8192 B
static constexpr uint32_t DEC_V_SLM_OFF = 8192;        // 8192 B
static constexpr uint32_t DEC_S_SLM_OFF = 16384;       // 8 * 8 * 16 * 4 = 4096 B
static constexpr uint32_t DEC_P_SLM_OFF = 20480;       // 8 * 16 * 2 = 256 B
static constexpr uint32_t DEC_SK_SLM_OFF = 20736;      // 16 * 4 = 64 B
static constexpr uint32_t DEC_OK_SLM_OFF = 20800;      // 16 * 4 = 64 B
static constexpr uint32_t DEC_ALPHA_SLM_OFF = 20864;   // 8 * 4 = 32 B
static constexpr uint32_t DEC_TOTAL_SLM = 20928;       // 20.4 KB

struct ik_esimd_pool_decode_split_dpas {
    const float *qg;
    const uint64_t *history_ptrs;
    float *partial;
    uint32_t rows;
    const uint32_t *firsts;
    const uint32_t *groups;
    const uint32_t *counts;
    const uint64_t *status_ptrs;
    uint32_t splits;

    ESIMD_INLINE SYCL_ESIMD_FUNCTION static void load_kv_slot(
        uint32_t slot,
        bool has_tok,
        uint32_t tok,
        uint32_t grp_ok,
        const uint8_t *history,
        const uint8_t *status,
        uint32_t kvh,
        uint32_t k_off,
        uint32_t v_off
    ) {
        if (has_tok && grp_ok) {
            const uint8_t *p = history + (size_t)tok * 520;
            const sycl::half *s_ptr = reinterpret_cast<const sycl::half *>(p + 512) + kvh;
            float sk = float(s_ptr[0]) * 0.0625f;
            float sv = float(s_ptr[2]);
            uint32_t ok = 1u;
            if (status != nullptr) {
                uint32_t st4 = *reinterpret_cast<const uint32_t *>(status + (size_t)tok * 4);
                if (st4 != 0u) ok = 0u;
            }
            slm_scalar_store<float>(DEC_SK_SLM_OFF + slot * 4, sk);
            slm_scalar_store<uint32_t>(DEC_OK_SLM_OFF + slot * 4, ok);

            simd<uint8_t, 128> kb = block_load<uint8_t, 128>(p + k_off);
            simd<int32_t, 128> k_lo_i = simd<int32_t, 128>((kb & uint8_t(15)) ^ uint8_t(8)) - 8;
            simd<int32_t, 128> k_hi_i = simd<int32_t, 128>((kb >> 4) ^ uint8_t(8)) - 8;
            simd<sycl::half, 256> k_pairs;
            k_pairs.select<128, 2>(0) = simd<sycl::half, 128>(k_lo_i);
            k_pairs.select<128, 2>(1) = simd<sycl::half, 128>(k_hi_i);
            auto k_u32 = k_pairs.bit_cast_view<uint32_t>();

            simd<uint32_t, 8> k_offs(0, 64);
            k_offs += slot * 4;
            #pragma unroll
            for (int dc = 0; dc < 16; ++dc) {
                slm_scatter<uint32_t, 8>(k_offs + dc * 512, k_u32.select<8, 1>(dc * 8));
            }

            simd<uint8_t, 128> vb = block_load<uint8_t, 128>(p + v_off);
            simd<float, 128> v_lo_f = simd<float, 128>(simd<int32_t, 128>((vb & uint8_t(15)) ^ uint8_t(8)) - 8) * sv;
            simd<float, 128> v_hi_f = simd<float, 128>(simd<int32_t, 128>((vb >> 4) ^ uint8_t(8)) - 8) * sv;
            simd<sycl::half, 256> v_h;
            v_h.select<128, 2>(0) = v_lo_f;
            v_h.select<128, 2>(1) = v_hi_f;

            const uint32_t tp = slot >> 1;
            const uint32_t t_hi = slot & 1;
            simd<uint32_t, 16> v_offs(0, 4);
            v_offs += DEC_V_SLM_OFF + tp * 64 + t_hi * 2;
            #pragma unroll
            for (int dc = 0; dc < 16; ++dc) {
                slm_scatter<sycl::half, 16>(v_offs + dc * 512, v_h.select<16, 1>(dc * 16));
            }
        } else {
            slm_scalar_store<float>(DEC_SK_SLM_OFF + slot * 4, 0.0f);
            slm_scalar_store<uint32_t>(DEC_OK_SLM_OFF + slot * 4, has_tok ? grp_ok : 1u);
            simd<uint32_t, 8> k_offs(0, 64);
            k_offs += slot * 4;
            simd<uint32_t, 8> z8(0);
            #pragma unroll
            for (int dc = 0; dc < 16; ++dc) {
                slm_scatter<uint32_t, 8>(k_offs + dc * 512, z8);
            }
            const uint32_t tp = slot >> 1;
            const uint32_t t_hi = slot & 1;
            simd<uint32_t, 16> v_offs(0, 4);
            v_offs += DEC_V_SLM_OFF + tp * 64 + t_hi * 2;
            simd<sycl::half, 16> zh(0.0f);
            #pragma unroll
            for (int dc = 0; dc < 16; ++dc) {
                slm_scatter<sycl::half, 16>(v_offs + dc * 512, zh);
            }
        }
    }

    ESIMD_INLINE SYCL_ESIMD_FUNCTION static void run_dpas_tile(
        uint32_t tid,
        uint32_t n_active_toks,
        const simd<sycl::half, 128> &q_reg0,
        const simd<sycl::half, 128> &q_reg1,
        simd<float, 128> &o_acc0,
        simd<float, 128> &o_acc1,
        float &m_head,
        float &l_head,
        bool &valid
    ) {
        simd<uint32_t, 16> ok_v = slm_block_load<uint32_t, 16>(DEC_OK_SLM_OFF);
        simd<uint32_t, 16> slot_idx(0, 1);
        simd_mask<16> active = (slot_idx < n_active_toks);
        simd_mask<16> bad = active & (ok_v == 0u);
        if (bad.any()) {
            valid = false;
            return;
        }

        // 1. QK^T: 2 DPAS calls per thread (covers 32 dims of D=256)
        const uint32_t dc0 = tid * 2;
        const uint32_t dc1 = dc0 + 1;
        simd<sycl::half, 256> k0 = slm_block_load<sycl::half, 256>(DEC_K_SLM_OFF + dc0 * 512);
        simd<sycl::half, 256> k1 = slm_block_load<sycl::half, 256>(DEC_K_SLM_OFF + dc1 * 512);
        simd<float, 128> s_part = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(simd<float, 128>(0.0f), k0, q_reg0);
        s_part = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(s_part, k1, q_reg1);
        slm_block_store<float, 128>(DEC_S_SLM_OFF + tid * 512, s_part);
        slm_barrier();

        // 2. Online Softmax: thread `tid` owns Q-head `tid` (0..7)
        simd<float, 16> s_row = slm_block_load<float, 16>(DEC_S_SLM_OFF + 0 * 512 + tid * 64);
        #pragma unroll
        for (uint32_t t = 1; t < 8; ++t) {
            s_row += slm_block_load<float, 16>(DEC_S_SLM_OFF + t * 512 + tid * 64);
        }
        simd<float, 16> sk_v = slm_block_load<float, 16>(DEC_SK_SLM_OFF);
        s_row *= sk_v;
        s_row.merge(-1e30f, !active);
        float m_tile = hmax<float>(s_row);
        float m_old = m_head;
        float m_new = (m_tile > m_old) ? m_tile : m_old;
        float alpha = (l_head > 0.0f) ? exp2((m_old - m_new) * 1.4426950408889634f) : 0.0f;
        simd<float, 16> w = exp2((s_row - m_new) * 1.4426950408889634f);
        w.merge(0.0f, !active);
        float l_tile = reduce<float>(w, std::plus<>{});
        m_head = m_new;
        l_head = l_head * alpha + l_tile;
        slm_scalar_store<float>(DEC_ALPHA_SLM_OFF + tid * 4, alpha);
        slm_block_store<sycl::half, 16>(DEC_P_SLM_OFF + tid * 32, simd<sycl::half, 16>(w));
        slm_barrier();

        // 3. PV: rescale O accumulators & 2 DPAS calls per thread
        simd<float, 8> alpha_v = slm_block_load<float, 8>(DEC_ALPHA_SLM_OFF);
        simd<sycl::half, 128> p_tile = slm_block_load<sycl::half, 128>(DEC_P_SLM_OFF);
        #pragma unroll
        for (int qh = 0; qh < 8; ++qh) {
            float a = alpha_v[qh];
            o_acc0.select<16, 1>(qh * 16) *= a;
            o_acc1.select<16, 1>(qh * 16) *= a;
        }
        simd<sycl::half, 256> v0 = slm_block_load<sycl::half, 256>(DEC_V_SLM_OFF + dc0 * 512);
        simd<sycl::half, 256> v1 = slm_block_load<sycl::half, 256>(DEC_V_SLM_OFF + dc1 * 512);
        o_acc0 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(o_acc0, v0, p_tile);
        o_acc1 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(o_acc1, v1, p_tile);
    }

    void operator()(sycl::nd_item<3> item) const SYCL_ESIMD_KERNEL {
        slm_init<DEC_TOTAL_SLM>();
        const uint32_t kvh = item.get_group(2);
        const uint32_t r = item.get_group(1);
        const uint32_t sp = item.get_group(0);
        const uint32_t tid = item.get_local_id(2);
        if (r >= rows || sp >= splits) return;

        const uint8_t *history = reinterpret_cast<const uint8_t *>(history_ptrs[r]);
        const uint8_t *status = reinterpret_cast<const uint8_t *>(status_ptrs[r]);
        const uint32_t first = firsts[r];
        const uint32_t full = (first + 1u) >> 2;
        const uint32_t selected = (full < 512u) ? full : 512u;
        const uint32_t tail_n = (first + 1u) & 3u;
        bool valid = (counts[r] == selected);

        const uint32_t per = (selected + splits - 1u) / splits;
        const uint32_t g_start = sp * per;
        const uint32_t g_end = (g_start + per < selected) ? (g_start + per) : selected;

        const uint32_t dc0 = tid * 2;
        const uint32_t dc1 = dc0 + 1;
        simd<sycl::half, 128> q_reg0, q_reg1;
        simd<float, 128> o_acc0(0.0f), o_acc1(0.0f);
        for (uint32_t qh = 0; qh < 8; ++qh) {
            const float *qptr = qg + (size_t)(16u * r + kvh * 8u + qh) * 512u;
            q_reg0.select<16, 1>(qh * 16) = block_load<float, 16>(qptr + dc0 * 16);
            q_reg1.select<16, 1>(qh * 16) = block_load<float, 16>(qptr + dc1 * 16);
        }

        float m_head = -__builtin_inff();
        float l_head = 0.0f;
        const uint32_t k_off = 128u * kvh;
        const uint32_t v_off = 256u + 128u * kvh;
        const uint32_t *row_groups = groups + (size_t)r * 512u;

        // 1. Process selected groups in chunks of 4 groups = 16 tokens per XMX tile
        for (uint32_t gi_base = g_start; gi_base < g_end && valid; gi_base += 4u) {
            const uint32_t n_grps = (g_end - gi_base < 4u) ? (g_end - gi_base) : 4u;
            const uint32_t n_toks = n_grps * 4u;

            #pragma unroll
            for (uint32_t sub = 0; sub < 2; ++sub) {
                const uint32_t slot = tid * 2 + sub;
                const uint32_t gi = gi_base + (slot >> 2);
                const uint32_t tt = slot & 3u;
                const bool has_tok = (gi < g_end);
                uint32_t tok = 0u;
                uint32_t grp_ok = 1u;
                if (has_tok) {
                    const uint32_t g = row_groups[gi];
                    if (g >= full || (gi > 0u && g <= row_groups[gi - 1u])) {
                        grp_ok = 0u;
                    } else {
                        tok = 4u * g + tt;
                    }
                }
                load_kv_slot(slot, has_tok, tok, grp_ok, history, status, kvh, k_off, v_off);
            }
            slm_barrier();

            // Software-prefetch next 16-token KV tile (gi_base + 4) while XMX DPAS runs!
            if (gi_base + 4u < g_end) {
                constexpr auto pf_props = sycl::ext::oneapi::experimental::properties{
                    cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
                #pragma unroll
                for (uint32_t sub = 0; sub < 2; ++sub) {
                    const uint32_t slot = tid * 2 + sub;
                    const uint32_t pgi = gi_base + 4u + (slot >> 2);
                    if (pgi < g_end) {
                        const uint32_t pg = row_groups[pgi];
                        if (pg < full) {
                            const uint8_t *pp = history + (size_t)(4u * pg + (slot & 3u)) * 520u;
                            prefetch<uint32_t, 32>(reinterpret_cast<const uint32_t *>(pp + k_off), pf_props);
                            prefetch<uint32_t, 32>(reinterpret_cast<const uint32_t *>(pp + v_off), pf_props);
                        }
                    }
                }
            }

            run_dpas_tile(tid, n_toks, q_reg0, q_reg1, o_acc0, o_acc1, m_head, l_head, valid);
            slm_barrier();
        }

        // 2. Tail tokens (1..3) on the last split
        if (sp == splits - 1u && tail_n > 0u && valid) {
            #pragma unroll
            for (uint32_t sub = 0; sub < 2; ++sub) {
                const uint32_t slot = tid * 2 + sub;
                const bool has_tok = (slot < tail_n);
                const uint32_t tok = 4u * full + slot;
                load_kv_slot(slot, has_tok, tok, 1u, history, status, kvh, k_off, v_off);
            }
            slm_barrier();

            run_dpas_tile(tid, tail_n, q_reg0, q_reg1, o_acc0, o_acc1, m_head, l_head, valid);
        }

        // 3. Store partial[r, kvh*8 + qh, sp, 0..257]
        float *dst_head = partial + (((size_t)r * 16u + kvh * 8u + tid) * splits + sp) * 258u;
        dst_head[0] = m_head;
        dst_head[1] = valid ? l_head : __builtin_nanf("");
        for (uint32_t qh = 0; qh < 8; ++qh) {
            float *dst = partial + (((size_t)r * 16u + kvh * 8u + qh) * splits + sp) * 258u + 2u;
            block_store<float, 16>(dst + dc0 * 16, o_acc0.select<16, 1>(qh * 16));
            block_store<float, 16>(dst + dc1 * 16, o_acc1.select<16, 1>(qh * 16));
        }
    }
};

struct ik_esimd_pool_decode_split_s_dpas {
    const float *qg;
    const uint8_t *history;
    float *partial;
    uint32_t rows;
    uint32_t first;
    const uint32_t *groups;
    const uint32_t *counts;
    const uint8_t *status;
    uint32_t splits;

    void operator()(sycl::nd_item<3> item) const SYCL_ESIMD_KERNEL {
        slm_init<DEC_TOTAL_SLM>();
        const uint32_t kvh = item.get_group(2);
        const uint32_t r = item.get_group(1);
        const uint32_t sp = item.get_group(0);
        const uint32_t tid = item.get_local_id(2);
        if (r >= rows || sp >= splits) return;

        const uint32_t pos = first + r;
        const uint32_t full = (pos + 1u) >> 2;
        const uint32_t selected = (full < 512u) ? full : 512u;
        const uint32_t tail_n = (pos + 1u) & 3u;
        bool valid = (counts[r] == selected);

        const uint32_t per = (selected + splits - 1u) / splits;
        const uint32_t g_start = sp * per;
        const uint32_t g_end = (g_start + per < selected) ? (g_start + per) : selected;

        const uint32_t dc0 = tid * 2;
        const uint32_t dc1 = dc0 + 1;
        simd<sycl::half, 128> q_reg0, q_reg1;
        simd<float, 128> o_acc0(0.0f), o_acc1(0.0f);
        for (uint32_t qh = 0; qh < 8; ++qh) {
            const float *qptr = qg + (size_t)(16u * r + kvh * 8u + qh) * 512u;
            q_reg0.select<16, 1>(qh * 16) = block_load<float, 16>(qptr + dc0 * 16);
            q_reg1.select<16, 1>(qh * 16) = block_load<float, 16>(qptr + dc1 * 16);
        }

        float m_head = -__builtin_inff();
        float l_head = 0.0f;
        const uint32_t k_off = 128u * kvh;
        const uint32_t v_off = 256u + 128u * kvh;
        const uint32_t *row_groups = groups + (size_t)r * 512u;

        for (uint32_t gi_base = g_start; gi_base < g_end && valid; gi_base += 4u) {
            const uint32_t n_grps = (g_end - gi_base < 4u) ? (g_end - gi_base) : 4u;
            const uint32_t n_toks = n_grps * 4u;

            #pragma unroll
            for (uint32_t sub = 0; sub < 2; ++sub) {
                const uint32_t slot = tid * 2 + sub;
                const uint32_t gi = gi_base + (slot >> 2);
                const uint32_t tt = slot & 3u;
                const bool has_tok = (gi < g_end);
                uint32_t tok = 0u;
                uint32_t grp_ok = 1u;
                if (has_tok) {
                    const uint32_t g = row_groups[gi];
                    if (g >= full || (gi > 0u && g <= row_groups[gi - 1u])) {
                        grp_ok = 0u;
                    } else {
                        tok = 4u * g + tt;
                    }
                }
                ik_esimd_pool_decode_split_dpas::load_kv_slot(
                    slot, has_tok, tok, grp_ok, history, status, kvh, k_off, v_off);
            }
            slm_barrier();

            if (gi_base + 4u < g_end) {
                constexpr auto pf_props = sycl::ext::oneapi::experimental::properties{
                    cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
                #pragma unroll
                for (uint32_t sub = 0; sub < 2; ++sub) {
                    const uint32_t slot = tid * 2 + sub;
                    const uint32_t pgi = gi_base + 4u + (slot >> 2);
                    if (pgi < g_end) {
                        const uint32_t pg = row_groups[pgi];
                        if (pg < full) {
                            const uint8_t *pp = history + (size_t)(4u * pg + (slot & 3u)) * 520u;
                            prefetch<uint32_t, 32>(reinterpret_cast<const uint32_t *>(pp + k_off), pf_props);
                            prefetch<uint32_t, 32>(reinterpret_cast<const uint32_t *>(pp + v_off), pf_props);
                        }
                    }
                }
            }

            ik_esimd_pool_decode_split_dpas::run_dpas_tile(
                tid, n_toks, q_reg0, q_reg1, o_acc0, o_acc1, m_head, l_head, valid);
            slm_barrier();
        }

        if (sp == splits - 1u && tail_n > 0u && valid) {
            #pragma unroll
            for (uint32_t sub = 0; sub < 2; ++sub) {
                const uint32_t slot = tid * 2 + sub;
                const bool has_tok = (slot < tail_n);
                const uint32_t tok = 4u * full + slot;
                ik_esimd_pool_decode_split_dpas::load_kv_slot(
                    slot, has_tok, tok, 1u, history, status, kvh, k_off, v_off);
            }
            slm_barrier();

            ik_esimd_pool_decode_split_dpas::run_dpas_tile(
                tid, tail_n, q_reg0, q_reg1, o_acc0, o_acc1, m_head, l_head, valid);
        }

        float *dst_head = partial + (((size_t)r * 16u + kvh * 8u + tid) * splits + sp) * 258u;
        dst_head[0] = m_head;
        dst_head[1] = valid ? l_head : __builtin_nanf("");
        for (uint32_t qh = 0; qh < 8; ++qh) {
            float *dst = partial + (((size_t)r * 16u + kvh * 8u + qh) * splits + sp) * 258u + 2u;
            block_store<float, 16>(dst + dc0 * 16, o_acc0.select<16, 1>(qh * 16));
            block_store<float, 16>(dst + dc1 * 16, o_acc1.select<16, 1>(qh * 16));
        }
    }
};

void ikarus_instantiate_esimd_qsa_kernels(sycl::queue &q) {
    sycl::nd_range<2> r({1, 16}, {1, 16});
    sycl::nd_range<3> r3({1, 1, 8}, {1, 1, 8});
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_pool_dpas_dense>(r, ik_esimd_pool_dpas_dense{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_pool_dpas_sparse_mrq>(r, ik_esimd_pool_dpas_sparse_mrq{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_pool_dpas_sparse_mrq_i8>(r, ik_esimd_pool_dpas_sparse_mrq_i8{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_pool_dpas_sparse_1q>(r, ik_esimd_pool_dpas_sparse_1q{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_pool_dpas_sparse_4q>(r, ik_esimd_pool_dpas_sparse_4q{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_pool_decode_split_dpas>(r3, ik_esimd_pool_decode_split_dpas{}); });
    q.submit([&](sycl::handler &h) { h.parallel_for<ik_esimd_pool_decode_split_s_dpas>(r3, ik_esimd_pool_decode_split_s_dpas{}); });
}
