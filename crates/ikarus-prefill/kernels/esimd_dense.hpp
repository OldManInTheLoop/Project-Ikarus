// Formate der dichten Zeilenkernel von Flash Next: Gewichte zu FP32 entpacken und auf 1 bis 8 Zeilen anwenden
// (esimd_dense_rows.cpp und esimd_dense_wave.cpp bis 4, esimd_dense_eight.cpp für 5 bis 8).
#pragma once
#include "esimd_rows.hpp"

enum Fmt { Q6K, Q5K, Q4K, XS4, S3 };
constexpr int NB[] = {210, 176, 144, 136, 110};

ESIMD_INLINE float fp16(simd<uint8_t, 256> &raw, int o) {
    return simd<float, 1>(simd<sycl::half, 1>(raw.template select<2, 1>(o).template bit_cast_view<sycl::half>()))[0];
}
ESIMD_INLINE simd<float, 32> f32(simd<uint8_t, 32> q) { return convert<float>(q); }

// 16 Bytes zu 32 Codes: erst die niedrigen, dann die hohen Halbbytes.
ESIMD_INLINE simd<uint16_t, 32> nibbles(simd<uint8_t, 16> c) {
    simd<uint16_t, 16> w = convert<uint16_t>(c);
    simd<uint16_t, 32> n;
    n.template select<16, 1>(0) = w & uint16_t(15);
    n.template select<16, 1>(16) = w >> 4;
    return n;
}

// Block ab Byte `O` von `raw` (0 oder 2) zu 256 Gewichten. `t`: IQ-Tabellen, nur für S3.
template <Fmt F, int O> ESIMD_INLINE void unpack(simd<uint8_t, 256> &raw, const uint8_t *t, simd<float, 256> &w) {
    if constexpr (F == Q6K) {
        const float d = fp16(raw, O + 208);
        simd<uint8_t, 16> sb = raw.template select<16, 1>(O + 192);
        simd<int8_t, 16> si = sb.template bit_cast_view<int8_t>();
        const simd<float, 16> sc = convert<float>(si) * d;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const simd<uint8_t, 32> hi = raw.template select<32, 1>(O + 128 + h * 32);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const simd<uint8_t, 32> lo = raw.template select<32, 1>(O + h * 64 + (j & 1) * 32);
                const simd<uint8_t, 32> q = (j < 2 ? simd<uint8_t, 32>(lo & uint8_t(15)) : simd<uint8_t, 32>(lo >> 4))
                    | simd<uint8_t, 32>(((hi >> (2 * j)) & uint8_t(3)) << 4);
                simd<float, 32> s;
                s.template select<16, 1>(0) = float(sc[h * 8 + 2 * j]);
                s.template select<16, 1>(16) = float(sc[h * 8 + 2 * j + 1]);
                w.template select<32, 1>(h * 128 + j * 32) = convert<float>(simd<int16_t, 32>(convert<int16_t>(q) - int16_t(32))) * s;
            }
        }
    } else if constexpr (F == Q5K || F == Q4K) {
        const float d = fp16(raw, O), dmin = fp16(raw, O + 2);
        const simd<uint8_t, 12> b8 = raw.template select<12, 1>(O + 4);
        simd<uint32_t, 12> b = convert<uint32_t>(b8);
        const simd<uint32_t, 4> A = b.template select<4, 1>(0), B = b.template select<4, 1>(4), C = b.template select<4, 1>(8);
        simd<uint32_t, 8> su, mu;
        su.template select<4, 1>(0) = A & 63u;
        mu.template select<4, 1>(0) = B & 63u;
        su.template select<4, 1>(4) = (C & 15u) | ((A >> 6) << 4);
        mu.template select<4, 1>(4) = (C >> 4) | ((B >> 6) << 4);
        const simd<float, 8> sc = convert<float>(su) * d, mn = convert<float>(mu) * dmin;
        constexpr int Q = O + (F == Q5K ? 48 : 16);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const simd<uint8_t, 32> c = raw.template select<32, 1>(Q + g * 32);
            simd<uint8_t, 32> lo = c & uint8_t(15), hi = c >> 4;
            if constexpr (F == Q5K) {
                const simd<uint8_t, 32> h = raw.template select<32, 1>(O + 16);
                lo |= simd<uint8_t, 32>(((h >> (2 * g)) & uint8_t(1)) << 4);
                hi |= simd<uint8_t, 32>(((h >> (2 * g + 1)) & uint8_t(1)) << 4);
            }
            w.template select<32, 1>(g * 64) = f32(lo) * float(sc[2 * g]) - float(mn[2 * g]);
            w.template select<32, 1>(g * 64 + 32) = f32(hi) * float(sc[2 * g + 1]) - float(mn[2 * g + 1]);
        }
    } else if constexpr (F == XS4) {
        const float d = fp16(raw, O);
        const simd<uint8_t, 6> b8 = raw.template select<6, 1>(O + 2);
        simd<uint32_t, 6> b = convert<uint32_t>(b8);
        const uint32_t sh = b[0] | (b[1] << 8), sl = b[2] | (b[3] << 8) | (b[4] << 16) | (b[5] << 24);
        const simd<uint32_t, 8> i(0, 1);
        const simd<int32_t, 8> ls = ((sl >> (i * 4)) & 15u) | (((sh >> (i * 2)) & 3u) << 4);
        const simd<float, 8> sc = convert<float>(simd<int32_t, 8>(ls - 32)) * d;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            simd<uint8_t, 32> c = raw.template select<32, 1>(O + 8 + g * 32);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const simd<uint8_t, 16> ch = c.template select<16, 1>(16 * h);
                w.template select<32, 1>(g * 64 + h * 32) = iq4nl(nibbles(ch)) * float(sc[2 * g + h]);
            }
        }
    } else {
        const float d = fp16(raw, O);
        const simd<uint8_t, 4> b8 = raw.template select<4, 1>(O + 106);
        const simd<uint32_t, 4> b = convert<uint32_t>(b8);
        simd<uint32_t, 8> n;
        n.template select<4, 2>(0) = b & 15u;
        n.template select<4, 2>(1) = b >> 4;
        const simd<float, 8> sc = (convert<float>(n) * 2.0f + 1.0f) * d;
        const simd<uint8_t, 32> s8 = raw.template select<32, 1>(O + 74);
        const simd<uint32_t, 8> sign = words(convert<uint32_t>(s8));
        const simd<uint8_t, 8> h8 = raw.template select<8, 1>(O + 66);
        const simd<uint8_t, 64> c = raw.template select<64, 1>(O + 2);
        simd<uint16_t, 8> hi = convert<uint16_t>(h8);
        const simd<uint16_t, 8> bit(8, uint16_t(-1));
        const simd<uint16_t, 64> up = (hi.template replicate_vs_w_hs<8, 1, 8, 0>(0) << simd<uint16_t, 64>(bit.template replicate<8>())) & uint16_t(256);
        simd<uint32_t, 64> idx = convert<uint32_t>(simd<uint16_t, 64>(convert<uint16_t>(c) | up));
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            simd<uint8_t, 128> v = lookup<uint32_t>(t + 15488, idx.template select<32, 1>(j * 32));
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const simd<uint8_t, 32> u = v.template select<32, 1>(g * 32);
                simd<float, 32> f = f32(u);
                f.merge(-f, unpack_mask<32>(uint32_t(sign[j * 4 + g])));
                w.template select<32, 1>(j * 128 + g * 32) = f * float(sc[j * 4 + g]);
            }
        }
    }
}

// Summen [T][R] der Ausgaben n0 bis n0 + R über die Eingaben `from` bis `to` (durch 512 teilbar): x [T][k].
template <Fmt F, int T, int R> ESIMD_INLINE simd<float, T * R> dense_sum(uint32_t n0, const uint8_t *weights, const float *x, const uint8_t *tab, uint32_t n, uint32_t k, uint32_t from, uint32_t to) {
    const uint64_t row = k / 256 * NB[F];
    const uint8_t *w0 = weights + n0 * row;
    simd<float, 32> acc[R * T];
    #pragma unroll
    for (int i = 0; i < R * T; ++i) acc[i] = 0;
    // Wenige Ausgaben, also wenige Threads: Die Wartezeit auf die Zugriffe nacheinander wiegt mehr als die Menge.
    if (R == 1 && n < 1024) for (uint32_t o = 0; o < row; o += 256)
        prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(w0 + o), properties{alignment<4>, cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>});
    for (uint32_t b = from / 256; b < to / 256; b += 2) {
        // Kleine Blöcke: das Paar in einem Zugriff, sonst holt jeder Block fast das Doppelte.
        constexpr bool PAIR = F == XS4 || F == S3;
        simd<uint8_t, PAIR ? 272 : 1> both[PAIR ? R : 1];
        if constexpr (PAIR) {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t *p = w0 + r * row + b * NB[F];
                both[r].template select<256, 1>(0) = load<64>(p);
                if constexpr (2 * NB[F] > 256) both[r].template select<16, 1>(256) = load<4>(p + 256);
            }
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            simd<float, 256> a[T];
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                const float *p = x + (uint64_t)t * k + (b + h) * 256;
                a[t].template select<128, 1>(0) = block_load<float, 128>(p, properties{alignment<4>});
                a[t].template select<128, 1>(128) = block_load<float, 128>(p + 128, properties{alignment<4>});
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                // Zeilen beginnen an einer durch 4 teilbaren Adresse, ungerade Blöcke von Q6_K und IQ3_S zwei Bytes dahinter.
                constexpr bool ODD = NB[F] % 4 != 0;
                const uint8_t *p = w0 + r * row + (b + h) * NB[F];
                simd<uint8_t, 256> raw;
                if constexpr (PAIR) raw.template select<136, 1>(0) = both[r].template select<136, 1>(h * NB[F]);
                else raw = load<64>(ODD && h ? p - 2 : p);
                simd<float, 256> w;
                if (ODD && h && !PAIR) unpack<F, 2>(raw, tab, w); else unpack<F, 0>(raw, tab, w);
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) acc[r * T + t] += w.template select<32, 1>(c * 32) * a[t].template select<32, 1>(c * 32);
                }
            }
        }
    }
    simd<float, T * R> y;
    #pragma unroll
    for (int t = 0; t < T; ++t)
        #pragma unroll
        for (int r = 0; r < R; ++r) y[t * R + r] = reduce<float>(acc[r * T + t], std::plus<>());
    return y;
}
// Ausgaben n0 bis n0 + R über alle k Eingaben nach out [T][n].
template <int T, int R> ESIMD_INLINE void dense_store(float *out, uint32_t n, simd<float, T * R> y) {
    #pragma unroll
    for (int t = 0; t < T; ++t) block_store<float, R>(out + (uint64_t)t * n, simd<float, R>(y.template select<R, 1>(t * R)), properties{alignment<4>});
}
template <Fmt F, int T, int R> ESIMD_INLINE void dense_at(uint32_t n0, const uint8_t *weights, const float *x, float *out, const uint8_t *tab, uint32_t n, uint32_t k) {
    dense_store<T, R>(out + n0, n, dense_sum<F, T, R>(n0, weights, x, tab, n, k, 0, k));
}
template <Fmt F, int T, int R> ESIMD_INLINE void dense(sycl::nd_item<1> it, const uint8_t *weights, const float *x, float *out, const uint8_t *tab, uint32_t n, uint32_t k) {
    const uint32_t n0 = it.get_group(0) * R;
    if (n0 < n) dense_at<F, T, R>(n0, weights, x, out, tab, n, k);
}

ESIMD_INLINE simd<float, 64> bf16(const uint16_t *p) {
    const simd<uint16_t, 64> h = block_load<uint16_t, 64>(p, properties{alignment<4>});
    simd<uint32_t, 64> u = convert<uint32_t>(h) << 16;
    return u.template bit_cast_view<float>();
}
// Wie `dense`, k durch 64 teilbar, bei R = 1 durch 256.
template <int T, int R> ESIMD_INLINE void dense_bf16(sycl::nd_item<1> it, const uint16_t *w, const float *x, float *out, uint32_t n, uint32_t k) {
    const uint32_t n0 = it.get_group(0) * R;
    if (n0 >= n) return;
    w += (uint64_t)n0 * k;
    simd<float, 32> acc[R * T];
    #pragma unroll
    for (int i = 0; i < R * T; ++i) acc[i] = 0;
    constexpr int CH = R == 1 ? 256 : 64;     // wenige Threads: mehr Zugriffe zugleich unterwegs
    for (uint32_t b = 0; b < k; b += CH) {
        simd<float, CH> a[T];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            #pragma unroll
            for (int c = 0; c < CH; c += 64) a[t].template select<64, 1>(c) = block_load<float, 64>(x + (uint64_t)t * k + b + c, properties{alignment<4>});
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            simd<uint16_t, CH> raw;
            #pragma unroll
            for (int c = 0; c < CH; c += 64) raw.template select<64, 1>(c) = block_load<uint16_t, 64>(w + (uint64_t)r * k + b + c, properties{alignment<4>});
            #pragma unroll
            for (int c = 0; c < CH; c += 32) {
                simd<uint32_t, 32> u = convert<uint32_t>(simd<uint16_t, 32>(raw.template select<32, 1>(c))) << 16;
                simd<float, 32> v = u.template bit_cast_view<float>();
                #pragma unroll
                for (int t = 0; t < T; ++t) acc[r * T + t] += v * a[t].template select<32, 1>(c);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        simd<float, R> y;
        #pragma unroll
        for (int r = 0; r < R; ++r) y[r] = reduce<float>(acc[r * T + t], std::plus<>());
        block_store<float, R>(out + (uint64_t)t * n + n0, y, properties{alignment<4>});
    }
}
// BF16 mit langem k und wenigen Ausgaben (hc_down, 10240 auf 324): 16 Threads je Gruppe teilen sich k, einer summiert.
template <int T> ESIMD_INLINE void wide_bf16(sycl::nd_item<1> it, const uint16_t *w, const float *x, float *out, uint32_t n, uint32_t k) {
    constexpr int R = 4;
    slm_init<16 * R * T * 4>();
    const uint32_t n0 = it.get_group(0) * R, me = it.get_local_id(0), part = k / 16;
    if (n0 >= n) return;
    w += (uint64_t)n0 * k + me * part;
    simd<float, 32> acc[R * T];
    #pragma unroll
    for (int i = 0; i < R * T; ++i) acc[i] = 0;
    for (uint32_t b = 0; b < part; b += 64) {
        simd<float, 64> a[T];
        #pragma unroll
        for (int t = 0; t < T; ++t) a[t] = block_load<float, 64>(x + (uint64_t)t * k + me * part + b, properties{alignment<4>});
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            simd<float, 64> v = bf16(w + (uint64_t)r * k + b);
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[r * T + t] += v.template select<32, 1>(0) * a[t].template select<32, 1>(0);
                acc[r * T + t] += v.template select<32, 1>(32) * a[t].template select<32, 1>(32);
            }
        }
    }
    simd<float, R * T> y;
    #pragma unroll
    for (int i = 0; i < R * T; ++i) y[i] = reduce<float>(acc[i], std::plus<>());
    slm_block_store<float, R * T>(me * R * T * 4, y);
    barrier();
    if (me != 0) return;
    #pragma unroll
    for (int j = 1; j < 16; ++j) y += slm_block_load<float, R * T>(j * R * T * 4);
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        const simd<float, R> v = y.template select<R, T>(t);
        block_store<float, R>(out + (uint64_t)t * n + n0, v, properties{alignment<4>});
    }
}
// Shared Expert, down: k = 640 in Q2_0 oder IQ4_NL, Startgitter n/4.
template <bool Q2, int T> ESIMD_INLINE void shared_down(sycl::nd_item<1> it, const uint8_t *w, const float *x, float *out, uint32_t n) {
    const uint32_t n0 = it.get_group(0) * 4;
    if (n0 >= n) return;
    for (int t = 0; t < T; ++t) {
        simd<float, 640> a;
        #pragma unroll
        for (int i = 0; i < 5; ++i) a.template select<128, 1>(i * 128) = block_load<float, 128>(x + t * 640 + i * 128, properties{alignment<4>});
        simd<float, 4> y;
        #pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = Q2 ? down_q2(w + (uint64_t)(n0 + i) * 180, a) : down_nl(w + (uint64_t)(n0 + i) * 360, a);
        block_store<float, 4>(out + (uint64_t)t * n + n0, y, properties{alignment<4>});
    }
}

// Ausgaben je Thread: gerade Zahl, höchstens 1024 Threads. `wave` in row_dense.rs rechnet gleich.
template <Fmt F, int T> ESIMD_INLINE void wave(sycl::nd_item<1> it, const uint8_t *w, const float *x, float *out, const uint8_t *tab, uint32_t n, uint32_t k) {
    const uint32_t step = (n + 2047) / 2048 * 2, from = it.get_group(0) * step, to = from + step < n ? from + step : n;
    for (uint32_t i = from; i < to; i += 2) dense_at<F, T, 2>(i, w, x, out, tab, n, k);
}

// Fünf Ausgaben je Paar aus zwei Threads, für n = 2560: Jeder rechnet zwei ganz und die mittlere zur Hälfte. k durch 1024 teilbar.
template <Fmt F, int T> ESIMD_INLINE void pair(sycl::nd_item<1> it, const uint8_t *w, const float *x, float *out, const uint8_t *tab, uint32_t n, uint32_t k) {
    constexpr int S = T <= 4 ? 4 : 8;
    slm_init<2 * 64>();
    const uint32_t me = it.get_local_id(0), at = it.get_group(0) * 5;
    simd<float, S> half = 0;
    half.template select<T, 1>(0) = dense_sum<F, T, 1>(at + 2, w, x, tab, n, k, me * k / 2, (me + 1) * k / 2);
    slm_block_store<float, S>(me * 64, half);
    dense_at<F, T, 2>(at + me * 3, w, x, out, tab, n, k);
    barrier();
    if (me) return;
    half = slm_block_load<float, S>(0) + slm_block_load<float, S>(64);
    dense_store<T, 1>(out + at + 2, n, half.template select<T, 1>(0));
}
