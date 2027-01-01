// Mistral 5 Nano (nemochonk), Prefill: M Zeilen je Aufruf. Folgt im selben Programm auf ikarus-decode/kernels/nano.cl und
// nutzt dessen Makros, nano_ix_top und nano_route (Achse 1 = Zeile).
//
// Die dichten Produkte rechnet ik_fg_mm aus esimd_gemm.cpp (Flash-Next). Formate dort und hier:
//   a  FP16 [Zeilen/8][K/16][8][16]          b  FP16-Paare [N/16][K/16][8][16], Wort (p, Spalte) = Werte 2p und 2p + 1
// Gewichte bleiben im Layout des Decodes und werden je Abschnitt nach b entpackt. Mehrere Matrizen mit gleichem Eingang liegen
// dort nebeneinander (col0) und kosten ein Produkt:
//   DeltaProduct  q 3072, k 9216, v 4608, gate 1536, alpha 24, beta 72 = 18528
//   Attention     q 4096, k 256, v 256, Indexschlüssel 128, Kopfgewichte 4, frei 12 = 4752
//   MoE           latent_down 768, Router 512 = 1280
// Ströme: X [M][3][3072] FP32.
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#ifndef MAD16
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable
#define MAD16(a, b, c) intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a), b, c)
#endif
#define WR_H(p, v) intel_sub_group_block_write_us((global ushort *)(p), as_ushort(convert_half_rte(v)))
#define A_AT(r, i, K) (((ulong)((r) / 8) * ((K) / 16) + (i) / 16) * 128 + (r) % 8 * 16)
enum { DP_C = 16896, DP_P = 18528, AT_P = 4752, TOP = 10 };

// Eine Untergruppe je Zeile n und 256 K-Werte.
kernel SG16 WG(16) void pre_unpack_q8(const global char *w, global uint *b, uint N, uint K, uint col0) {
    uint n = get_global_id(1), i = get_group_id(0) * 256 + get_sub_group_local_id() * 16, col = col0 + n;
    float s = vload_half((ulong)n * (K / 32) + i / 32, (const global half *)(w + (ulong)N * K));
    half16 v = convert_half16_rte(convert_float16(vload16(0, w + (ulong)n * K + i)) * s);
    global uint *o = b + ((ulong)(col / 16) * (K / 16) + i / 16) * 128 + col % 16;
    for (uint p = 0; p < 8; ++p) o[p * 16] = as_uint((half2)(v[2 * p], v[2 * p + 1]));
}
kernel SG16 WG(16) void pre_unpack_b16(const global ushort *w, global uint *b, uint N, uint K, uint col0) {
    uint n = get_global_id(1), i = get_group_id(0) * 256 + get_sub_group_local_id() * 16, col = col0 + n;
    half16 v = convert_half16_rte(as_float16(convert_uint16(vload16(0, w + (ulong)n * K + i)) << 16));
    global uint *o = b + ((ulong)(col / 16) * (K / 16) + i / 16) * 128 + col % 16;
    for (uint p = 0; p < 8; ++p) o[p * 16] = as_uint((half2)(v[2 * p], v[2 * p + 1]));
}

// Wie nano_rms, eine Gruppe je Zeile: rms(sum_s c[s] X[s]) * w, Ausgabe im Format a und auf Wunsch zusätzlich FP32.
// c rückt je Zeile um cs weiter: 0 für die Ströme, 10 für die Gewichte der Experten. In a stehen die D Werte ab Spalte at von K,
// so kommen Token und Zustand für den MTP-Block nebeneinander.
kernel SG16 WG(256) void pre_norm(const global float *X, const global float *c, const global float *w, global half *a, global float *x32, uint S, uint D, float eps, uint cs, uint keep, uint at, uint K) {
    uint sg = get_sub_group_id(), r = get_group_id(1);
    X += (ulong)r * S * D; c += r * cs;
    float e = 0.f, v[48];
    for (uint i = sg * 16, j = 0; i < D; i += 256, ++j) {
        float t = 0.f;
        for (uint s = 0; s < S; ++s) t = mad(c[s], RD(X + s * D + i), t);
        e = mad(t, t, e);
        v[j] = t;
    }
    float k = 1.f / sqrt(work_group_reduce_add(e) / D + eps);
    for (uint i = sg * 16, j = 0; i < D; i += 256, ++j) {
        float t = v[j] * k * RD(w + i);
        WR_H(a + A_AT(r, at + i, K), t);
        if (keep) WR(x32 + (ulong)r * D + i, t);
    }
}

// Wie nano_layernorm, eine Gruppe je Zeile. Ein- und Ausgabe im Format a.
#define RD_H(p) convert_float(as_half(intel_sub_group_block_read_us((const global ushort *)(p))))
kernel SG16 WG(256) void pre_layernorm(const global half *x, const global float *w, const global float *b, global half *a, uint D, float eps) {
    uint sg = get_sub_group_id(), r = get_group_id(1);
    float s = 0.f, q = 0.f;
    for (uint i = sg * 16; i < D; i += 256) s += RD_H(x + A_AT(r, i, D));
    float m = work_group_reduce_add(s) / D;
    for (uint i = sg * 16; i < D; i += 256) { float v = RD_H(x + A_AT(r, i, D)) - m; q = mad(v, v, q); }
    float k = 1.f / sqrt(work_group_reduce_add(q) / D + eps);
    for (uint i = sg * 16; i < D; i += 256) WR_H(a + A_AT(r, i, D), mad((RD_H(x + A_AT(r, i, D)) - m) * k, RD(w + i), RD(b + i)));
}

// y [Zeilen][K] ins Format a, mit act durch die gekappte ReLU². Zeilen hinter dem Ende werden 0.
kernel SG16 void pre_pack(const global float *y, global half *a, uint rows, uint K, uint act) {
    uint i = get_global_id(0) / 16 * 16, r0 = get_global_id(1) * 8;
    ushort8 h = 0;
    for (uint r = 0; r < min(rows - r0, 8u); ++r) { float v = RD(y + (ulong)(r0 + r) * K + i); h[r] = as_ushort(convert_half_rte(act ? relu2(v) : v)); }
    intel_sub_group_block_write_us8((global ushort *)a + A_AT(r0, i, K), h);
}

// X[s] = mix[s] X[s] + write[s] (y + y2), y2 nur mit two (MoE: geteilter Experte). Dabei entstehen gleich die Eingänge der `outs` Stufen,
// die als nächste lesen, wie in pre_norm: a1 aus c1 und w1, a2 aus c2 und w2. Sonst käme X dafür noch einmal aus dem VRAM.
// D ist immer 3072, aber ein Argument: Durch eine feste Zahl teilt der Übersetzer anders, und nach einer Pause rechnet pre_norm.
kernel SG16 WG(256) void pre_hc_write(global float *X, const global float *mix, const global float *wr, const global float *y, const global float *y2, uint two,
                                      const global float *c1, const global float *w1, global half *a1, const global float *c2, const global float *w2, global half *a2, uint outs, float eps, uint D) {
    enum { S = 3 };
    uint sg = get_sub_group_id(), r = get_group_id(1);
    X += (ulong)r * S * D; y += (ulong)r * D; y2 += (ulong)r * D;
    float v1[12], v2[12], e1 = 0.f, e2 = 0.f;
    UNROLL for (uint j = 0; j < 12; ++j) {
        uint i = sg * 16 + j * 256;
        float v = RD(y + i), t1 = 0.f, t2 = 0.f;
        if (two) v += RD(y2 + i);
        UNROLL for (uint s = 0; s < S; ++s) {
            float n = mad(mix[s], RD(X + s * D + i), wr[s] * v);
            WR(X + s * D + i, n);
            if (outs > 0) t1 = mad(c1[s], n, t1);
            if (outs > 1) t2 = mad(c2[s], n, t2);
        }
        v1[j] = t1; e1 = mad(t1, t1, e1);
        v2[j] = t2; e2 = mad(t2, t2, e2);
    }
    if (outs > 0) {
        float k = 1.f / sqrt(work_group_reduce_add(e1) / D + eps);
        UNROLL for (uint j = 0; j < 12; ++j) { uint i = sg * 16 + j * 256; WR_H(a1 + A_AT(r, i, D), v1[j] * k * RD(w1 + i)); }
    }
    if (outs > 1) {
        float k = 1.f / sqrt(work_group_reduce_add(e2) / D + eps);
        UNROLL for (uint j = 0; j < 12; ++j) { uint i = sg * 16 + j * 256; WR_H(a2 + A_AT(r, i, D), v2[j] * k * RD(w2 + i)); }
    }
}

// ---- DeltaProduct. Den Zustand rechnet ik_nano_dp. ----
// Faltung, SiLU und Längen von q und k, eine Untergruppe je 128 Kanäle. pr [M][18528], hist Ring [8][16896].
kernel SG16 void pre_dp_mix(const global float *pr, const global float *cw, const global float *hist, global float *co, uint pos) {
    uint h = get_global_id(0) / 16, l = get_sub_group_local_id(), r = get_global_id(1), at = h * 128;
    const global float *row[4];
    for (uint t = 0; t < 4; ++t) row[t] = (r + t >= 3 ? pr + (ulong)(r + t - 3) * DP_P : hist + (pos + r + t + DP_RING - 3) % DP_RING * DP_C) + at;
    float a = 0.f, v[8];
    for (uint i = 0; i < 8; ++i) {
        float4 w = vload4(at + i * 16 + l, cw);
        float x = w.w * RD(row[3] + i * 16);
        for (uint t = 0; t < 3; ++t) x = mad(w[t], RD(row[t] + i * 16), x);
        v[i] = silu(x);
        a = mad(v[i], v[i], a);
    }
    float k = 1.f;
    if (h < 96) k = 1.f / sqrt(sub_group_reduce_add(a) + 1e-6f);
    if (h < 24) k *= 0.08838834764831845f;
    for (uint i = 0; i < 8; ++i) WR(co + (ulong)r * DP_C + at + i * 16, h < 96 ? v[i] * k : v[i]);
}
// Danach: die letzten drei Zeilen in den Ring. Achse 1 läuft über min(M, 3) Zeilen.
kernel SG16 void pre_dp_hist(const global float *pr, global float *hist, uint pos, uint M) {
    uint i = get_global_id(0) / 16 * 16, r = M - 1 - get_global_id(1);
    WR(hist + (pos + r) % DP_RING * DP_C + i, RD(pr + (ulong)r * DP_P + i));
}
// Gate vor der Norm, je Kopf 64 Werte, Ausgabe im Format a.
kernel SG16 void pre_dp_out(const global float *o, const global float *pr, const global float *w, global half *a, float eps) {
    uint h = get_global_id(0) / 16 * 64, r = get_global_id(1);
    o += (ulong)r * 1536 + h; pr += (ulong)r * DP_P + DP_C + h;
    float v[4], e = 0.f;
    for (uint i = 0; i < 4; ++i) { v[i] = RD(o + i * 16) * silu(RD(pr + i * 16)); e = mad(v[i], v[i], e); }
    float k = 1.f / sqrt(sub_group_reduce_add(e) / 64.f + eps);
    for (uint i = 0; i < 4; ++i) WR_H(a + A_AT(r, h + i * 16, 1536), v[i] * k * RD(w + h + i * 16));
}

// ---- Attention. pr [M][4752], pos ist die Position der ersten Zeile. K, V und Indexschlüssel stehen ab Spalte at von P: 4096 von
// 4752, im MTP-Block 0 von 640. Dessen eine Schicht braucht für den Prompt nur diese drei, sein Ausgang wird nicht gelesen. ----
kernel SG16 WG(16) void pre_kv_put(const global float *pr, global KVT *ks, global KVT *vs, uint pos, uint P, uint at) {
    uint r = get_global_id(1);
    pr += (ulong)r * P + at;
    if (get_group_id(0)) kv_store(pr + 256, vs, pos + r); else kv_store(pr, ks, pos + r);
}
// LayerNorm der Indexschlüssel und Ablage wie nano_ix_put. Eine Untergruppe je Zeile.
kernel SG16 WG(16) void pre_ix_key(const global float *pr, const global float *w, const global float *b, global IXT *ks, float eps, uint pos, uint P, uint col) {
    uint r = get_global_id(1), at = pos + r;
    float v[8], s = 0.f, q = 0.f;
    pr += (ulong)r * P + col + 512;
    for (uint i = 0; i < 8; ++i) { v[i] = RD(pr + i * 16); s += v[i]; }
    float m = sub_group_reduce_add(s) / 128;
    for (uint i = 0; i < 8; ++i) { v[i] -= m; q = mad(v[i], v[i], q); }
    float k = 1.f / sqrt(sub_group_reduce_add(q) / 128 + eps);
    for (uint i = 0; i < 8; ++i) v[i] = mad(v[i] * k, RD(w + i * 16), RD(b + i * 16));
#ifdef IX_I8
    s = 0.f;
    for (uint i = 0; i < 8; ++i) s = max(s, fabs(v[i]));
    s = ix_step(sub_group_reduce_max(s));
    if (get_sub_group_local_id() == 0) IX_PUT_SC(ks, at, s);
#endif
    for (uint i = 0; i < 8; ++i) IX_PUT(ks, at, i * 16 + get_sub_group_local_id(), v[i], s);
}
// Scores von acht Zeilen gegen 16 Schlüssel. q im Format a mit 4 M Zeilen (Kopf je Zeile) und K = 128.
// score [M][stride], Schlüssel hinter der eigenen Position bekommen -INF.
kernel SG16 void pre_ix_score(const global half *q, const global IXT *k, const global float *pr, global float *score, uint M, uint pos, uint stride) {
    uint b = get_global_id(0) / 16, r0 = get_global_id(1) * 8, key = b * 16 + get_sub_group_local_id();
    float8 acc[4] = {0, 0, 0, 0};
    const uint tiles = (min(M - r0, 8u) + 1) / 2; // je zwei Zeilen ein 8er-Block, dahinter endet der Puffer
    k += (ulong)b * IX_TILE;
    for (uint s = 0; s < 8; ++s) {
        int8 w;
#ifdef IX_I8
        half16 v = convert_half16(as_char16(intel_sub_group_block_read_uc16((const global uchar *)k + s * 256)));
        for (uint p = 0; p < 8; ++p) w[p] = as_int((half2)(v[2 * p], v[2 * p + 1]));
#else
        for (uint p = 0; p < 8; ++p) w[p] = as_int((ushort2)(intel_sub_group_block_read_us((const global ushort *)k + (s * 16 + 2 * p) * 16), intel_sub_group_block_read_us((const global ushort *)k + (s * 16 + 2 * p + 1) * 16)));
#endif
        for (uint j = 0; j < tiles; ++j) acc[j] = MAD16(intel_sub_group_block_read_us8((const global ushort *)q + ((ulong)(r0 / 2 + j) * 8 + s) * 128), w, acc[j]);
    }
    // Blocklesen außerhalb der Verzweigung: An der Kausalitätsgrenze nimmt sie nur ein Teil der Spuren.
    const float scale = IX_SC(k);
    for (uint r = 0; r < min(M - r0, 8u); ++r) {
        const global float *hw = pr + (ulong)(r0 + r) * AT_P + 4736;
        float t = 0.f;
        for (uint h = 0; h < 4; ++h) t = mad(max(acc[r / 2][r % 2 * 4 + h], 0.f), hw[h], t);
        WR(score + (ulong)(r0 + r) * stride + b * 16, key <= pos + r0 + r ? t * scale : -INFINITY);
    }
}

// ---- Experten. Kacheln wie in flash_experts.cl: tiles[t] = (Platz im Pool in 64 Byte, erster 8er-Block, Zeilen bis 256, 0),
// slot[8 * Block + i] = Zeile * TOP + Rang, ~0 für Fülleinträge. ----
kernel SG16 void pre_pack_tiles(const global float *x, global half *a, const global uint *slot, uint K, uint stride) {
    uint i = get_global_id(0) / 16 * 16, t = get_global_id(1);
    ushort8 h = 0;
    for (uint r = 0; r < 8; ++r) { uint s = slot[t * 8 + r]; if (s != ~0u) h[r] = as_ushort(convert_half_rte(RD(x + (ulong)(s / TOP) * stride + i))); }
    intel_sub_group_block_write_us8((global ushort *)a + A_AT(t * 8, i, K), h);
}
