// Nur für nano_cpu.py: OpenCL-Fassungen der Kernel, die auf der Karte in esimd_nano.cpp stehen (ESIMD läuft nicht auf der CPU-Laufzeit).
// Hinter kernels/nano.cl übersetzt.

// Zustand über alle Zeilen, je Untergruppe zwei der 1536 voneinander unabhängigen Wertzeilen. out [M][1536].
kernel SG16 void pre_dp_step(global float *S, const global float *co, const global float *pr, const global float *dt, const global float *a, global float *out, uint M) {
    enum { R = 2 };
    uint row = get_global_id(0) / 16 * R, h = row / 64, l = get_sub_group_local_id();
    global float *st = S + row * 128;
    float s[R][8], kv[8];
    for (uint r = 0; r < R; ++r) for (uint i = 0; i < 8; ++i) s[r][i] = RD(st + r * 128 + i * 16);
    for (uint t = 0; t < M; ++t, co += DP_C, pr += DP_P) {
        float d = pr[18432 + h] + dt[h];
        d = exp(a[h] * (max(d, 0.f) + log1p(exp(-fabs(d)))));
        for (uint r = 0; r < R; ++r) for (uint i = 0; i < 8; ++i) s[r][i] *= d;
        for (uint p = 0; p < 3; ++p) {
            const global float *k = co + (24 + p * 24 + h) * 128, *v = co + 96 * 128 + p * 1536 + row;
            float b = squash(pr[18456 + p * 24 + h]);
            for (uint i = 0; i < 8; ++i) kv[i] = RD(k + i * 16);
            for (uint r = 0; r < R; ++r) {
                float x = 0.f;
                for (uint i = 0; i < 8; ++i) x = mad(s[r][i], kv[i], x);
                x = (v[r] - sub_group_reduce_add(x)) * b;
                for (uint i = 0; i < 8; ++i) s[r][i] = mad(x, kv[i], s[r][i]);
            }
        }
        for (uint i = 0; i < 8; ++i) kv[i] = RD(co + h * 128 + i * 16);
        for (uint r = 0; r < R; ++r) {
            float x = 0.f;
            for (uint i = 0; i < 8; ++i) x = mad(s[r][i], kv[i], x);
            x = sub_group_reduce_add(x);
            if (l == 0) out[(ulong)t * 1536 + row + r] = x;
        }
    }
    for (uint r = 0; r < R; ++r) for (uint i = 0; i < 8; ++i) WR(st + r * 128 + i * 16, s[r][i]);
}
// Eine Gruppe je Zeile: Scores, Softmax und Wertsumme über n = min(pos + r + 1, top) Einträge. ids nur, wenn mehr als top
// Positionen da sind, sonst alle der Reihe nach. slm: Anteile FP16 [16][2048], später Teilsummen [64][16][16].
// KV_RD8: 128 Werte ab c im Format a, KV_RDH: 16 Werte ab c, beide ohne Skala.
#if defined(KV_I4)
inline ushort8 kv_rd8(const global uchar *p) { ulong8 w = vload8(0, (const global ulong *)p); ushort8 h; UNROLL for (uint i = 0; i < 8; ++i) h[i] = as_ushort(convert_half(nib(w[i]))); return h; }
#define KV_RD8(p, c) kv_rd8((p) + (c) / 2)
#define KV_RDH(p, c) convert_half(KV_RD(p, c))
#elif defined(KV_HALF)
#define KV_RD8(p, c) intel_sub_group_block_read_us8((const global ushort *)((p) + (c)))
#define KV_RDH(p, c) as_half(intel_sub_group_block_read_us((const global ushort *)((p) + (c))))
#else
#define KV_RD8(p, c) as_ushort8(convert_half8_rte(as_float8(intel_sub_group_block_read8((const global uint *)((p) + (c))))))
#define KV_RDH(p, c) convert_half_rte(RD((p) + (c)))
#endif
// row: Zeile in a, in der die erste landet.
kernel SG16 WG(1024) void pre_attn(const global float *pr, const global KVT *k, const global KVT *v, const global uint *ids, global half *a, uint pos, uint top, uint row,
                                   local float *slm, local uint *qt, local float *red) {
    uint sg = get_sub_group_id(), l = get_sub_group_local_id(), r = get_group_id(1), n = min(pos + r + 1, top);
    bool all = pos + r + 1 <= top;
    pr += (ulong)r * AT_P; ids += (ulong)r * top;
    // Query als [128 Paare][16 Köpfe]
    for (uint p = sg; p < 128; p += 64) qt[p * 16 + l] = as_uint(convert_half2_rte(vload2(0, pr + l * 256 + p * 2)));
    barrier(CLK_LOCAL_MEM_FENCE);
    float8 s[4];
    float m = -INFINITY, z = 0.f;
    UNROLL for (uint u = 0; u < 4; ++u) {
        uint j = (u * 64 + sg) * 8;
        float8 f = 0.f;
        if (j < n) {
            const global KVT *row[8];
            float8 sc;
            UNROLL for (uint i = 0; i < 8; ++i) { uint x = min(j + i, n - 1), at = all ? x : ids[x]; row[i] = KV_ROW(k, at); sc[i] = KV_SC(k, at); }
            for (uint c = 0; c < 256; c += 128) {
                ushort8 kv[8];
                UNROLL for (uint i = 0; i < 8; ++i) kv[i] = KV_RD8(row[i], c);
                UNROLL for (uint x = 0; x < 8; ++x) {
                    int8 w;
                    ushort8 t;
                    UNROLL for (uint p = 0; p < 8; ++p) { w[p] = qt[(c / 2 + x * 8 + p) * 16 + l]; t[p] = kv[p][x]; }
                    f = MAD16(t, w, f);
                }
            }
            f *= sc * (1.f / 16.f);
            UNROLL for (uint i = 0; i < 8; ++i) if (j + i < n) m = fmax(m, f[i]);
        }
        s[u] = f;
    }
    red[sg * 16 + l] = m;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint i = 0; i < 64; ++i) m = fmax(m, red[i * 16 + l]);
    barrier(CLK_LOCAL_MEM_FENCE);
    local half *P = (local half *)slm;
    UNROLL for (uint u = 0; u < 4; ++u) UNROLL for (uint i = 0; i < 8; ++i) {
        uint j = (u * 64 + sg) * 8 + i;
        half p = j < n ? convert_half_rte(exp(s[u][i] - m)) : 0.h;
        P[l * 2048 + j] = p;
        z += convert_float(p);
    }
    red[sg * 16 + l] = z;
    barrier(CLK_LOCAL_MEM_FENCE);
    // 16 Spaltenblöcke mal 4 Zeilenabschnitte
    uint col = sg % 16, cut = sg / 16;
    float8 lo = 0.f, hi = 0.f;
    for (uint j = cut * 16; j < n; j += 64) {
        int8 w;
        ushort8 pl, ph;
        for (uint p = 0; p < 8; ++p) {
            uint x = j + 2 * p;
            uint ie = min(x, n - 1), io = min(x + 1, n - 1);
            if (!all) { ie = ids[ie]; io = ids[io]; }
            half e = x < n ? KV_RDH(KV_ROW(v, ie), col * 16) * convert_half_rte(KV_SC(v, ie)) : 0.h;
            half o = x + 1 < n ? KV_RDH(KV_ROW(v, io), col * 16) * convert_half_rte(KV_SC(v, io)) : 0.h;
            w[p] = as_int((half2)(e, o));
            pl[p] = as_ushort(P[p * 2048 + j + l]);
            ph[p] = as_ushort(P[(p + 8) * 2048 + j + l]);
        }
        lo = MAD16(pl, w, lo); hi = MAD16(ph, w, hi);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint h = 0; h < 8; ++h) { slm[(sg * 16 + h) * 16 + l] = lo[h]; slm[(sg * 16 + h + 8) * 16 + l] = hi[h]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint h = cut * 4; h < cut * 4 + 4; ++h) {
        float t = 0.f, y = 0.f;
        for (uint c = 0; c < 4; ++c) t += slm[((c * 16 + col) * 16 + h) * 16 + l];
        for (uint i = l; i < 64; i += 16) y += red[i * 16 + h];
        WR_H(a + A_AT(row + r, h * 256 + col * 16, 4096), t / sub_group_reduce_add(y));
    }
}

// Ein Byte trägt das Paar (2p, 2p + 1). Der Zweierexponent kommt als FP32-Faktor, jeder Wert ab 2^-24 ist in FP16 exakt.
inline uint mx_pair(uint q, float e) {
    ushort2 n = (ushort2)(q & 15, q >> 4);
    return as_uint(convert_half2_rte(convert_float2(as_half2((n & (ushort)7) << (ushort)9 | (n & (ushort)8) << (ushort)12)) * e));
}
// Eine Gruppe rechnet eine Kachel auf 64 Ausgabespalten. Je 256 K-Werte entpacken alle 32 Untergruppen zusammen (je zwei
// Spalten) in den SLM, danach rechnet jede 16 Zeilen mal 32 Spalten. up: ReLU² ins Format a, down: FP32 nach out[slot].
kernel SG16 WG(512) void pre_tiles_mx(const global half *a, const global uchar *pool, const global uint4 *tiles, const global uint *slot, global half *mid, global float *out,
                                      uint N, uint K, uint off, uint down, local uint *B) {
    uint sg = get_sub_group_id(), l = get_sub_group_local_id(), n0 = get_group_id(0) * 64;
    uint4 tile = tiles[get_group_id(1)];
    uint m = sg / 2, c = sg % 2 * 32, t8 = tile.y + m * 2;
    const global uchar *w = pool + (ulong)tile.x * 64 + off, *ex = w + (ulong)N * (K / 2);
    const global ushort *a0 = (const global ushort *)a + (ulong)t8 * (K / 16) * 128, *a1 = a0 + (ulong)(K / 16) * 128;
    bool r0 = m * 16 < tile.z, r1 = m * 16 + 8 < tile.z;
    float8 y00 = 0.f, y01 = 0.f, y10 = 0.f, y11 = 0.f;
    for (uint k0 = 0; k0 < K; k0 += 256) {
        for (uint i = sg * 2; i < sg * 2 + 2; ++i) {
            uchar8 q = intel_sub_group_block_read_uc8(w + (ulong)(n0 + i) * (K / 2) + k0 / 2);
            uchar8 e = vload8(0, ex + (ulong)(n0 + i) * (K / 32) + k0 / 32);
            for (uint s = 0; s < 8; ++s) B[(s * 16 + l) * 64 + i] = mx_pair(q[s], as_float(((uint)e[s] + 14) << 23));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (r0) for (uint s = 0; s < 16; ++s) {
            int8 w0, w1;
            for (uint p = 0; p < 8; ++p) { w0[p] = B[(s * 8 + p) * 64 + c + l]; w1[p] = B[(s * 8 + p) * 64 + c + 16 + l]; }
            ushort8 x = intel_sub_group_block_read_us8(a0 + (k0 / 16 + s) * 128);
            y00 = MAD16(x, w0, y00); y01 = MAD16(x, w1, y01);
            if (r1) { x = intel_sub_group_block_read_us8(a1 + (k0 / 16 + s) * 128); y10 = MAD16(x, w0, y10); y11 = MAD16(x, w1, y11); }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!r0) return;
    for (uint r = 0; r < (r1 ? 16 : 8); ++r) {
        float v0 = r < 8 ? y00[r] : y10[r - 8], v1 = r < 8 ? y01[r] : y11[r - 8];
        if (down) {
            uint to = slot[t8 * 8 + r];
            if (to != ~0u) { WR(out + (ulong)to * N + n0 + c, v0); WR(out + (ulong)to * N + n0 + c + 16, v1); }
        } else { WR_H(mid + A_AT(t8 * 8 + r, n0 + c, N), relu2(v0)); WR_H(mid + A_AT(t8 * 8 + r, n0 + c + 16, N), relu2(v1)); }
    }
}
