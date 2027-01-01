#pragma OPENCL EXTENSION cl_khr_fp16 : enable
// Ikarus Neubau · Zwischenkernel (Opus). Mathematik 1:1 nach ikarus-prefill/src/forward.rs (Codex),
// Zeilen [R][dim] f32 dicht, Schnittstelle NEUBAU-001 #81.

// Maße je Modell. Ohne -DFLASH_NEXT bleibt der Qwen4-Maschinencode unverändert.
#ifdef FLASH_NEXT
#define IK_EXPERTS 512
#define IK_TOP 10
#define IK_DIM 2560
#define IK_GDN_V 48
#define IK_GDN_QKVZ IK_GDN_CONV // das Gate liegt in einem eigenen Bereich
#else
#define IK_EXPERTS 256
#define IK_TOP 8
#define IK_DIM 2048
#define IK_GDN_V 32
#define IK_GDN_QKVZ (IK_GDN_CONV + 128 * IK_GDN_V)
#endif
// Vier Ströme je Zeile; Arbeitsgruppe der Kernel mit 8 Spalten je Work-Item.
#define IK_S (4 * IK_DIM)
#define IK_WG (IK_DIM / 8)
#define IK_GDN_CONV (4096 + 128 * IK_GDN_V)
#define IK_GDN_PACKED (IK_GDN_CONV + 2 * IK_GDN_V)

inline float ik_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

inline float ik_bf16(ushort b) { return as_float(((uint)b) << 16); }

// Summe über eine Workgroup aus 16 Untergruppen à 16.
inline float ik_wg_sum(float v, __local float *tmp) {
    v = sub_group_reduce_add(v);
    const uint sg = get_sub_group_id();
    if (get_sub_group_local_id() == 0) tmp[sg] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    float t = get_sub_group_local_id() < get_num_sub_groups() ? tmp[get_sub_group_local_id()] : 0.0f;
    t = sub_group_reduce_add(t);
    barrier(CLK_LOCAL_MEM_FENCE);
    return t;
}

// RMS-Norm je Gruppe (forward.rs `norm`/`grouped`): y = x / sqrt(mean(x²) + eps) * w.
// Element (r, g, i) liegt bei r*row_stride + g*group_stride + i; Gewicht bei g*w_stride + i
// (w_stride = 0: ein Gewicht für alle Gruppen, z. B. GDN-Ausgang, q/k-Norm). In-place erlaubt.
// Gitter: Gruppen (groups, rows), Workgroup 256.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_group_rmsnorm(__global const float *x, __global const float *w, __global float *y,
                               uint gdim, uint row_stride, uint group_stride, uint w_stride, float eps) {
    __local float tmp[16];
    const uint g = get_group_id(0), r = get_group_id(1), lid = get_local_id(0), n = get_local_size(0);
    const ulong base = (ulong)r * row_stride + (ulong)g * group_stride;
    float s = 0.0f;
    for (uint i = lid; i < gdim; i += n) { const float v = x[base + i]; s = mad(v, v, s); }
    s = ik_wg_sum(s, tmp);
    const float inv = rsqrt(s / (float)gdim + eps);
    __global const float *wg = w + (ulong)g * w_stride;
    for (uint i = lid; i < gdim; i += n) y[base + i] = x[base + i] * inv * wg[i];
}

// HC nach der Abwärtsprojektion (forward.rs `mix`): p [R][n_proj] → lo [R][n_lo] = u·σ(u), u = p/4;
// inj [R][n_proj-n_lo] = Rest (Inject-Skalen; bei output_hc n_proj = n_lo, kein Inject).
// Gitter: (n_proj, R), Workgroup 16·k.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_hc_pre(__global const float *p, __global float *lo, __global float *inj, uint n_proj, uint n_lo) {
    const uint i = get_global_id(0), r = get_global_id(1);
    if (i >= n_proj) return;
    const float v = p[(ulong)r * n_proj + i];
    if (i < n_lo) { const float u = 0.25f * v; lo[(ulong)r * n_lo + i] = u * ik_sigmoid(u); }
    else inj[(ulong)r * (n_proj - n_lo) + (i - n_lo)] = v;
}

// HC-Mix (forward.rs `mix`): x[r][i] = ¼ Σ_s xn[r][s·dim+i] · σ(g[r][s·dim+i]), 4 Ströme.
// Gitter: (dim, R).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_hc_mix(__global const float *xn, __global const float *g, __global float *x, uint dim) {
    const uint i = get_global_id(0), r = get_global_id(1);
    if (i >= dim) return;
    const ulong b = (ulong)r * 4 * dim + i;
    float acc = 0.0f;
    for (uint s = 0; s < 4; ++s) acc = mad(xn[b + s * dim], ik_sigmoid(g[b + s * dim]), acc);
    x[(ulong)r * dim + i] = 0.25f * acc;
}

// HC-Scatter (forward.rs `scatter`): hc[r][s][i] += y[r][i] · 2σ(inj[r][s]/4).
// Gitter: (dim, R).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_hc_scatter(__global float *hc, __global const float *y, __global const float *inj, uint dim) {
    const uint i = get_global_id(0), r = get_global_id(1);
    if (i >= dim) return;
    const float v = y[(ulong)r * dim + i];
    const ulong b = (ulong)r * 4 * dim + i;
    for (uint s = 0; s < 4; ++s) hc[b + s * dim] += v * (2.0f * ik_sigmoid(0.25f * inj[r * 4 + s]));
}

// HC-Schritt in einem Durchlauf über hc [R][4][IK_DIM] (ersetzt Combine + Scatter + nächste RMS-Norm).
// flags 1: Scatter hc[r][s][i] += y_i · 2σ(inj[r][s]/4); flags 2: y_i = Combine
//   (shared_w[r]·y[r][i] + Σ_k top_w[r][k]·eo[r][k][i], sonst y_i = y[r][i]);
// flags 8: eo ist FP16 (half). flags 4: RMS-Norm je Strom (eps): inv[r][s] = 1/√(mean(hc²)+eps); xn (f32 [R][8192], falls ≠ 0)
//   bzw. xn16 (FP16 im XMX-A-Format [⌈R/8⌉][512][8][16], falls ≠ 0) = hc·inv·nw[s·2048+i].
//   a8/asc (falls ≠ 0): INT8 im A-Format für Neons mm_w8a8_sc32_packed (#191): a8[((r>>3)·256 + c>>5)·256 + (r&7)·32 + (c&31)],
//   asc[((r>>3)·256 + c>>5)·8 + (r&7)] = max|v| über 32 Spalten / 127; Rundung wie prefill_pack_dense_a_w8a8_sc32.
// flags 128: hc nicht zurückschreiben, nur normieren; flags 256: den so ausgelassenen Scatter (y0, inj0) zuerst nachholen.
// Gitter (1, R), WG IK_WG: jedes Work-Item 8 zusammenhängende Spalten (c0 = 8·lid) × 4 Ströme, Lade-/Speicherzugriffe als float8.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_hc_update(__global float *hc, __global const float *y, __global const float *inj,
                           __global const void *eo, __global const float *top_w, __global const float *shared_w,
                           __global const float *nw, __global float *xn, __global ushort *xn16, __global float *inv,
                           uint flags, uint rows, float eps, __global char *a8, __global float *asc,
                           __global const float *y0, __global const float *inj0) {
    const uint r = get_group_id(1), lid = get_local_id(0), c0 = lid * 8;
    const ulong b = (ulong)r * IK_S;
    float8 h[4];
    if (flags & 64u) {
        // Neon-2: FP16 HC residual stream (10-bit mantissa, same 2B bandwidth as BF16).
        __global const half *hc16 = (__global const half *)hc;
        for (uint s = 0; s < 4; ++s) h[s] = vload_half8(0, hc16 + b + s * IK_DIM + c0);
    } else if (flags & 32u) {
        __global const ushort *hc16 = (__global const ushort *)hc;
        for (uint s = 0; s < 4; ++s) {
            const ushort8 v16 = vload8(0, hc16 + b + s * IK_DIM + c0);
            h[s] = as_float8(convert_uint8(v16) << 16u);
        }
    } else {
        for (uint s = 0; s < 4; ++s) h[s] = vload8(0, hc + b + s * IK_DIM + c0);
    }
    if (flags & 256u) {
        // Der vorige HC-Schritt hat nicht geschrieben (flags 128): seinen Scatter hier nachholen, gleiche Rechnung.
        const float8 v0 = vload8(0, y0 + (ulong)r * IK_DIM + c0);
        for (uint s = 0; s < 4; ++s) h[s] += v0 * (2.0f * ik_sigmoid(0.25f * inj0[r * 4 + s]));
    }
    if (flags & 1) {
        float8 v;
        if (flags & 16) {
            v = vload8(0, (__global const float *)eo + (ulong)r * IK_DIM + c0)
              + shared_w[r] * vload8(0, y + (ulong)r * IK_DIM + c0);
        } else if (flags & 2) {
            v = shared_w[r] * vload8(0, y + (ulong)r * IK_DIM + c0);
            for (uint k = 0; k < IK_TOP; ++k) {
                const ulong ei = ((ulong)r * IK_TOP + k) * IK_DIM + c0;
                const float8 e = (flags & 8) ? vload_half8(0, (__global const half *)eo + ei) : vload8(0, (__global const float *)eo + ei);
                v = mad((float8)(top_w[r * IK_TOP + k]), e, v);
            }
        } else v = vload8(0, y + (ulong)r * IK_DIM + c0);
        if (flags & 64u) {
            // Neon-2: Store updated HC in IEEE FP16 (RNE) and keep rounded value for inv/xn.
            __global ushort *hc16 = (__global ushort *)hc;
            for (uint s = 0; s < 4; ++s) {
                h[s] += v * (2.0f * ik_sigmoid(0.25f * inj[r * 4 + s]));
                const half8 hf = convert_half8_rte(h[s]);
                vstore8(as_ushort8(hf), 0, hc16 + b + s * IK_DIM + c0);
                h[s] = convert_float8(hf);
            }
        } else if (flags & 32u) {
            __global ushort *hc16 = (__global ushort *)hc;
            for (uint s = 0; s < 4; ++s) {
                h[s] += v * (2.0f * ik_sigmoid(0.25f * inj[r * 4 + s]));
                const uint8 u = as_uint8(h[s]);
                const ushort8 bf = convert_ushort8((u + (uint8)(0x7FFFu) + ((u >> 16u) & (uint8)(1u))) >> 16u);
                vstore8(bf, 0, hc16 + b + s * IK_DIM + c0);
                h[s] = as_float8(convert_uint8(bf) << 16u);
            }
        } else {
            for (uint s = 0; s < 4; ++s) {
                h[s] += v * (2.0f * ik_sigmoid(0.25f * inj[r * 4 + s]));
                if (!(flags & 128u)) vstore8(h[s], 0, hc + b + s * IK_DIM + c0);
            }
        }
    }
    if (!(flags & 4)) return;
    // Neon-2: 0-ULP batch-4 SLM reduction (EXACT a40d2f5 stride-256 order, 2 barriers/row instead of 12!).
    __local float sq[4][IK_DIM];
    __local float tmp4[4][IK_WG / 16];
    for (uint s = 0; s < 4; ++s) vstore8(h[s], 0, sq[s] + c0);
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint sg = get_sub_group_id();
    const uint sgl = get_sub_group_local_id();
    const uint nsg = get_num_sub_groups();
    for (uint s = 0; s < 4; ++s) {
        float q = 0.0f;
        for (uint j = 0; j < 8; ++j) { const float hv = sq[s][lid + IK_WG * j]; q = mad(hv, hv, q); }
        q = sub_group_reduce_add(q);
        if (sgl == 0) tmp4[s][sg] = q;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 0; s < 4; ++s) {
        float q = sub_group_reduce_add(sgl < nsg ? tmp4[s][sgl] : 0.0f);
#if IK_WG > 256
        // Mehr als 16 Untergruppen: der Rest der Teilsummen.
        q += sub_group_reduce_add(sgl + 16 < nsg ? tmp4[s][sgl + 16] : 0.0f);
#endif
        const float iv = rsqrt(q / (float)IK_DIM + eps);
        if (lid == 0) inv[r * 4 + s] = iv;
        const uint c = s * IK_DIM + c0;
        const float8 v = h[s] * iv * vload8(0, nw + c);
        if (xn) vstore8(v, 0, xn + b + c);
        if (xn16) vstore8(as_ushort8(convert_half8_rte(v)), 0, xn16 + (((ulong)(r >> 3) * (IK_S / 16) + (c >> 4)) << 7) + ((r & 7) << 4) + (c & 15));
        if (a8) {
            // 32er-Block = 4 benachbarte Lanes: Maximum per Shuffle, ohne SLM.
            const float8 av = fabs(v);
            float mx = fmax(fmax(fmax(av.s0, av.s1), fmax(av.s2, av.s3)), fmax(fmax(av.s4, av.s5), fmax(av.s6, av.s7)));
            mx = fmax(mx, intel_sub_group_shuffle_xor(mx, 1u));
            mx = fmax(mx, intel_sub_group_shuffle_xor(mx, 2u));
            const float inv8 = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
            const ulong t = (ulong)(r >> 3) * (IK_S / 32) + (c >> 5);
            vstore8(convert_char8_sat_rte(v * inv8), 0, a8 + t * 256 + (r & 7) * 32 + (c & 31));
            if ((c & 31) == 0) asc[t * 8 + (r & 7)] = mx * (1.0f / 127.0f);
        }
    }
    // Fehlende Zeilen der letzten 8er-Kachel nullen (wie prefill_pack_a_f16 bzw. der INT8-Packer).
    if (xn16 && r == rows - 1)
        for (uint rr = rows; rr < ((rows + 7) & ~7u); ++rr)
            for (uint c = lid; c < IK_S; c += IK_WG)
                xn16[(((ulong)(rr >> 3) * (IK_S / 16) + (c >> 4)) << 7) + ((rr & 7) << 4) + (c & 15)] = 0;
    if (a8 && r == rows - 1)
        for (uint rr = rows; rr < ((rows + 7) & ~7u); ++rr) {
            for (uint c = lid; c < IK_S; c += IK_WG) a8[((ulong)(rr >> 3) * (IK_S / 32) + (c >> 5)) * 256 + (rr & 7) * 32 + (c & 31)] = 0;
            asc[((ulong)(rr >> 3) * (IK_S / 32) + lid) * 8 + (rr & 7)] = 0.0f;
        }
}

// HC-Mix ohne xn-Puffer: x[r][i] = ¼ Σ_s (hc[r][s][i]·inv[r][s]·nw[s·dim+i]) · σ(g[r][s][i]). Gitter (dim, R).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_hc_mix_inv(__global const float *hc, __global const float *nw, __global const float *inv,
                            __global const void *g, __global float *x, uint dim, uint g16) {
    const uint i = get_global_id(0), r = get_global_id(1);
    if (i >= dim) return;
    const ulong b = (ulong)r * 4 * dim + i;
    float acc = 0.0f;
    for (uint s = 0; s < 4; ++s) {
        const float gv = g16 ? vload_half(b + s * dim, (__global const half *)g) : ((__global const float *)g)[b + s * dim];
        acc = mad(hc[b + s * dim] * inv[r * 4 + s] * nw[s * dim + i], ik_sigmoid(gv), acc);
    }
    x[(ulong)r * dim + i] = 0.25f * acc;
}

// Wie ik_hc_mix_inv für dim = IK_DIM, Gitter (1, R), WG IK_WG, 8 zusammenhängende Spalten je Work-Item (float8).
// a8/asc (falls ≠ 0): x zusätzlich als INT8 im A-Format für Neons mm_w8a8_packed (sc = 128, b36718d):
//   a8[((r>>3)·64 + i>>5)·256 + (r&7)·32 + (i&31)], asc[((r>>3)·16 + i>>7)·8 + (r&7)] = max|x| über 128 Spalten / 127,
//   Rundung wie prefill_pack_dense_a_w8a8; ein 128er-Block = eine Subgruppe.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_hc_mix_inv8(__global const float *hc, __global const float *nw, __global const float *inv,
                             __global const void *g, __global float *x, uint g16, uint rows,
                             __global char *a8, __global float *asc) {
    const uint r = get_group_id(1), lid = get_local_id(0), i = lid * 8;
    const ulong b = (ulong)r * IK_S + i;
    float8 acc = (float8)(0.0f);
    for (uint s = 0; s < 4; ++s) {
        const float8 gv = g16 ? vload_half8(0, (__global const half *)g + b + s * IK_DIM) : vload8(0, (__global const float *)g + b + s * IK_DIM);
        const float8 sg = 1.0f / (1.0f + exp(-gv));
        acc = mad(vload8(0, hc + b + s * IK_DIM) * inv[r * 4 + s] * vload8(0, nw + s * IK_DIM + i), sg, acc);
    }
    const float8 v = 0.25f * acc;
    vstore8(v, 0, x + (ulong)r * IK_DIM + i);
    if (a8) {
        const float8 av = fabs(v);
        const float mx = sub_group_reduce_max(fmax(fmax(fmax(av.s0, av.s1), fmax(av.s2, av.s3)), fmax(fmax(av.s4, av.s5), fmax(av.s6, av.s7))));
        const float iv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
        vstore8(convert_char8_sat_rte(v * iv), 0, a8 + ((ulong)(r >> 3) * (IK_DIM / 32) + (i >> 5)) * 256 + (r & 7) * 32 + (i & 31));
        if ((i & 127) == 0) asc[((ulong)(r >> 3) * (IK_DIM / 128) + (i >> 7)) * 8 + (r & 7)] = mx * (1.0f / 127.0f);
        if (r == rows - 1)
            for (uint rr = rows; rr < ((rows + 7) & ~7u); ++rr) {
                vstore8((char8)(0), 0, a8 + ((ulong)(rr >> 3) * (IK_DIM / 32) + (i >> 5)) * 256 + (rr & 7) * 32 + (i & 31));
                if ((i & 127) == 0) asc[((ulong)(rr >> 3) * (IK_DIM / 128) + (i >> 7)) * 8 + (rr & 7)] = 0.0f;
            }
    }
}

// Embedding (forward.rs `step`): hc[r][s][i] = token_embd[ids[r]][i] (BF16) für alle 4 Ströme.
// Gitter: (dim, R).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_embed_bf16(__global const ushort *emb, __global const uint *ids, __global float *hc, uint dim) {
    const uint i = get_global_id(0), r = get_global_id(1);
    if (i >= dim) return;
    const float v = ik_bf16(emb[(ulong)ids[r] * dim + i]);
    const ulong b = (ulong)r * 4 * dim + i;
    for (uint s = 0; s < 4; ++s) hc[b + s * dim] = v;
}

#pragma OPENCL EXTENSION cl_khr_fp64 : enable

// RMS-Norm je Kopf mit Ausgangsgate (forward.rs `gdn`: norm(out, ssm_norm) · σ(z)).
// y[r][g·gdim+i] = x / sqrt(mean(x²)+eps) · w[i] · σ(z[r·z_stride + g·gdim + i]). Gitter (groups, R), WG 16·k.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_norm_gate(__global const float *x, __global const float *w, __global const float *z,
                           __global float *y, uint gdim, uint row_stride, uint z_stride, float eps) {
    __local float tmp[16];
    const uint g = get_group_id(0), r = get_group_id(1), lid = get_local_id(0), n = get_local_size(0);
    const ulong b = (ulong)r * row_stride + (ulong)g * gdim;
    const ulong zb = (ulong)r * z_stride + (ulong)g * gdim;
    float s = 0.0f;
    for (uint i = lid; i < gdim; i += n) { const float v = x[b + i]; s = mad(v, v, s); }
    s = ik_wg_sum(s, tmp);
    const float inv = rsqrt(s / (float)gdim + eps);
    for (uint i = lid; i < gdim; i += n) y[b + i] = x[b + i] * inv * w[i] * ik_sigmoid(z[zb + i]);
}

// 128 zusammenhängende Werte ab `at` in einem Zugriff: v[i] = Wert 16·i + Lane. `h16`: Puffer in FP16 statt FP32.
inline void ik_lade128(__global const void *p, ulong at, uint h16, float *v) {
    if (h16) {
        const ushort8 u = intel_sub_group_block_read_us8((__global const ushort *)p + at);
        v[0] = convert_float(as_half(u.s0)); v[1] = convert_float(as_half(u.s1)); v[2] = convert_float(as_half(u.s2)); v[3] = convert_float(as_half(u.s3));
        v[4] = convert_float(as_half(u.s4)); v[5] = convert_float(as_half(u.s5)); v[6] = convert_float(as_half(u.s6)); v[7] = convert_float(as_half(u.s7));
    } else {
        const uint8 u = intel_sub_group_block_read8((__global const uint *)p + at);
        v[0] = as_float(u.s0); v[1] = as_float(u.s1); v[2] = as_float(u.s2); v[3] = as_float(u.s3);
        v[4] = as_float(u.s4); v[5] = as_float(u.s5); v[6] = as_float(u.s6); v[7] = as_float(u.s7);
    }
}

// ik_norm_gate (gdim = 128) mit Ausgabe in FP16-Kacheln [R/8][groups·8][8][16] für XMX. Summen wie dort: 8 Teilsummen zu 16.
// Gitter (groups, ⌈R/8⌉), WG 16: eine Untergruppe rechnet einen Kopf in 8 Zeilen.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void ik_norm_gate_a16(__global const float *x, __global const float *w, __global const float *z, __global ushort *a16,
                               uint rows, uint groups, uint row_stride, uint z_stride, float eps) {
    const uint g = get_group_id(0), mt = get_group_id(1), l = get_sub_group_local_id();
    float wk[8];
    ushort y[8][8]; // [Teil][Zeile]
    _Pragma("unroll") for (uint k = 0u; k < 8u; ++k) wk[k] = w[k * 16u + l];
    _Pragma("unroll") for (uint r = 0u; r < 8u; ++r) {
        const uint row = mt * 8u + r;
        if (row < rows) {
            float v[8], zv[8], part = 0.0f;
            ik_lade128(x, (ulong)row * row_stride + (ulong)g * 128ul, 0u, v);
            ik_lade128(z, (ulong)row * z_stride + (ulong)g * 128ul, 0u, zv);
            _Pragma("unroll") for (uint k = 0u; k < 8u; ++k) {
                const float sk = sub_group_reduce_add(mad(v[k], v[k], 0.0f));
                if (l == k) part = sk;
            }
            const float inv = rsqrt(sub_group_reduce_add(part) / 128.0f + eps);
            _Pragma("unroll") for (uint k = 0u; k < 8u; ++k) y[k][r] = as_ushort(convert_half_rte(v[k] * inv * wk[k] * ik_sigmoid(zv[k])));
        } else {
            _Pragma("unroll") for (uint k = 0u; k < 8u; ++k) y[k][r] = 0;
        }
    }
    __global ushort *dst = a16 + ((ulong)mt * groups + g) * 1024ul;
    _Pragma("unroll") for (uint k = 0u; k < 8u; ++k) intel_sub_group_block_write_us8(dst + k * 128u, vload8(0, y[k]));
}

// Neon-2: 0-ULP Fusion von ik_norm_gate (gdim=128) + prefill_pack_dense_a_w8a8 (sc=128) fuer gw.out (ssm_out).
// Gitter: (groups=32, ceil(rows/8), 1), WG 16 (1 Subgroup = 1 Kopf a 128 Elemente = 1 W8A8-Scale-Gruppe).
// Summenreihenfolge bitgleich zu ik_norm_gate (8 Subgruppen-Summen je 16 Elemente in Ordnung 0..7),
// 0 SLM, 0 Barrieren, w wird ueber 8 Zeilen wiederverwendet.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void ik_norm_gate_i8(__global const float *x, __global const float *w, __global const void *z,
                              __global char *a_i8, __global float *a_sc,
                              uint rows, uint groups, uint row_stride, uint z_stride, float eps, uint z16) {
    const uint g = get_group_id(0);
    const uint mt = get_group_id(1);
    const uint l = get_sub_group_local_id();
    const uint k_tiles = groups * 4u;
    float wk[8];
    _Pragma("unroll") for (uint k = 0u; k < 8u; ++k) wk[k] = w[k * 16u + l];
    __global char *dst_base = a_i8 + ((size_t)mt * k_tiles + g * 4u) * 256ul;
    __global float *dst_sc = a_sc + ((size_t)mt * groups + g) * 8ul;
    _Pragma("unroll") for (uint r = 0u; r < 8u; ++r) {
        const uint row = mt * 8u + r;
        if (row < rows) {
            const ulong b = (ulong)row * row_stride + (ulong)g * 128ul;
            const ulong zb = (ulong)row * z_stride + (ulong)g * 128ul;
            float v[8], zv[8];
            float sg_part = 0.0f;
            ik_lade128(x, b, 0u, v);
            ik_lade128(z, zb, z16, zv);
            _Pragma("unroll") for (uint k = 0u; k < 8u; ++k) {
                const float sk = sub_group_reduce_add(mad(v[k], v[k], 0.0f));
                if (l == k) sg_part = sk;
            }
            const float s = sub_group_reduce_add(sg_part);
            const float inv = rsqrt(s / 128.0f + eps);
            float yv[8];
            float lmx = 0.0f;
            _Pragma("unroll") for (uint k = 0u; k < 8u; ++k) {
                yv[k] = v[k] * inv * wk[k] * ik_sigmoid(zv[k]);
                lmx = fmax(lmx, fabs(yv[k]));
            }
            const float mx = sub_group_reduce_max(lmx);
            const float sc = mx * (1.0f / 127.0f);
            const float inv8 = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
            _Pragma("unroll") for (uint k = 0u; k < 8u; ++k) {
                const uint sub = k >> 1u;
                const uint in_sub = (k & 1u) * 16u + l;
                dst_base[(size_t)sub * 256ul + r * 32u + in_sub] = convert_char_sat_rte(yv[k] * inv8);
            }
            if (l == 0u) dst_sc[r] = sc;
        } else {
            _Pragma("unroll") for (uint k = 0u; k < 8u; ++k) {
                const uint sub = k >> 1u;
                const uint in_sub = (k & 1u) * 16u + l;
                dst_base[(size_t)sub * 256ul + r * 32u + in_sub] = (char)0;
            }
            if (l == 0u) dst_sc[r] = 0.0f;
        }
    }
}

// PLE-Gate (forward.rs `ple`): kn, qn [R][4·dim] gruppennormiert; v [R][dim].
// s = ⟨kn_s, qn_s⟩/√dim; gate = 0,5 bei s = 0, sonst σ(sign(s)·√max(|s|,1e-6)); gated[r][s·dim+i] = v[r][i]·gate.
// Gitter (4, R), WG 256.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_ple_gate(__global const float *kn, __global const float *qn, __global const float *v,
                          __global float *gated, uint dim) {
    __local float tmp[16];
    const uint s = get_group_id(0), r = get_group_id(1), lid = get_local_id(0), n = get_local_size(0);
    const ulong b = ((ulong)r * 4 + s) * dim;
    float acc = 0.0f;
    for (uint i = lid; i < dim; i += n) acc = mad(kn[b + i], qn[b + i], acc);
    const float sc = ik_wg_sum(acc, tmp) / sqrt((float)dim);
    const float gate = sc == 0.0f ? 0.5f : ik_sigmoid(copysign(sqrt(fmax(fabs(sc), 1e-6f)), sc));
    for (uint i = lid; i < dim; i += n) gated[b + i] = v[(ulong)r * dim + i] * gate;
}

// Kausale Faltung je Kanal, 4 Abgriffe mit Abstand D, SiLU (forward.rs `History::push`).
// Gewicht w[c·4+j] (j = 3 jüngster), f32 oder bf16. Zustand: die letzten 3·D Eingaben, ältester zuerst,
// [3D][C]; fehlende Vorgeschichte ist 0. Gitter (C, ⌈R/IK_CONV_ROWS⌉): ein Work-Item je Kanal und
// Zeilenblock; Eingaben vor Zeile 0 kommen aus dem Zustand. Den Zustand schreibt danach ik_conv_state_*.
// mode 0: y[r·ys+c] = silu(conv).  mode 1 (PLE): y[r·ys+c] += add[r·ys+c] + silu(conv).
#define IK_CONV_ROWS 8
#define IK_CONV(NAME, STATE, D)                                                                            \
__attribute__((intel_reqd_sub_group_size(16)))                                                            \
__kernel void NAME(__global const float *src, uint src_stride, __global const float *state,              \
                   __global const void *w, uint w_bf16, __global float *y, uint y_stride,                 \
                   __global const float *add, uint mode, uint C, uint R) {                                \
    const uint c = get_global_id(0);                                                                       \
    const uint r0 = get_global_id(1) * IK_CONV_ROWS;                                                       \
    if (c >= C || r0 >= R) return;                                                                         \
    float h[3 * D];                                                                                        \
    _Pragma("unroll") for (uint p = 0; p < 3 * D; ++p) {                                                   \
        const int rr = (int)r0 - 3 * D + (int)p;                                                           \
        h[p] = rr >= 0 ? src[(ulong)rr * src_stride + c] : state[(ulong)(3 * D + rr) * C + c];             \
    }                                                                                                      \
    float k[4];                                                                                            \
    _Pragma("unroll") for (uint j = 0; j < 4; ++j)                                                         \
        k[j] = w_bf16 ? ik_bf16(((__global const ushort *)w)[(ulong)c * 4 + j])                           \
                      : ((__global const float *)w)[(ulong)c * 4 + j];                                     \
    const uint r1 = min(r0 + IK_CONV_ROWS, R);                                                             \
    for (uint r = r0; r < r1; ++r) {                                                                       \
        const float x = src[(ulong)r * src_stride + c];                                                    \
        float v = k[3] * x;                                                                                \
        _Pragma("unroll") for (uint j = 0; j < 3; ++j) v = mad(k[j], h[j * D], v);                         \
        const float o = v * ik_sigmoid(v);                                                                 \
        const ulong yi = (ulong)r * y_stride + c;                                                          \
        if (mode == 0) y[yi] = o; else y[yi] += add[yi] + o;                                               \
        _Pragma("unroll") for (uint p = 0; p + 1 < 3 * D; ++p) h[p] = h[p + 1];                            \
        h[3 * D - 1] = x;                                                                                  \
    }                                                                                                      \
}                                                                                                          \
/* Zustand fortschreiben: die letzten 3·D Eingaben (aus src, bei R < 3D teils aus dem alten Zustand). */  \
__attribute__((intel_reqd_sub_group_size(16)))                                                            \
__kernel void STATE(__global const float *src, uint src_stride, __global float *state, uint C, uint R) {  \
    const uint c = get_global_id(0);                                                                       \
    if (c >= C) return;                                                                                    \
    float h[3 * D];                                                                                        \
    _Pragma("unroll") for (uint p = 0; p < 3 * D; ++p) {                                                   \
        const int rr = (int)R - 3 * D + (int)p;                                                            \
        h[p] = rr >= 0 ? src[(ulong)rr * src_stride + c] : state[(ulong)(3 * D + rr) * C + c];             \
    }                                                                                                      \
    _Pragma("unroll") for (uint p = 0; p < 3 * D; ++p) state[(ulong)p * C + c] = h[p];                     \
}
IK_CONV(ik_conv4_silu_d1, ik_conv_state_d1, 1)
IK_CONV(ik_conv4_silu_d3, ik_conv_state_d3, 3)

// ik_conv_state_d1 für Eingaben in FP16 (qkvz, IKARUS_F16_QKV); der Zustand bleibt FP32. Gitter (C, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_conv_state_d1_h(__global const half *src, uint src_stride, __global float *state, uint C, uint R) {
    const uint c = get_global_id(0);
    if (c >= C) return;
    float h[3];
    _Pragma("unroll") for (uint p = 0; p < 3; ++p) {
        const int rr = (int)R - 3 + (int)p;
        h[p] = rr >= 0 ? vload_half((ulong)rr * src_stride + c, src) : state[(ulong)(3 + rr) * C + c];
    }
    _Pragma("unroll") for (uint p = 0; p < 3; ++p) state[(ulong)p * C + c] = h[p];
}

// B-Decode (#553-3): ik_conv4_silu_d1 + ik_conv_state_d1 für R unabhängige Slots mit je einem Token, Zustand
// [3][C] je Zeile über state_ptrs[r]. Gleiche Rechnung wie R = 1 im Einzelaufruf, den Zustand schreibt dasselbe
// Work-Item nach dem Lesen fort (eigener Kanal). Gitter (⌈C/64⌉·64, R), WG 64.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_conv4_silu_d1_batch(__global const float *src, uint src_stride, __global const ulong *state_ptrs,
                                     __global const void *w, uint w_bf16, __global float *y, uint y_stride,
                                     uint C, uint R) {
    const uint c = get_global_id(0), r = get_global_id(1);
    if (c >= C || r >= R) return;
    __global float *state = (__global float *)(uintptr_t)state_ptrs[r];
    float h[3];
    _Pragma("unroll") for (uint p = 0; p < 3; ++p) h[p] = state[(ulong)p * C + c];
    float k[4];
    _Pragma("unroll") for (uint j = 0; j < 4; ++j)
        k[j] = w_bf16 ? ik_bf16(((__global const ushort *)w)[(ulong)c * 4 + j])
                      : ((__global const float *)w)[(ulong)c * 4 + j];
    const float x = src[(ulong)r * src_stride + c];
    float v = k[3] * x;
    _Pragma("unroll") for (uint j = 0; j < 3; ++j) v = mad(k[j], h[j], v);
    y[(ulong)r * y_stride + c] = v * ik_sigmoid(v);
    state[c] = h[1];
    state[(ulong)C + c] = h[2];
    state[2ul * C + c] = x;
}

// GDN-Vorbereitung (forward.rs `gdn`): packed [R][8256], die ersten 8192 hat ik_conv4 geschrieben.
// Köpfe 0..31 (q: 0..15, k: 16..31, je 128): L2-Norm x/√(Σx²+1e-6). Gruppe 32: β = σ(ab[h]),
// Zerfall = exp(a[h]·softplus(ab[32+h]+bias[h])). Gitter (33, R), WG 16.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_gdn_prep(__global float *packed, __global const float *ab, __global const float *a,
                          __global const float *bias) {
    const uint g = get_group_id(0), r = get_group_id(1), l = get_sub_group_local_id();
    __global float *p = packed + (ulong)r * IK_GDN_PACKED;
    if (g < 32) {
        __global float *hd = p + g * 128;
        float v[8], s = 0.0f;
        for (uint i = 0; i < 8; ++i) { v[i] = hd[l + 16 * i]; s = mad(v[i], v[i], s); }
        s = sub_group_reduce_add(s);
        const float inv = rsqrt(s + 1e-6f);
        for (uint i = 0; i < 8; ++i) hd[l + 16 * i] = v[i] * inv;
    } else {
        __global const float *abr = ab + (ulong)r * (2 * IK_GDN_V);
        for (uint h = l; h < IK_GDN_V; h += 16) {
            p[IK_GDN_CONV + h] = ik_sigmoid(abr[h]);
            const float u = abr[IK_GDN_V + h] + bias[h];
            p[IK_GDN_CONV + IK_GDN_V + h] = exp(a[h] * (fmax(u, 0.0f) + log1p(exp(-fabs(u)))));
        }
    }
}

// Neon-2: Fusionierte Prefill-GDN-Vorbereitung (ik_conv4_silu_d1 + ik_gdn_prep in 1 Start, 0 DRAM-Roundtrip auf packed).
// Gitter: (IK_GDN_CONV/128 + 1, ceil(R/32), 1), WG 16 (1 Subgroup = 1 Kopf a 128 Kanaele = 8 Kanaele/Lane l+16*i).
// Gewichte k0..k3 werden einmal vor der 32-Zeilen-Schleife in Register gehoistet (32x weniger Gewichts-Loads, 0-ULP bitgleich).
#define IK_GDN_PREP_ROWS 32
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void ik_gdn_prefill_prep(__global const void *src, __global const float *state,
                                  __global const void *w, uint w_bf16,
                                  __global const float *ab, __global const float *a, __global const float *bias,
                                  __global float *packed, uint R, uint src16) {
    const uint g = get_group_id(0);
    const uint r0 = get_group_id(1) * IK_GDN_PREP_ROWS;
    const uint l = get_sub_group_local_id();
    if (r0 >= R) return;
    const uint r1 = min(r0 + IK_GDN_PREP_ROWS, R);
    if (g == IK_GDN_CONV / 128) {
        for (uint r = r0; r < r1; ++r) {
            __global const float *abr = ab + (ulong)r * (2 * IK_GDN_V);
            __global float *p = packed + (ulong)r * IK_GDN_PACKED;
            for (uint h = l; h < IK_GDN_V; h += 16u) {
                p[IK_GDN_CONV + h] = ik_sigmoid(abr[h]);
                const float u = abr[IK_GDN_V + h] + bias[h];
                p[IK_GDN_CONV + IK_GDN_V + h] = exp(a[h] * (fmax(u, 0.0f) + log1p(exp(-fabs(u)))));
            }
        }
        return;
    }
    const uint base_c = g * 128u + l;
    float h0[8], h1[8], h2[8];
    {
        // Die drei Zeilen vor dem Block: aus dem Abschnitt oder aus dem Zustand.
        const ulong at = g * 128ul;
        const int rr = (int)r0;
        if (rr >= 3) ik_lade128(src, (ulong)(rr - 3) * IK_GDN_QKVZ + at, src16, h0); else ik_lade128(state, (ulong)rr * IK_GDN_CONV + at, 0u, h0);
        if (rr >= 2) ik_lade128(src, (ulong)(rr - 2) * IK_GDN_QKVZ + at, src16, h1); else ik_lade128(state, (ulong)(1 + rr) * IK_GDN_CONV + at, 0u, h1);
        if (rr >= 1) ik_lade128(src, (ulong)(rr - 1) * IK_GDN_QKVZ + at, src16, h2); else ik_lade128(state, (ulong)(2 + rr) * IK_GDN_CONV + at, 0u, h2);
    }
    float k0[8], k1[8], k2[8], k3[8];
    _Pragma("unroll") for (uint i = 0u; i < 8u; ++i) {
        const uint c = base_c + 16u * i;
        if (w_bf16) {
            __global const ushort *wp = ((__global const ushort *)w) + (ulong)c * 4ul;
            k0[i] = ik_bf16(wp[0]); k1[i] = ik_bf16(wp[1]); k2[i] = ik_bf16(wp[2]); k3[i] = ik_bf16(wp[3]);
        } else {
            __global const float *wp = ((__global const float *)w) + (ulong)c * 4ul;
            k0[i] = wp[0]; k1[i] = wp[1]; k2[i] = wp[2]; k3[i] = wp[3];
        }
    }
    for (uint r = r0; r < r1; ++r) {
        float o[8];
        float s = 0.0f, xv[8];
        ik_lade128(src, (ulong)r * IK_GDN_QKVZ + g * 128ul, src16, xv);
        _Pragma("unroll") for (uint i = 0u; i < 8u; ++i) {
            const float x = xv[i];
            float v = k3[i] * x;
            v = mad(k0[i], h0[i], v);
            v = mad(k1[i], h1[i], v);
            v = mad(k2[i], h2[i], v);
            o[i] = v * ik_sigmoid(v);
            if (g < 32u) s = mad(o[i], o[i], s);
            h0[i] = h1[i]; h1[i] = h2[i]; h2[i] = x;
        }
        __global float *dst = packed + (ulong)r * IK_GDN_PACKED + base_c;
        if (g < 32u) {
            s = sub_group_reduce_add(s);
            const float inv = rsqrt(s + 1e-6f);
            _Pragma("unroll") for (uint i = 0u; i < 8u; ++i) dst[16u * i] = o[i] * inv;
        } else {
            _Pragma("unroll") for (uint i = 0u; i < 8u; ++i) dst[16u * i] = o[i];
        }
    }
}

// Exakte IEEE-754-Tabelle fuer pow(1e7, -(double)i / 32.0), i = 0..31 (spart 7,2 Mio. FP64-pow()-Aufrufe @ 32K!).
__constant double IK_ROPE_INV_FREQ[32] = {
    0x1.0000000000000p+0,  0x1.3566562253c7ep-1,  0x1.75f034d79e965p-2,  0x1.c3f06b4e265cep-3,
    0x1.111aedafb9a9dp-3,  0x1.4a12ad8379eb8p-4,  0x1.8eec7def5d56cp-5,  0x1.e222ec75094e2p-6,
    0x1.235a71c5ee5ccp-6,  0x1.6020a364b1284p-7,  0x1.a99428b3d26b3p-8,  0x1.012cfaad0da13p-8,
    0x1.36d219065ac0cp-9,  0x1.77a7d87ee61b0p-10, 0x1.c603c39630446p-11, 0x1.125c04ab2d71fp-11,
    0x1.4b96be9c2da2cp-12, 0x1.90c181b38fe22p-13, 0x1.e459c57e28a47p-14, 0x1.24b0fd0e890d4p-14,
    0x1.61bea2721385fp-15, 0x1.ab88830de4ad5p-16, 0x1.025b57369650bp-16, 0x1.383f8796f72a9p-17,
    0x1.7961810874a9fp-18, 0x1.c8198c91f9fccp-19, 0x1.139e9527f964ep-19, 0x1.4d1c97f4e952fp-20,
    0x1.9298ace36f12ep-21, 0x1.e69338f8adcd3p-22, 0x1.26091b11c8665p-22, 0x1.635e883bbc816p-23
};

// q/k-Norm und RoPE (forward.rs `qsa`/`rotate`): je Kopf RMS-Norm über ndim mit gemeinsamem Gewicht,
// dann Drehung der Paare (d, d+32), d < 32, Winkel pos·1e7^(-d/32) in double, pos = pos0 + r.
// Element (r, h, i) bei r·row_stride + h·head_stride + i. Gitter (heads, R), WG 256 (ndim ≤ 512).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_norm_rope(__global float *x, __global const float *w, uint ndim, uint row_stride,
                           uint head_stride, uint pos0, __global const uint *pos3) {
    __local float tmp[16];
    const uint h = get_group_id(0), r = get_group_id(1), lid = get_local_id(0), n = get_local_size(0);
    __global float *v = x + (ulong)r * row_stride + (ulong)h * head_stride;
    float s = 0.0f;
    for (uint i = lid; i < ndim; i += n) s = mad(v[i], v[i], s);
    s = ik_wg_sum(s, tmp);
    const float inv = rsqrt(s / (float)ndim + 1e-6f);
    for (uint i = lid; i < ndim; i += n) {
        if (i < 32) {
            // pos3: je Zeile (t, h, w), die Paare wechseln sich ab (M-RoPE). Bei Text sind alle drei gleich pos0 + r.
            const double pos = (double)(pos3 != 0 ? pos3[r * 3 + i % 3] : pos0 + r);
            const double ang = pos * IK_ROPE_INV_FREQ[i];
            double cs;
            const double sn = sincos(ang, &cs);
            const double a = (double)(v[i] * inv * w[i]), b = (double)(v[i + 32] * inv * w[i + 32]);
            v[i] = (float)(a * cs - b * sn);
            v[i + 32] = (float)(a * sn + b * cs);
        } else if (i >= 64) {
            v[i] = v[i] * inv * w[i];
        }
    }
}

// cos/sin zu ik_norm_rope für die Zeilen pos0 + r (nur Text): Sie hängen weder am Kopf noch an der Schicht, einmal je
// Abschnitt genügt. tab[r][i] = (cos, sin), i < 32. Gitter (1, R).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(32, 1, 1)))
__kernel void ik_rope_tab(__global double2 *tab, uint pos0) {
    const uint i = get_local_id(0), r = get_group_id(1);
    double cs;
    const double sn = sincos((double)(pos0 + r) * IK_ROPE_INV_FREQ[i], &cs);
    tab[(ulong)r * 32 + i] = (double2)(cs, sn);
}

// ik_norm_rope mit der Tabelle aus ik_rope_tab, bitgleich.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_norm_rope_tab(__global float *x, __global const float *w, uint ndim, uint row_stride,
                               uint head_stride, __global const double2 *tab) {
    __local float tmp[16];
    const uint h = get_group_id(0), r = get_group_id(1), lid = get_local_id(0), n = get_local_size(0);
    __global float *v = x + (ulong)r * row_stride + (ulong)h * head_stride;
    float s = 0.0f;
    for (uint i = lid; i < ndim; i += n) s = mad(v[i], v[i], s);
    s = ik_wg_sum(s, tmp);
    const float inv = rsqrt(s / (float)ndim + 1e-6f);
    for (uint i = lid; i < ndim; i += n) {
        if (i < 32) {
            const double2 t = tab[(ulong)r * 32 + i];
            const double a = (double)(v[i] * inv * w[i]), b = (double)(v[i + 32] * inv * w[i + 32]);
            v[i] = (float)(a * t.x - b * t.y);
            v[i + 32] = (float)(a * t.y + b * t.x);
        } else if (i >= 64) {
            v[i] = v[i] * inv * w[i];
        }
    }
}

// Decode: HC-Scatter + RMS-Norm des nächsten Mix in einem Start, bitgleich zu ik_hc_scatter + ik_group_rmsnorm
// (gdim IK_DIM, 4 Gruppen, WG 256): gleiche Rechnung je Element, gleiche Summenreihenfolge (Work-Item t: i = t + 256·j,
// j = 0..IK_NJ-1, mad; dann ik_wg_sum). Die 8 Werte (Flash-Next 10) bleiben im Register statt erneut gelesen zu werden.
// Gitter (4, R): eine Workgroup je Strom s.
#define IK_NJ (IK_DIM / 256)
// Teiler wie in ik_group_rmsnorm erst zur Laufzeit bekannt: Mit der festen Zahl 2560 rundet der Übersetzer q / n + eps anders,
// sichtbar bei kleinen Strömen, wo eps zählt (hcu_check). Bei 2048 ist der Kehrwert exakt.
#ifdef FLASH_NEXT
#define IK_NORM_DIM ((float)(uint)(get_local_size(0) * IK_NJ))
#else
#define IK_NORM_DIM 2048.0f
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_hc_scatter_norm(__global float *hc, __global const float *y, __global const float *inj,
                                 __global const float *nw, __global float *xn, float eps) {
    __local float tmp[16];
    const uint s = get_group_id(0), r = get_group_id(1), lid = get_local_id(0);
    const ulong b = ((ulong)r * 4 + s) * IK_DIM;
    const float sc = 2.0f * ik_sigmoid(0.25f * inj[r * 4 + s]);
    // Alle Ladevorgänge zuerst (unabhängig, überlappen), dann rechnen: gleiche Rechnung, gleiche Reihenfolge.
    float h[IK_NJ], yv[IK_NJ], w[IK_NJ];
    #pragma unroll
    for (uint j = 0; j < IK_NJ; ++j) { const uint i = lid + 256 * j; h[j] = hc[b + i]; yv[j] = y[(ulong)r * IK_DIM + i]; w[j] = nw[s * IK_DIM + i]; }
    float q = 0.0f;
    #pragma unroll
    for (uint j = 0; j < IK_NJ; ++j) {
        h[j] = h[j] + yv[j] * sc;
        q = mad(h[j], h[j], q);
    }
    #pragma unroll
    for (uint j = 0; j < IK_NJ; ++j) hc[b + lid + 256 * j] = h[j];
    q = ik_wg_sum(q, tmp);
    const float inv = rsqrt(q / IK_NORM_DIM + eps);
    #pragma unroll
    for (uint j = 0; j < IK_NJ; ++j) xn[b + lid + 256 * j] = h[j] * inv * w[j];
}

// NaN hat keinen Rang: Ist eine Zeile kaputt, bekämen sonst mehrere Experten Platz 0, und die übrigen Plätze behielten alten
// Speicher als Expertennummer, also als Adresse. Als -INFINITY sind immer acht Nummern gültig. Ist die ganze Zeile NaN,
// bleiben die Gewichte NaN (exp(-inf + inf)), und der Host meldet den Fehler.
inline float ik_rankable(const float v) { return isnan(v) ? -INFINITY : v; }

// Wie ik_router_top8, Auswahl über Rang statt 8 serieller Runden: Work-Item t zählt, wie viele Logits vor seinem
// liegen (größer, bei Gleichstand kleinere ID). Rang < 8 → Platz. Ergebnis identisch (exakte Auswahl, gleiche
// Gleichstandsregel), Softmax und Skalarprodukt unverändert. Gitter (1, R), WG 256 (= 256 Experten).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_router_top8_rank(__global const float *logits, __global const float *x, __global const float *w_sh,
                                  __global uint *top_ids, __global float *top_w, __global float *shared_w, uint dim) {
    __local float tmp[16];
    __local float lv[256];
    __local float sv[8];
    __local uint si[8];
    const uint r = get_group_id(1), lid = get_local_id(0), l = get_sub_group_local_id();
    const float mine = ik_rankable(logits[(ulong)r * 256 + lid]);
    lv[lid] = mine;
    // dim = 2048: 8 Werte je Work-Item, alle Ladevorgänge zuerst; Summe in derselben Reihenfolge wie ik_router_top8.
    float ws[8], xs[8];
    #pragma unroll
    for (uint j = 0; j < 8; ++j) { ws[j] = w_sh[lid + 256 * j]; xs[j] = x[(ulong)r * dim + lid + 256 * j]; }
    float d = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) d = mad(ws[j], xs[j], d);
    d = ik_wg_sum(d, tmp); // endet mit Barriere: lv ist sichtbar
    uint rank = 0;
    for (uint j = 0; j < 256; ++j) { const float o = lv[j]; rank += (o > mine) || (o == mine && j < lid); }
    if (rank < 8) { sv[rank] = mine; si[rank] = lid; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (get_sub_group_id() != 0) return;
    if (l == 0) shared_w[r] = ik_sigmoid(d);
    float val[8];
    for (uint k = 0; k < 8; ++k) val[k] = sv[k];
    float sum = 0.0f;
    for (uint k = 0; k < 8; ++k) sum += exp(val[k] - val[0]);
    if (l < 8) {
        float e = 0.0f;
        for (uint k = 0; k < 8; ++k) if (k == l) e = exp(val[k] - val[0]);
        top_ids[(ulong)r * 8 + l] = si[l];
        top_w[(ulong)r * 8 + l] = e / sum;
    }
}

// P1 Wave 2 (Neon): wie ik_router_top8_rank (0 ULP identisch), aber vektorisierte float4-SLM-Rangschleife
// (64 float4-Loads statt 256 Skalar-Loads) und direkte exp(sv[l] - val[0]) / sum ohne 8er-Suchschleife.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_router_top8_rank_v4(__global const float *logits, __global const float *x, __global const float *w_sh,
                                     __global uint *top_ids, __global float *top_w, __global float *shared_w, uint dim) {
    __local float tmp[16];
    __local float lv[256];
    __local float sv[8];
    __local uint si[8];
    const uint r = get_group_id(1), lid = get_local_id(0), l = get_sub_group_local_id();
    const float mine = ik_rankable(logits[(ulong)r * 256 + lid]);
    lv[lid] = mine;
    float ws[8], xs[8];
    #pragma unroll
    for (uint j = 0; j < 8; ++j) { ws[j] = w_sh[lid + 256 * j]; xs[j] = x[(ulong)r * dim + lid + 256 * j]; }
    float d = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) d = mad(ws[j], xs[j], d);
    d = ik_wg_sum(d, tmp);
    uint rank = 0;
    #pragma unroll 8
    for (uint j = 0; j < 256; j += 4) {
        const float4 o = vload4(j >> 2, lv);
        rank += (uint)((o.s0 > mine) || (o.s0 == mine && (j + 0u) < lid))
              + (uint)((o.s1 > mine) || (o.s1 == mine && (j + 1u) < lid))
              + (uint)((o.s2 > mine) || (o.s2 == mine && (j + 2u) < lid))
              + (uint)((o.s3 > mine) || (o.s3 == mine && (j + 3u) < lid));
    }
    if (rank < 8) { sv[rank] = mine; si[rank] = lid; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (get_sub_group_id() != 0) return;
    if (l == 0) shared_w[r] = ik_sigmoid(d);
    const float v0 = sv[0];
    float sum = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8; ++k) sum += exp(sv[k] - v0);
    if (l < 8) {
        top_ids[(ulong)r * 8 + l] = si[l];
        top_w[(ulong)r * 8 + l] = exp(sv[l] - v0) / sum;
    }
}

// MoE-Router (forward.rs `moe`): logits [R][256] → Top-8 absteigend (Gleichstand: kleinere ID zuerst),
// Gewichte softmax über die 8 relativ zum Maximum; shared_w[r] = σ(⟨w_sh, x[r]⟩).
// Gitter (1, R), WG 256: alle 16 Untergruppen teilen das Skalarprodukt, Untergruppe 0 wählt die Top-8.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_router_top8(__global const float *logits, __global const float *x, __global const float *w_sh,
                             __global uint *top_ids, __global float *top_w, __global float *shared_w, uint dim) {
    __local float tmp[16];
    const uint r = get_group_id(1), lid = get_local_id(0), l = get_sub_group_local_id();
    float d = 0.0f;
    for (uint i = lid; i < dim; i += get_local_size(0)) d = mad(w_sh[i], x[(ulong)r * dim + i], d);
    d = ik_wg_sum(d, tmp);
    if (get_sub_group_id() != 0) return;
    if (l == 0) shared_w[r] = ik_sigmoid(d);
    float v[IK_EXPERTS / 16];
    for (uint i = 0; i < IK_EXPERTS / 16; ++i) v[i] = ik_rankable(logits[(ulong)r * IK_EXPERTS + i * 16 + l]);
    uint ids[IK_TOP];
    float val[IK_TOP];
    for (uint k = 0; k < IK_TOP; ++k) {
        float best = -INFINITY; uint bi = 0xffffffffu;
        for (uint i = 0; i < IK_EXPERTS / 16; ++i) {
            const uint id = i * 16 + l;
            if (v[i] > best || (v[i] == best && id < bi)) { best = v[i]; bi = id; }
        }
        const float m = sub_group_reduce_max(best);
        const uint win = sub_group_reduce_min(best == m ? bi : 0xffffffffu);
        ids[k] = win; val[k] = m;
        for (uint i = 0; i < IK_EXPERTS / 16; ++i) if (i * 16 + l == win) v[i] = -INFINITY;
    }
    float sum = 0.0f;
    for (uint k = 0; k < IK_TOP; ++k) sum += exp(val[k] - val[0]);
    if (l < IK_TOP) {
        float e = 0.0f; uint id = 0;
        for (uint k = 0; k < IK_TOP; ++k) if (k == l) { e = exp(val[k] - val[0]); id = ids[k]; }
        top_ids[(ulong)r * IK_TOP + l] = id;
        top_w[(ulong)r * IK_TOP + l] = e / sum;
    }
}

// MoE-Combine: y[r][i] = Σ_k top_w[r][k]·eo[(r·8+k)·dim+i] + shared_w[r]·so[r·dim+i].
// eo in Slot-Reihenfolge (Zeile r, Rang k). Gitter (dim, R).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_moe_combine(__global const float *eo, __global const float *top_w, __global const float *so,
                             __global const float *shared_w, __global float *y, uint dim) {
    const uint i = get_global_id(0), r = get_global_id(1);
    if (i >= dim) return;
    float acc = shared_w[r] * so[(ulong)r * dim + i];
    for (uint k = 0; k < IK_TOP; ++k) acc = mad(top_w[r * IK_TOP + k], eo[((ulong)r * IK_TOP + k) * dim + i], acc);
    y[(ulong)r * dim + i] = acc;
}

// SwiGLU in place auf verschachteltem gate|up: gu [rows][2·n] → out [rows][n] = silu(gate)·up.
// Gitter (n, rows).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_swiglu(__global const float *g, __global const float *u, __global float *out, uint n) {
    const uint i = get_global_id(0), r = get_global_id(1);
    if (i >= n) return;
    const float a = g[(ulong)r * n + i];
    out[(ulong)r * n + i] = a * ik_sigmoid(a) * u[(ulong)r * n + i];
}

// Ergebnisse der CPU [n][h] aus dem RAM an ihre Stellen `at` in y. Gitter (h/16·16, n).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_put(__global const float *src, __global const uint *at, __global float *y, uint h) {
    const uint r = get_global_id(1), i = get_global_id(0) / 16 * 16;
    intel_sub_group_block_write((__global uint *)y + (ulong)at[r] * h + i, intel_sub_group_block_read((__global const uint *)src + (ulong)r * h + i));
}

// QSA ohne Indexer (Kontext ≤ 2048, also ≤ 512 Gruppen): alle vollständigen Gruppen wählen.
// groups [R][512] = 0..sel-1, counts[r] = sel = min((first+r+1)/4, 512). Gitter (512/64·…, R).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_groups_all(__global uint *groups, __global uint *counts, uint first) {
    const uint i = get_global_id(0), r = get_global_id(1);
    const uint sel = min((first + r + 1) / 4, 512u);
    if (i < 512) groups[(ulong)r * 512 + i] = i < sel ? i : 0;
    if (i == 0) counts[r] = sel;
}

// MTP (Block 40, dichte Attention ohne Indexer): die letzten höchstens 512 vollständigen Vierergruppen. Bis 2.048
// Positionen gleich ik_groups_all, darüber ein Fenster (Näherung, betrifft nur die Draft-Qualität). Gitter (8, R).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_groups_recent(__global uint *groups, __global uint *counts, uint first) {
    const uint i = get_global_id(0), r = get_global_id(1);
    const uint full = (first + r + 1) / 4;
    const uint sel = min(full, 512u), start = full - sel;
    if (i < 512) groups[(ulong)r * 512 + i] = i < sel ? start + i : 0;
    if (i == 0) counts[r] = sel;
}

// Draft-Kopf (XeStrata draft_vocab): Zeilen ids[g] der Matrix src (words u32 je Zeile) dicht nach dst. Gitter (n).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_gather_rows(__global const uint *src, __global const uint *ids, __global uint *dst, uint words) {
    const uint g = get_group_id(0), lid = get_local_id(0), n = get_local_size(0);
    __global const uint *s = src + (ulong)ids[g] * words;
    __global uint *d = dst + (ulong)g * words;
    for (uint i = lid; i < words; i += n) d[i] = s[i];
}

// Draft-Wahrscheinlichkeit (M4): Zwischensummen Σ exp(lg − max) je Workgroup. Gitter (64), Workgroup 256.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_softmax_part(__global const float *lg, __global const float *vmax, __global float *part, uint n) {
    __local float tmp[16];
    const float m = vmax[0];
    float s = 0.0f;
    for (uint i = get_global_id(0); i < n; i += get_global_size(0)) s += exp(lg[i] - m);
    s = ik_wg_sum(s, tmp);
    if (get_local_id(0) == 0) part[get_group_id(0)] = s;
}

// p = 1 / Σ part (64 Zwischensummen). Gitter (1), Workgroup 256.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_softmax_top(__global const float *part, __global float *out) {
    __local float tmp[16];
    const uint lid = get_local_id(0);
    float s = lid < 64 ? part[lid] : 0.0f;
    s = ik_wg_sum(s, tmp);
    if (lid == 0) out[0] = 1.0f / s;
}

// Sprachfilter (IKLFX001, Referenz: ikarus-sampler/src/langfix.rs `class_bias`): Zuschlag je Schriftklasse aus dem Zustand vor dem
// Ausgabekopf. tab = D [K][h], b [K], U [C][K]. Gitter (1, R), Workgroup 512: Untergruppe j rechnet Sprache j, danach
// Work-Item c die Klasse c. K ≤ 32, C ≤ 512.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_lang_bias(__global const float *hid, __global const float *tab, __global float *bias, uint h, uint K, uint C,
                           float beta, float t0, float t1, float rho) {
    __local float score[32];
    const uint r = get_group_id(1), c = get_local_id(0), j = get_sub_group_id();
    __global const float *x = hid + (ulong)r * h, *d = tab + (ulong)j * h, *b = tab + (ulong)K * h, *u = b + K + (ulong)c * K;
    if (j < K) {
        float s = 0.0f;
        for (uint i = get_sub_group_local_id(); i < h; i += 16) s = mad(d[i], x[i], s);
        s = sub_group_reduce_add(s);
        if (get_sub_group_local_id() == 0) score[j] = s + b[j];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c >= C) return;
    float top = -INFINITY, sum = 0.0f;
    for (uint l = 0; l < K; ++l) top = fmax(top, score[l]);
    for (uint l = 0; l < K; ++l) sum += exp(score[l] - top);
    // Die wahrscheinlichste Sprache hat 1 / sum.
    const float best = 1.0f / sum, least = fmin(best, rho);
    float mean = 0.0f, mild = -INFINITY;
    bool claimed = false;
    for (uint l = 0; l < K; ++l) {
        const float p = exp(score[l] - top) / sum;
        mean = mad(u[l], p, mean);
        claimed |= u[l] >= 0.0f;
        if (p >= least) mild = fmax(mild, u[l]);
    }
    if (t1 > t0) {
        const float g = clamp((best - t0) / (t1 - t0), 0.0f, 1.0f);
        mean = g * mean + (1.0f - g) * (claimed ? mild : 0.0f);
    }
    bias[(ulong)r * C + c] = beta * mean;
}

// lg[r][i] += bias[r][Klasse von i]. Gitter (V, R), Workgroup 256.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_lang_add(__global float *lg, __global const float *bias, __global const uchar *class_of, uint V, uint C) {
    const uint i = get_global_id(0), r = get_global_id(1);
    if (i < V) lg[(ulong)r * V + i] += bias[(ulong)r * C + class_of[i]];
}

// dst[0] = table[idx[0]]: argmax im Draft-Kopf → Token-ID (Verkettung der Entwürfe auf dem Gerät).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_map_id(__global const uint *idx, __global const uint *table, __global uint *dst) {
    if (get_global_id(0) == 0) dst[0] = table[idx[0]];
}

// MTP-Eingang (Block 40, XeStrata mtp.cpp, hnorm je Strom): X[r][s][0..dim) = rms(emb(ids[r]))·enorm,
// X[r][s][dim..2dim) = rms(R[r][s])·hnorm[s·dim..]. eh_proj [2dim → dim] rechnet dann je Strom W_e·e + W_h·h_s.
// Gitter (5, R), Workgroup 256: Gruppe 0..3 = Strom, 4 = Embedding (in alle 4 Ströme).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_mtp_eh_in(__global const ushort *emb, __global const uint *ids, __global const float *R,
                           __global const float *enorm, __global const float *hnorm, __global float *X, uint dim) {
    __local float tmp[16];
    const uint g = get_group_id(0), r = get_group_id(1), lid = get_local_id(0), n = get_local_size(0);
    __global float *xr = X + (ulong)r * 8 * dim;
    float s = 0.0f;
    if (g == 4) {
        __global const ushort *e = emb + (ulong)ids[r] * dim;
        for (uint i = lid; i < dim; i += n) { const float v = ik_bf16(e[i]); s = mad(v, v, s); }
        s = ik_wg_sum(s, tmp);
        const float inv = rsqrt(s / (float)dim + 1e-6f);
        for (uint i = lid; i < dim; i += n) {
            const float v = ik_bf16(e[i]) * inv * enorm[i];
            for (uint t = 0; t < 4; ++t) xr[(ulong)t * 2 * dim + i] = v;
        }
    } else {
        __global const float *x = R + ((ulong)r * 4 + g) * dim;
        for (uint i = lid; i < dim; i += n) { const float v = x[i]; s = mad(v, v, s); }
        s = ik_wg_sum(s, tmp);
        const float inv = rsqrt(s / (float)dim + 1e-6f);
        __global float *y = xr + (ulong)g * 2 * dim + dim;
        for (uint i = lid; i < dim; i += n) y[i] = x[i] * inv * hnorm[(ulong)g * dim + i];
    }
}

// Indexer: vollständige Vierergruppen aus rohen Indexschlüsseln bilden (forward.rs `group_key`).
// raw [R][128] f32, tail [3][128] f32 (ältester zuerst, für Positionen vor `first`),
// k_norm [128] f32, keys FP16 gepackt [Gruppe/16][128][16]. first = absolute Position von raw[0].
// Gitter: (neue Gruppen, 1, 1), Workgroup 16. Schreibt nur Gruppen mit g*4+4 <= first+rows.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_index_group(__global const float *raw, __global const float *tail,
                             __global const float *k_norm, __global half *keys,
                             uint first, uint rows, uint shift, __global const uint *pos3) {
    const uint lane = get_local_id(0);
    const uint g = first / 4 + get_group_id(0);
    if ((g + 1) * 4 > first + rows) return;
    const uint tail_len = first % 4;
    const uint old_base = first - tail_len;
    float v[8];
    _Pragma("unroll") for (uint i = 0; i < 8; ++i) {
        const uint d = lane + 16 * i;
        double sum = 0.0;
        _Pragma("unroll") for (uint m = 0; m < 4; ++m) {
            const uint t = 4 * g + m;
            const float x = t < first ? tail[(t - old_base) * 128 + d]
                                      : raw[(t - first) * 128 + d];
            sum += (double)x;
        }
        v[i] = (float)(sum * 0.25);
    }
    float s = 0.0f;
    _Pragma("unroll") for (uint i = 0; i < 8; ++i) s = mad(v[i], v[i], s);
    s = sub_group_reduce_add(s);
    const float inv = rsqrt(s / 128.0f + 1e-6f);
    _Pragma("unroll") for (uint i = 0; i < 8; ++i)
        v[i] = v[i] * inv * k_norm[lane + 16 * i];
    // pos3 zeigt auf Zelle `first`, der Gruppenanfang liegt bis zu drei Zellen davor.
    __global const uint *at = pos3 != 0 ? pos3 + ((int)(4 * g) - (int)first) * 3 : 0;
    _Pragma("unroll") for (uint i = 0; i < 2; ++i) {
        const uint d = lane + 16 * i;
        const double pos = (double)(at != 0 ? at[d % 3] : 4 * g + shift);
        const double ang = pos * pow(1e7, -(double)d / 32.0);
        const double sn = sin(ang), cs = cos(ang);
        const double a = (double)v[i], b = (double)v[i + 2];
        v[i] = (float)(a * cs - b * sn);
        v[i + 2] = (float)(a * sn + b * cs);
    }
    const uint base = (g / 16) * 2048 + (g % 16);
    _Pragma("unroll") for (uint i = 0; i < 8; ++i) {
        const uint d = lane + 16 * i;
        keys[base + d * 16] = convert_half_rte(v[i]);
    }
}

// Indexer: die letzten 0..3 rohen Zeilen des Abschnitts für den nächsten Abschnitt sichern.
// Gitter: (1, 1, 1), Workgroup 16. Der neue Rest ist ein Suffix des alten Restes + raw.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_index_tail(__global const float *raw, __global float *tail,
                            uint first, uint rows) {
    const uint lane = get_local_id(0);
    const uint total = first + rows;
    const uint new_len = total % 4;
    if (new_len == 0) return;
    const uint base = total - new_len;
    const uint old_len = first % 4;
    const uint old_base = first - old_len;
    for (uint p = 0; p < new_len; ++p) {
        const uint t = base + p;
        _Pragma("unroll") for (uint i = 0; i < 8; ++i) {
            const uint d = lane + 16 * i;
            const float v = t < first ? tail[(t - old_base) * 128 + d]
                                      : raw[(t - first) * 128 + d];
            tail[p * 128 + d] = v;
        }
    }
}

// Summe der Split-K-Teile: out[i] = Σ_s part[s·count + i]. Gitter (count).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_split_sum(__global const float *part, __global float *out, uint split, uint count) {
    const uint i = get_global_id(0);
    if (i >= count) return;
    float acc = 0.0f;
    for (uint s = 0; s < split; ++s) acc += part[(ulong)s * count + i];
    out[i] = acc;
}

// Neon /goal 7500: Konvertiert HC-Strom FP32 <-> BF16 (RNE, halbe DRAM-Bandbreite für Schichten 1..38).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_f32_to_bf16(__global const float *src, __global ushort *dst, uint count) {
    const uint i = get_global_id(0) * 4u;
    if (i + 3u < count) {
        const uint4 u = as_uint4(vload4(0, src + i));
        const ushort4 bf = convert_ushort4((u + (uint4)(0x7FFFu) + ((u >> 16u) & (uint4)(1u))) >> 16u);
        vstore4(bf, 0, dst + i);
    } else {
        for (uint k = i; k < count; ++k) {
            const uint u = as_uint(src[k]);
            dst[k] = (ushort)((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_bf16_to_f32(__global const ushort *src, __global float *dst, uint count) {
    const uint i = get_global_id(0) * 4u;
    if (i + 3u < count) {
        const ushort4 bf = vload4(0, src + i);
        vstore4(as_float4(convert_uint4(bf) << 16u), 0, dst + i);
    } else {
        for (uint k = i; k < count; ++k) dst[k] = ik_bf16(src[k]);
    }
}

// Neon-2: FP32 <-> IEEE FP16 conversion for 10-bit mantissa HC residual stream (L1..38).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_f32_to_f16(__global const float *src, __global half *dst, uint count) {
    const uint i = get_global_id(0) * 4u;
    if (i + 3u < count) {
        vstore_half4_rte(vload4(0, src + i), 0, dst + i);
    } else {
        for (uint k = i; k < count; ++k) vstore_half_rte(src[k], 0, dst + k);
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_f16_to_f32(__global const half *src, __global float *dst, uint count) {
    const uint i = get_global_id(0) * 4u;
    if (i + 3u < count) {
        vstore4(vload_half4(0, src + i), 0, dst + i);
    } else {
        for (uint k = i; k < count; ++k) dst[k] = vload_half(0, src + k);
    }
}

// ============================================================================
// Neon B8 RAW >400 tok/s: 100% 0-ULP bitgleiche Batch-Kernel für QSA-Prep & KV-Status
// ============================================================================

// 0-ULP Batch-Version von `ik_norm_rope`: pos = firsts[r]. Wenn cond_ptrs != 0 und cond_ptrs[r] == 0: Skip.
// Gitter: (heads, rows, 1), WG 128.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_norm_rope_batch(__global float *x, __global const float *w, uint ndim, uint row_stride,
                                 uint head_stride, __global const uint *firsts, __global const ulong *cond_ptrs) {
    __local float tmp[16];
    const uint h = get_group_id(0), r = get_group_id(1), lid = get_local_id(0), n = get_local_size(0);
    if (cond_ptrs != 0 && cond_ptrs[r] == 0UL) return;
    __global float *v = x + (ulong)r * row_stride + (ulong)h * head_stride;
    float s = 0.0f;
    for (uint i = lid; i < ndim; i += n) s = mad(v[i], v[i], s);
    s = ik_wg_sum(s, tmp);
    const float inv = rsqrt(s / (float)ndim + 1e-6f);
    const double pos = (double)firsts[r];
    for (uint i = lid; i < ndim; i += n) {
        if (i < 32) {
            const double ang = pos * IK_ROPE_INV_FREQ[i];
            double cs;
            const double sn = sincos(ang, &cs);
            const double a = (double)(v[i] * inv * w[i]), b = (double)(v[i + 32] * inv * w[i + 32]);
            v[i] = (float)(a * cs - b * sn);
            v[i + 32] = (float)(a * sn + b * cs);
        } else if (i >= 64) {
            v[i] = v[i] * inv * w[i];
        }
    }
}

inline void fwht256_pair_glue(float2 x[8], const uint lane) {
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        float a = x[i].x, b = x[i].y;
        x[i].x = a + b; x[i].y = a - b;
    }
    #pragma unroll
    for (uint bit = 1u; bit <= 8u; bit <<= 1u) {
        bool hi = (lane & bit) != 0u;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float yx = intel_sub_group_shuffle_xor(x[i].x, bit);
            float yy = intel_sub_group_shuffle_xor(x[i].y, bit);
            x[i].x = hi ? (yx - x[i].x) : (x[i].x + yx);
            x[i].y = hi ? (yy - x[i].y) : (x[i].y + yy);
        }
    }
    #pragma unroll
    for (uint i = 0u; i < 8u; i += 2u) {
        float2 a = x[i], b = x[i + 1u];
        x[i] = a + b; x[i + 1u] = a - b;
    }
    #pragma unroll
    for (uint base = 0u; base < 8u; base += 4u) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            float2 a = x[base + j], b = x[base + j + 2u];
            x[base + j] = a + b; x[base + j + 2u] = a - b;
        }
    }
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        float2 a = x[j], b = x[j + 4u];
        x[j] = (a + b) * 0.0625f; x[j + 4u] = (a - b) * 0.0625f;
    }
}

// 0-ULP Batch-Version von `ikv4_pack` (kv4.cl, IKV4VH02): packt K/V aller Slots in 1 Start.
// Gitter: (rows, 1, 1), WG 64 (4 SIMD16-Subgruppen für K0, K1, V0, V1).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void ik_pack_kv4_batch(__global const float *restrict key,
                                __global const float *restrict value,
                                __global const ulong *restrict hist_ptrs,
                                __global const ulong *restrict stat_ptrs,
                                __global const uint *restrict firsts) {
    const size_t row = get_group_id(0);
    const uint h = get_sub_group_id();
    const uint lane = get_sub_group_local_id();
    const size_t pos = (size_t)firsts[row];
    const __global float *src = (h < 2 ? key : value) + row * 512 + (h & 1) * 256;
    __global uchar *dst = ((__global uchar *)hist_ptrs[row]) + pos * 520;
    __global uchar *status = ((__global uchar *)stat_ptrs[row]) + pos * 4;
    float2 x[8];
    int bad = 0;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        x[i] = vload2(16 * i + lane, src);
        bad |= !all(isfinite(x[i]));
    }
    if (h >= 2u) {
        fwht256_pair_glue(x, lane);
    }
    float peak = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        bad |= !all(isfinite(x[i]));
        peak = fmax(peak, fmax(fabs(x[i].x), fabs(x[i].y)));
    }
    peak = sub_group_reduce_max(peak);
    float scale_raw = peak == 0.0f ? 1.0f : peak / 7.0f;
    half scale_h = convert_half_rte(scale_raw);
    float scale = (float)scale_h;
    bad = sub_group_any(bad) || !isnormal(scale) || scale < 6.1035156e-5f || !isfinite(7.0f * scale);
    if (lane == 0) status[h] = (uchar)bad;
    if (bad) return;
    if (lane == 0) vstore_half_rte(scale_raw, h, (__global half *)(dst + 512));
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        int2 q = clamp(convert_int2_rte(x[i] / scale), (int2)(-7), (int2)(7));
        dst[h * 128 + 16 * i + lane] = (uchar)((q.x & 15) | ((q.y & 15) << 4));
    }
}

// 0-ULP Batch-Version von `ik_index_group` + `ik_index_tail` (je 1 Token/Slot an firsts[r]).
// Gitter: (rows, 1, 1), WG 16.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_index_step_batch(__global const float *raw_all,
                                  __global const ulong *itail_ptrs,
                                  __global const float *k_norm,
                                  __global const ulong *ikeys_ptrs,
                                  __global const uint *firsts,
                                  __global const uint *starts) {
    const uint r = get_group_id(0);
    const uint lane = get_local_id(0);
    const uint first = firsts[r];
    const __global float *raw = raw_all + (ulong)r * 128;
    __global float *tail = (__global float *)itail_ptrs[r];
    const uint tail_len = first % 4;
    if (tail_len == 3u) {
        // Vollständige Vierergruppe abschließen (exakt wie ik_index_group mit rows = 1)
        const uint g = first / 4;
        __global half *keys = (__global half *)ikeys_ptrs[r];
        float v[8];
        _Pragma("unroll") for (uint i = 0; i < 8; ++i) {
            const uint d = lane + 16 * i;
            double sum = (double)tail[0 * 128 + d] + (double)tail[1 * 128 + d]
                       + (double)tail[2 * 128 + d] + (double)raw[d];
            v[i] = (float)(sum * 0.25);
        }
        float s = 0.0f;
        _Pragma("unroll") for (uint i = 0; i < 8; ++i) s = mad(v[i], v[i], s);
        s = sub_group_reduce_add(s);
        const float inv = rsqrt(s / 128.0f + 1e-6f);
        _Pragma("unroll") for (uint i = 0; i < 8; ++i)
            v[i] = v[i] * inv * k_norm[lane + 16 * i];
        _Pragma("unroll") for (uint i = 0; i < 2; ++i) {
            const uint d = lane + 16 * i;
            const double pos = (double)starts[r * 3 + d % 3];
            const double ang = pos * pow(1e7, -(double)d / 32.0);
            const double sn = sin(ang), cs = cos(ang);
            const double a = (double)v[i], b = (double)v[i + 2];
            v[i] = (float)(a * cs - b * sn);
            v[i + 2] = (float)(a * sn + b * cs);
        }
        const uint base = (g / 16) * 2048 + (g % 16);
        _Pragma("unroll") for (uint i = 0; i < 8; ++i) {
            const uint d = lane + 16 * i;
            keys[base + d * 16] = convert_half_rte(v[i]);
        }
    } else {
        // Neuen Tail-Eintrag an Position `tail_len` sichern (exakt wie ik_index_tail mit rows = 1)
        _Pragma("unroll") for (uint i = 0; i < 8; ++i) {
            const uint d = lane + 16 * i;
            tail[tail_len * 128 + d] = raw[d];
        }
    }
}

// 0-ULP Batch-Version von `ik_groups_all`: sel = min((firsts[r] + 1) / 4, 512). Gitter: (8, rows, 1), WG 64.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_groups_all_batch(__global uint *groups, __global uint *counts, __global const uint *firsts) {
    const uint i = get_global_id(0), r = get_global_id(1);
    const uint sel = min((firsts[r] + 1u) / 4u, 512u);
    if (i < 512u) groups[(ulong)r * 512u + i] = i < sel ? i : 0u;
    if (i == 0u) counts[r] = sel;
}

#ifdef FLASH_NEXT
#define IK_QSA 12u
#else
#define IK_QSA 10u
#endif
// Sammelt alle n * IK_QSA KV-Status-Wörter (je 4 Bytes) aus qtab (Stride 4096 B, `QTAB` in engine.rs) in 1 Start statt 80 Einzelkopien!
// Gitter: (1, 1, 1), WG 16.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_gather_kv_status(__global const uchar *qtab, __global uint *out, uint rows) {
    const uint lid = get_local_id(0);
    const uint total = rows * IK_QSA;
    for (uint idx = lid; idx < total; idx += 16u) {
        const uint r = idx / IK_QSA;
        const uint qs = idx % IK_QSA;
        const __global uchar *tab = qtab + (ulong)qs * 4096u;
        const ulong stat_ptr = ((__global const ulong *)(tab + 512u))[r];
        const uint pos = ((__global const uint *)(tab + 1536u))[r];
        out[idx] = ((__global const uint *)stat_ptr)[pos];
    }
}

// Embedding vom Host (Flash-Next: token_embd liegt als IQ3_S im RAM; Bildzeilen): hc[r][s][i] = emb[r][i]. Gitter (dim, R).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_embed_f32(__global const float *emb, __global float *hc, uint dim) {
    const uint i = get_global_id(0), r = get_global_id(1);
    if (i >= dim) return;
    const float v = emb[(ulong)r * dim + i];
    const ulong b = (ulong)r * 4 * dim + i;
    for (uint s = 0; s < 4; ++s) hc[b + s * dim] = v;
}

#ifdef FLASH_NEXT
// MTP-Eingang: hc[r][s][i] += e[r][i]. Gitter (4·dim, R).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ik_add_streams(__global const float *e, __global float *hc, uint dim) {
    const uint i = get_global_id(0), r = get_global_id(1);
    if (i < 4 * dim) hc[(ulong)r * 4 * dim + i] += e[(ulong)r * dim + i % dim];
}
#endif
