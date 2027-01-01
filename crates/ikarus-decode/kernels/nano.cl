// Mistral 5 Nano (nemochonk), Decode, bis zu vier Zeilen je Aufruf. Referenz: docs/rowsel/neubau-review/r2212/ref/nemochonk_ref.py.
// Mehrere Zeilen prüfen MTP-Vorschläge. Achse 1 ist die Zeile, die Gewichte werden dabei nur einmal gelesen (nano_gemv_*).
// Jede Zeile rechnet genau wie allein, das Ergebnis hängt also nicht davon ab, ob und wie viel vorgeschlagen wurde.
// Zurücknehmen kostet nichts: KV, Index und Faltungsring gelten nur bis zur Position, der Zustand hat mehrere Plätze.
// Vorlage für Aufteilung und Blockzugriffe: Strata engine/src/nemochonk/sycl/ncsy/ncsy_kernels.hpp (MIT, v0.2.37).
//
// Gewichte liegen verlustfrei umgeordnet vor, gleiche Bytezahl wie im GGUF:
//   Q8_0   int8 [N][K], dann half  [N][K/32]
//   MXFP4  Nibbles [N][K/2] (gerades Element unten), dann Exponenten uchar [N][K/32]
// K ist immer durch 256 teilbar, N durch 4.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#define SG16 __attribute__((intel_reqd_sub_group_size(16)))
#define WG(n) __attribute__((reqd_work_group_size(n, 1, 1)))
#define RD(p) as_float(intel_sub_group_block_read((const global uint *)(p)))
#define WR(p, v) intel_sub_group_block_write((global uint *)(p), as_uint(v))

// KV je Zeile 256 Werte, K und V getrennt. Ohne Schalter FP32, mit -DKV_HALF FP16, mit -DKV_I4 vier Bit wie IKV4G401 in
// ikarus-kv: eine FP32-Skala je Zeile, Spitze / 7, Rundung zur geraden Zahl, gerades Element unten. 16 Zeilen bilden eine Kachel
// aus [16][128] Byte und 16 Skalen, zusammen 2112 Byte wie dort eine Gruppe.
// KV_ROW: Beginn der Zeile, KV_SC: ihre Skala, KV_RD: 16 Werte ab c, je Spur einer, ohne Skala.
#if defined(KV_I4)
#define KVT uchar
inline ulong kv_row(uint at) { return (ulong)(at / 16) * 2112 + at % 16 * 128; }
#define KV_ROW(b, at) ((b) + kv_row(at))
#define KV_SC(b, at) (*(const global float *)((b) + (ulong)((at) / 16) * 2112 + 2048 + (at) % 16 * 4))
inline int nib(ulong w) { return ((int)(w >> 4 * get_sub_group_local_id() & 15) ^ 8) - 8; }
#define KV_RD(p, c) convert_float(nib(*(const global ulong *)((p) + (c) / 2)))
#elif defined(KV_HALF)
#define KVT half
#define KV_ROW(b, at) ((b) + (ulong)(at) * 256)
#define KV_SC(b, at) 1.f
#define KV_RD(p, c) convert_float(as_half(intel_sub_group_block_read_us((const global ushort *)((p) + (c)))))
#else
#define KVT float
#define KV_ROW(b, at) ((b) + (ulong)(at) * 256)
#define KV_SC(b, at) 1.f
#define KV_RD(p, c) RD((p) + (c))
#endif
// Eine Untergruppe legt eine Zeile ab.
inline void kv_store(const global float *x, global KVT *b, uint at) {
    uint l = get_sub_group_local_id();
    float16 v = vload16(0, x + l * 16);
#ifdef KV_I4
    float16 m = fabs(v);
    float8 m8 = fmax(m.lo, m.hi); float4 m4 = fmax(m8.lo, m8.hi); float2 m2 = fmax(m4.lo, m4.hi);
    float s = sub_group_reduce_max(fmax(m2.x, m2.y));
    s = s == 0.f ? 1.f : s / 7.f;
    int16 q = clamp(convert_int16_rte(v / s), -7, 7) & 15;
    ulong w = 0;
    for (uint i = 0; i < 16; ++i) w |= (ulong)q[i] << 4 * i;
    ((global ulong *)KV_ROW(b, at))[l] = w;
    if (l == 0) *(global float *)(b + (ulong)(at / 16) * 2112 + 2048 + at % 16 * 4) = s;
#elif defined(KV_HALF)
    vstore_half16_rte(v, 0, KV_ROW(b, at) + l * 16);
#else
    vstore16(v, 0, KV_ROW(b, at) + l * 16);
#endif
}
#define RD_H(p) convert_float(as_half(intel_sub_group_block_read_us((const global ushort *)(p))))
// Indexschlüssel zu 128 Werten, gerundet nach der Norm, gekachelt [n/16][128][16], damit eine Spur eine Zeile ist. Ohne Schalter FP16 wie
// in der Engine. Mit -DIX_I8 INT8 mit einer FP16-Skala je Schlüssel, Spitze / 127: hinter den 2048 Byte einer Kachel stehen ihre 16
// Skalen (auf 2112 Byte = 64-Byte-Ausrichtung wie KV gepolstert). Die Skala ist positiv und zieht sich aus Produkt, relu und Summe
// heraus, gerechnet wird sie erst auf den Score.
#ifdef IX_I8
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#define IXT char
#define IX_TILE 2112
#define IX_RD(p) convert_float(as_char(intel_sub_group_block_read_uc((const global uchar *)(p))))
#define IX_SC(tile) RD_H((tile) + 2048)
inline float ix_step(float peak) { float s = convert_float(convert_half_rte(peak / 127.f)); return s > 0.f ? s : 1.f; }
#define IX_PUT(ks, pos, i, v, s) (ks)[(ulong)((pos) / 16) * IX_TILE + (i) * 16 + (pos) % 16] = convert_char_sat_rte(clamp((v) / (s), -127.f, 127.f))
#define IX_PUT_SC(ks, pos, s) ((global half *)((ks) + (ulong)((pos) / 16) * IX_TILE + 2048))[(pos) % 16] = convert_half_rte(s)
#else
#define IXT half
#define IX_TILE 2048
#define IX_RD(p) RD_H(p)
#define IX_SC(tile) 1.f
#define IX_PUT(ks, pos, i, v, s) (ks)[(ulong)((pos) / 16) * IX_TILE + (i) * 16 + (pos) % 16] = convert_half_rte(v)
#endif

#define UNROLL __attribute__((opencl_unroll_hint))
// Nummer der Untergruppe bei Gruppen zu 64. Aus get_global_id erkennt der Compiler nicht, dass alle Spuren dieselbe haben, und liest dann
// auch gemeinsame Werte 16-mal.
#define SUBGROUP (get_group_id(0) * 4 + get_sub_group_id())
enum { ROWS = 4, DP_RING = 12, DP_S = 24 * 64 * 128, ATT_ROW = 16 * 2056 };

// (16 tanh(max(y, 0) / 16))². Jeder Schritt ist genau gerundet und steht so auch in `relu2` von ikarus-cpu: tanh, exp und die Division
// der Karte runden anders als die CPU, und dann hinge ein Text davon ab, wo ein Experte gerechnet wird. Beide Fassungen gemeinsam ändern.
inline float relu2(float y) {
    float x = min(max(y, 0.f) * 0.125f, 40.f), n = rint(x * 0x1.715476p+0f), r = fma(-n, -2.12194440e-4f, fma(-n, 0.693359375f, x));
    float p = 1.f / 5040.f;
    p = fma(p, r, 1.f / 720.f); p = fma(p, r, 1.f / 120.f); p = fma(p, r, 1.f / 24.f); p = fma(p, r, 1.f / 6.f); p = fma(p, r, 0.5f); p = fma(p, r, 1.f);
    float two = as_float((convert_int(n) + 127) << 23), t = fma(p * r, two, two - 1.f), d = t + 2.f;
    float i = as_float(0x7EF311C7 - as_int(d));
    i = fma(i, fma(-d, i, 1.f), i); i = fma(i, fma(-d, i, 1.f), i); i = fma(i, fma(-d, i, 1.f), i);
    float q = t * i, v = 16.f * fma(fma(-d, q, t), i, q);
    return v * v;
}
// Summe der 16 Spuren, Hälften aufeinander: So übersetzt ocloc `sub_group_reduce_add` für bmg-g31, und so rechnet die CPU. Die CPU-Laufzeit
// von OpenCL addiert anders, die Prüfung `nano_gleich.py` schreibt die Folge deshalb aus.
#ifdef HALVES
inline float lanes(float v) { v += sub_group_shuffle(v, get_sub_group_local_id() ^ 8); v += sub_group_shuffle(v, get_sub_group_local_id() ^ 4);
    v += sub_group_shuffle(v, get_sub_group_local_id() ^ 2); return v + sub_group_shuffle(v, get_sub_group_local_id() ^ 1); }
#else
#define lanes sub_group_reduce_add
#endif
inline float silu(float x) { return x / (1.f + exp(-x)); }
inline float squash(float x) { return 1.f / (1.f + exp(-x)); }
// Eingänge der Expertenkernel liegen verschränkt: Wert n eines 64er-Blocks an Platz n % 4 * 16 + n % 64 / 4. Dann trägt jede Spur ein
// ushort mit vier Nibbles, und x kommt am Stück.
inline uint turn(uint n) { return n / 64 * 64 + n % 4 * 16 + n % 64 / 4; }
// E2M1 als half: Exponent und Mantisse an deren Stelle, die kleinste Stufe ist dort ebenfalls subnormal. Wert * 2^14.
// Nibble an die Spitze, arithmetisch um drei zurück: oben das Vorzeichen, ab Bit 11 Exponent und Mantisse.
inline float4 mx4(ushort w) {
    short4 v = (short4)((short)(w << 12), (short)(w << 8), (short)(w << 4), (short)w) >> (short)3;
    return convert_float4(as_half4(v & (short)0x8E00));
}
#define RD8(p) as_float8(intel_sub_group_block_read8((const global uint *)(p)))

// y[t] = W x[t] für R Zeilen, W in Q8_0. Je Untergruppe Q Zeilen von W, je Spur eine Spalte, je Zug 128 Werte am Stück: Die Karte liest
// so mit 550 GB/s, auch bei vier Zeilen. ys: Abstand der Ausgabezeilen. mode 1: relu2, 2: Ausgabe verschränkt. Die Reihenfolge der
// Summe ist für jedes R und Q gleich, das Ergebnis also auch.
#define Q8_SUM(R, Q, W, SC) \
    float acc[R][Q]; \
    UNROLL for (uint t = 0; t < R; ++t) UNROLL for (uint r = 0; r < Q; ++r) acc[t][r] = 0.f; \
    for (uint i = 0; i < K; i += 256) { \
        float8 e[Q]; \
        UNROLL for (uint r = 0; r < Q; ++r) e[r] = vload_half8(0, SC(r) + i / 32); \
        UNROLL for (uint h = 0; h < 2; ++h) { \
            uchar8 q[Q]; \
            float8 xv[R]; \
            UNROLL for (uint r = 0; r < Q; ++r) q[r] = intel_sub_group_block_read_uc8((const global uchar *)(W(r) + i + h * 128)); \
            UNROLL for (uint t = 0; t < R; ++t) xv[t] = RD8(x + t * K + i + h * 128); \
            UNROLL for (uint r = 0; r < Q; ++r) { \
                float8 f = convert_float8(as_char8(q[r])); \
                UNROLL for (uint t = 0; t < R; ++t) UNROLL for (uint b = 0; b < 4; ++b) \
                    acc[t][r] = mad(mad(f[2 * b + 1], xv[t][2 * b + 1], f[2 * b] * xv[t][2 * b]), e[r][h * 4 + b], acc[t][r]); \
            } \
        } \
    }
// Dasselbe für viele Zeilen: x kommt je Zeile einzeln herein, W bleibt als FP32 in den Registern. Acht Zeilen Eingang, B70: 11,2 ms je
// Schritt mit Q = 2, 19,8 mit Q = 4.
#define Q8_SUM_WIDE(R, Q, W, SC) \
    float acc[R][Q]; \
    UNROLL for (uint t = 0; t < R; ++t) UNROLL for (uint r = 0; r < Q; ++r) acc[t][r] = 0.f; \
    for (uint i = 0; i < K; i += 256) { \
        float8 e[Q]; \
        UNROLL for (uint r = 0; r < Q; ++r) e[r] = vload_half8(0, SC(r) + i / 32); \
        UNROLL for (uint h = 0; h < 2; ++h) { \
            float8 f[Q]; \
            UNROLL for (uint r = 0; r < Q; ++r) f[r] = convert_float8(as_char8(intel_sub_group_block_read_uc8((const global uchar *)(W(r) + i + h * 128)))); \
            UNROLL for (uint t = 0; t < R; ++t) { \
                float8 xv = RD8(x + t * K + i + h * 128); \
                UNROLL for (uint b = 0; b < 4; ++b) UNROLL for (uint r = 0; r < Q; ++r) \
                    acc[t][r] = mad(mad(f[r][2 * b + 1], xv[2 * b + 1], f[r][2 * b] * xv[2 * b]), e[r][h * 4 + b], acc[t][r]); \
            } \
        } \
    }
#define Q8_W(r) (w + (r) * K)
#define Q8_SC(r) (sc + (r) * (K / 32))
#define GEMV_Q8(NAME, R, Q, SUM) \
kernel SG16 WG(64) void NAME(const global char *w, const global float *x, global float *y, uint N, uint K, uint mode, uint ys) { \
    uint n0 = SUBGROUP * Q; \
    if (n0 >= N) return; \
    const global half *sc = (const global half *)(w + (ulong)N * K) + (ulong)n0 * (K / 32); \
    w += (ulong)n0 * K; \
    SUM(R, Q, Q8_W, Q8_SC) \
    UNROLL for (uint t = 0; t < R; ++t) UNROLL for (uint r = 0; r < Q; ++r) { \
        float v = sub_group_reduce_add(acc[t][r]); \
        uint n = n0 + r; \
        if (get_sub_group_local_id() == 0) y[t * ys + (mode == 2 ? turn(n) : n)] = mode == 1 ? relu2(v) : v; \
    } \
}
GEMV_Q8(nano_gemv_q8, 1, 2, Q8_SUM) GEMV_Q8(nano_gemv_q8_2, 2, 2, Q8_SUM) GEMV_Q8(nano_gemv_q8_3, 3, 2, Q8_SUM) GEMV_Q8(nano_gemv_q8_4, 4, 2, Q8_SUM)
GEMV_Q8(nano_gemv_q8_5, 5, 2, Q8_SUM_WIDE) GEMV_Q8(nano_gemv_q8_6, 6, 2, Q8_SUM_WIDE) GEMV_Q8(nano_gemv_q8_7, 7, 2, Q8_SUM_WIDE) GEMV_Q8(nano_gemv_q8_8, 8, 2, Q8_SUM_WIDE)

// Zeilen von W, deren Nummern in n stehen
#define PICK_W(r) (w + (ulong)n[r] * K)
#define PICK_SC(r) (sc + (ulong)n[r] * (K / 32))

// Kopf in zwei Stufen: Erst liest nano_head_high alle Zeilen von W nur mit ihren oberen vier Bit, dann wählt nano_head_cut je Abschnitt des
// Vokabulars die besten, und nano_head_exact rechnet diese genau. Ob das reicht, prüft der Host an der Schwelle der Abschnitte.
// Obere vier Bit, gerundet: zwei Spalten im Abstand 128 je Byte. Die Skalen bleiben bei w.
inline uchar high4(char q) { return (uchar)(min((int)q + 8, 127) >> 4) & 15; }
kernel SG16 void nano_head_pack(const global char *w, global uchar *high, uint K) {
    uint j = get_global_id(0);
    ulong n = get_global_id(1);
    w += n * K + j / 128 * 256 + j % 128;
    high[n * (K / 2) + j] = high4(w[0]) | high4(w[128]) << 4;
}
// B70: 584 GB/s bei zwei Zeilen, halb so viele Bytes wie nano_gemv_q8.
// `rows` Zeilen, ROW nennt ihre Nummer. Der Kopf der Vorschläge nimmt nur jene in `pick` und kommt ohne genaue Werte aus.
#define HEAD_ALL(i) (i)
#define HEAD_PICK(i) (ulong)pick[i]
#define HEAD_HIGH(NAME, R, Q, ROW) \
kernel SG16 WG(64) void NAME(const global char *w, const global uchar *high, const global float *x, global float *y, const global uint *pick, uint N, uint K, uint rows) { \
    uint n0 = SUBGROUP * Q; \
    ulong row[Q]; \
    UNROLL for (uint r = 0; r < Q; ++r) row[r] = ROW((ulong)n0 + r); \
    const global half *sc = (const global half *)(w + (ulong)N * K); \
    float acc[R][Q]; \
    UNROLL for (uint t = 0; t < R; ++t) UNROLL for (uint r = 0; r < Q; ++r) acc[t][r] = 0.f; \
    for (uint i = 0; i < K; i += 256) { \
        float8 e[Q]; \
        uchar8 q[Q]; \
        UNROLL for (uint r = 0; r < Q; ++r) { q[r] = intel_sub_group_block_read_uc8(high + row[r] * (K / 2) + i / 2); e[r] = vload_half8(0, sc + row[r] * (K / 32) + i / 32); } \
        UNROLL for (uint h = 0; h < 2; ++h) { \
            float8 f[Q]; \
            UNROLL for (uint r = 0; r < Q; ++r) f[r] = convert_float8(as_char8((uchar8)(h ? q[r] & (uchar8)0xf0 : q[r] << (uchar8)4))); \
            UNROLL for (uint t = 0; t < R; ++t) { \
                float8 xv = RD8(x + t * K + i + h * 128); \
                UNROLL for (uint r = 0; r < Q; ++r) UNROLL for (uint b = 0; b < 4; ++b) \
                    acc[t][r] = mad(mad(f[r][2 * b + 1], xv[2 * b + 1], f[r][2 * b] * xv[2 * b]), e[r][h * 4 + b], acc[t][r]); \
            } \
        } \
    } \
    UNROLL for (uint t = 0; t < R; ++t) UNROLL for (uint r = 0; r < Q; ++r) { float v = sub_group_reduce_add(acc[t][r]); if (get_sub_group_local_id() == 0) y[(ulong)t * rows + n0 + r] = v; } \
}
HEAD_HIGH(nano_head_high, 1, 2, HEAD_ALL) HEAD_HIGH(nano_head_high_2, 2, 2, HEAD_ALL) HEAD_HIGH(nano_head_high_3, 3, 2, HEAD_ALL) HEAD_HIGH(nano_head_high_4, 4, 2, HEAD_ALL)
HEAD_HIGH(nano_head_high_5, 5, 2, HEAD_ALL) HEAD_HIGH(nano_head_high_6, 6, 2, HEAD_ALL) HEAD_HIGH(nano_head_high_7, 7, 2, HEAD_ALL) HEAD_HIGH(nano_head_high_8, 8, 2, HEAD_ALL)
HEAD_HIGH(nano_head_pick, 1, 2, HEAD_PICK) HEAD_HIGH(nano_head_pick_2, 2, 2, HEAD_PICK) HEAD_HIGH(nano_head_pick_3, 3, 2, HEAD_PICK) HEAD_HIGH(nano_head_pick_4, 4, 2, HEAD_PICK)

// Eine Gruppe je Abschnitt zu 16384 Token (Achse 0) und Zeile (Achse 1). Schreibt die Token mit den höchsten Werten, mindestens `least` und
// höchstens `most`, dahinter ~0. edge: Was fehlt, liegt nicht darüber.
kernel SG16 WG(1024) void nano_head_cut(const global float *y, global uint *ids, global float *edge, uint N, uint least, uint most, local uint *n) {
    uint s = get_group_id(0), g = get_sub_group_id(), l = get_sub_group_local_id(), group = get_group_id(1) * get_num_groups(0) + s;
    uint from = s * 16384 + g * 256;
    float8 a = RD8(y + (ulong)get_group_id(1) * N + from), b = RD8(y + (ulong)get_group_id(1) * N + from + 128);
    float low = a[0], high = a[0];
    UNROLL for (uint i = 0; i < 8; ++i) { low = min(low, min(a[i], b[i])); high = max(high, max(a[i], b[i])); }
    // Es gilt: mindestens `least` Werte ab low, weniger ab low + 16 * wide.
    low = work_group_reduce_min(low); high = work_group_reduce_max(high);
    float wide = (high - low) / 16.f;
    for (uint pass = 0; pass < 8; ++pass) {
        // Spur j zählt nach der Summe die Werte ab low + j * wide.
        uint c[16];
        UNROLL for (uint j = 0; j < 16; ++j) {
            float edge = low + j * wide;
            uint v = 0;
            UNROLL for (uint i = 0; i < 8; ++i) v += (uint)(a[i] >= edge) + (uint)(b[i] >= edge);
            c[j] = sub_group_reduce_add(v);
        }
        uint v = 0;
        UNROLL for (uint j = 0; j < 16; ++j) v = l == j ? c[j] : v;
        n[g * 16 + l] = v;
        barrier(CLK_LOCAL_MEM_FENCE);
        v = 0;
        for (uint i = 0; i < 64; ++i) v += n[i * 16 + l];
        barrier(CLK_LOCAL_MEM_FENCE);
        uint best = sub_group_reduce_max(v >= least ? l : 0);
        low += best * wide;
        wide /= 16.f;
        if (sub_group_broadcast(v, best) <= most) break;
    }
    uint mine = 0;
    UNROLL for (uint i = 0; i < 8; ++i) mine += (uint)(a[i] >= low) + (uint)(b[i] >= low);
    uint at = work_group_scan_exclusive_add(mine), all = work_group_reduce_add(mine);
    ids += group * most;
    UNROLL for (uint i = 0; i < 8; ++i) if (a[i] >= low) { if (at < most) ids[at] = from + i * 16 + l; ++at; }
    UNROLL for (uint i = 0; i < 8; ++i) if (b[i] >= low) { if (at < most) ids[at] = from + 128 + i * 16 + l; ++at; }
    for (uint i = get_local_id(0); i < most; i += 1024) if (i >= all) ids[i] = ~0u;
    if (get_local_id(0) == 0) edge[group] = low;
}
// Genaue Werte: (Token, Wert) je Eintrag von ids, `most` je Zeile von x. Dieselbe Rechnung wie nano_gemv_q8.
kernel SG16 WG(64) void nano_head_exact(const global char *w, const global float *x, const global uint *ids, global uint2 *out, uint N, uint K, uint most) {
    uint at = SUBGROUP * 4;
    const global half *sc = (const global half *)(w + (ulong)N * K);
    uint4 id = vload4(0, ids + at), n = min(id, N - 1);
    if (all(id == ~0u)) { if (get_sub_group_local_id() < 4) out[at + get_sub_group_local_id()] = (uint2)(~0u, 0); return; }
    x += (ulong)(at / most) * K;
    Q8_SUM_WIDE(1, 4, PICK_W, PICK_SC)
    UNROLL for (uint r = 0; r < 4; ++r) { float v = sub_group_reduce_add(acc[0][r]); if (get_sub_group_local_id() == 0) out[at + r] = (uint2)(id[r], as_uint(v)); }
}

// Dasselbe in BF16, für den Router. Vier Untergruppen teilen sich eine Zeile von W, sonst wären zu wenige Leser unterwegs.
// K / 4 ist ein Vielfaches von 128.
#define GEMV_B16(NAME, R) \
kernel SG16 WG(64) void NAME(const global ushort *w, const global float *x, global float *y, uint N, uint K, uint ys) { \
    uint n = get_group_id(0), from = get_sub_group_id() * (K / 4); \
    if (n >= N) return; \
    w += n * K; \
    float a[R]; \
    UNROLL for (uint t = 0; t < R; ++t) a[t] = 0.f; \
    for (uint i = from; i < from + K / 4; i += 128) { \
        float8 v = as_float8(convert_uint8(intel_sub_group_block_read_us8(w + i)) << 16); \
        UNROLL for (uint t = 0; t < R; ++t) { float8 xv = RD8(x + t * K + i); UNROLL for (uint b = 0; b < 8; ++b) a[t] = mad(v[b], xv[b], a[t]); } \
    } \
    UNROLL for (uint t = 0; t < R; ++t) { float v = work_group_reduce_add(a[t]); if (get_local_id(0) == 0) y[t * ys + n] = v; } \
}
GEMV_B16(nano_gemv_b16, 1) GEMV_B16(nano_gemv_b16_2, 2) GEMV_B16(nano_gemv_b16_3, 3) GEMV_B16(nano_gemv_b16_4, 4)
GEMV_B16(nano_gemv_b16_5, 5) GEMV_B16(nano_gemv_b16_6, 6) GEMV_B16(nano_gemv_b16_7, 7) GEMV_B16(nano_gemv_b16_8, 8)

// Ein Schritt aller gewählten Experten, jeder Experte wird einmal gelesen. at[e]: Beginn der Matrix im Pool. who[e][4 G]: Plätze
// Zeile * top + Rang, die ihn brauchen, lückenlos von vorn, Rest ~0. In: x [Zeile][K] (up) oder [Platz][K] (down), verschränkt; aus: y [Platz][N],
// bei up verschränkt. M: Verbraucher je Lesen des Experten, G: so viele Gruppen zu vier Plätzen je Experte in who.
// Die Tabelle der höchstens acht Experten kommt als Argument, das spart jeder Gruppe das Lesen: at sind ihre Plätze, w0 und w1 je vier
// Verbraucher (~0: keiner). Wer mehr hat, steht mehrmals darin.
#define GEMV_MX(NAME, M) \
kernel SG16 WG(64) void NAME(const global uchar *pool, ulong8 at, uint16 w0, uint16 w1, const global float *x, global float *y, \
                             uint N, uint K, uint experts, uint top, uint down) { \
    uint row = SUBGROUP * 4, l = get_sub_group_local_id(), e = row / N, n0 = row % N; \
    if (e >= experts) return; \
    const global uchar *w = pool + at[e & 7], *ex = w + (ulong)N * (K / 2) + n0 * (K / 32); \
    w += n0 * (K / 2); \
    uint s0 = e % 4 * 4; \
    uint4 to = e < 4 ? (uint4)(w0[s0], w0[s0 + 1], w0[s0 + 2], w0[s0 + 3]) : (uint4)(w1[s0], w1[s0 + 1], w1[s0 + 2], w1[s0 + 3]); \
    if (to.x == ~0u) return; \
    float acc[M][4]; \
    UNROLL for (uint t = 0; t < M; ++t) UNROLL for (uint r = 0; r < 4; ++r) acc[t][r] = 0.f; \
    for (uint i = 0; i < K; i += 256) { \
        ushort4 q[4]; \
        uchar8 ee[4]; \
        UNROLL for (uint r = 0; r < 4; ++r) { q[r] = intel_sub_group_block_read_us4((const global ushort *)(w + r * (K / 2) + i / 2)); ee[r] = vload8(0, ex + r * (K / 32) + i / 32); } \
        for (uint t = 0; t < M && to[t] != ~0u; ++t) UNROLL for (uint h = 0; h < 2; ++h) { \
            float8 xv = RD8(x + (down ? to[t] : to[t] / top) * K + i + h * 128); \
            UNROLL for (uint c = 0; c < 2; ++c) { \
                uint b = h * 2 + c; \
                float4 v = c ? xv.hi : xv.lo; \
                UNROLL for (uint r = 0; r < 4; ++r) { \
                    float4 f = mx4(q[r][b]); \
                    float s = as_float(((uint)(l < 8 ? ee[r][2 * b] : ee[r][2 * b + 1]) + 14) << 23); \
                    acc[t][r] = mad(mad(f.w, v.w, mad(f.z, v.z, mad(f.y, v.y, f.x * v.x))), s, acc[t][r]); \
                } \
            } \
        } \
    } \
    UNROLL for (uint t = 0; t < M; ++t) if (to[t] != ~0u) UNROLL for (uint r = 0; r < 4; ++r) { \
        float v = lanes(acc[t][r]); \
        if (l == 0) y[(ulong)to[t] * N + (down ? n0 + r : turn(n0 + r))] = down ? v : relu2(v); \
    } \
}
GEMV_MX(nano_gemv_mx, 1) GEMV_MX(nano_gemv_mx_4, 4)

// down, nur Spalten mit einem Zwischenwert ungleich null: Nach der gekappten ReLU² sind rund 88 % null. Vorbild: Basalt, mxfp4_down_sparse.cuh.
// W liegt spaltenweise (`by_columns` in ikarus-cpu): je Block aus 32 Spalten 768 Exponenten, dann 32 Spalten zu 384 Bytes, Byte c * 32 + i mit
// Zeile c * 64 + i unten und c * 64 + 32 + i oben. at[p] Beginn von W, who[p] Platz des Paars aus Token und Experte.
// Je Paar 6 / U Gruppen zu U * 128 Zeilen (eine Cachezeile je Spalte und 128 Zeilen), darin G Untergruppen mit je 128 / G Blöcken. Jede
// Untergruppe weiß vor dem Rechnen, welche Spalten sie braucht, und lädt alle voraus: Nacheinander geholt wartet sie auf jede einzeln.
// Die Teilsummen werden in fester Folge addiert, und kein Paar sieht ein anderes: Das Ergebnis hängt nicht von den Nachbarn ab.
#ifdef cl_khr_subgroup_ballot
#pragma OPENCL EXTENSION cl_khr_subgroup_ballot : enable
#define LANES_OF(c) sub_group_ballot(c).x
#else
#define LANES_OF(c) sub_group_reduce_add((c) ? 1u << get_sub_group_local_id() : 0u)
#endif
#ifdef cl_intel_subgroup_buffer_prefetch
#define AHEAD(p) intel_sub_group_block_prefetch_uc4(p)
#else
#define AHEAD(p)
#endif
#define DOWN_COLUMNS(NAME, U, G, PF) \
kernel SG16 WG(G * 16) void NAME(const global uchar *pool, ulong16 at, uint16 who, const global float *x, global float *y, local float *part) { \
    uint p = get_group_id(0) / (6 / U), first = get_group_id(0) % (6 / U) * U, sg = get_sub_group_id(), l = get_sub_group_local_id(); \
    const global uchar *w = pool + at[p] + sg * (128 / G) * 13056; \
    x += (ulong)who[p] * 4096 + sg * (4096 / G); \
    float4 v[64 / G]; \
    uint4 on[64 / G]; \
    uchar8 ex[128 / G][U]; \
    UNROLL for (uint b = 0; b < 64 / G; ++b) v[b] = as_float4(intel_sub_group_block_read4((const global uint *)(x + b * 64))); \
    UNROLL for (uint b = 0; b < 128 / G; ++b) UNROLL for (uint u = 0; u < U; ++u) ex[b][u] = intel_sub_group_block_read_uc8(w + b * 13056 + (first + u) * 128); \
    UNROLL for (uint b = 0; b < 64 / G; ++b) UNROLL for (uint j = 0; j < 4; ++j) { \
        on[b][j] = LANES_OF(v[b][j] != 0.f); \
        if (PF) for (uint left = on[b][j]; left; left &= left - 1) { \
            uint lane = ctz(left); \
            const global uchar *col = w + (b * 2 + lane / 8) * 13056 + 768 + (lane % 8 * 4 + j) * 384 + first * 64; \
            UNROLL for (uint u = 0; u < U; ++u) AHEAD(col + u * 64); \
        } \
    } \
    float acc[U * 8]; \
    UNROLL for (uint i = 0; i < U * 8; ++i) acc[i] = 0.f; \
    UNROLL for (uint b = 0; b < 128 / G; ++b) { \
        uint4 m = on[b / 2] >> b % 2 * 8 & 0xff; \
        if (!(m.x | m.y | m.z | m.w)) continue; \
        float sum[U * 8]; \
        UNROLL for (uint i = 0; i < U * 8; ++i) sum[i] = 0.f; \
        UNROLL for (uint j = 0; j < 4; ++j) for (uint left = m[j]; left; left &= left - 1) { \
            uint lane = ctz(left); \
            float f = sub_group_broadcast(v[b / 2][j], b % 2 * 8 + lane); \
            const global uchar *col = w + b * 13056 + 768 + (lane * 4 + j) * 384 + first * 64; \
            uchar4 q[U]; \
            UNROLL for (uint u = 0; u < U; ++u) q[u] = intel_sub_group_block_read_uc4(col + u * 64); \
            UNROLL for (uint i = 0; i < U * 4; ++i) { \
                ushort c = q[i / 4][i % 4]; \
                float2 e = convert_float2(as_half2((short2)((short)(c << 12), (short)(c << 8)) >> (short)3 & (short)0x8E00)); \
                sum[i / 2 * 4 + i % 2] = mad(e.x, f, sum[i / 2 * 4 + i % 2]); \
                sum[i / 2 * 4 + 2 + i % 2] = mad(e.y, f, sum[i / 2 * 4 + 2 + i % 2]); \
            } \
        } \
        UNROLL for (uint i = 0; i < U * 8; ++i) acc[i] = mad(sum[i], as_float(((uint)ex[b][i / 8][i % 8] + 14) << 23), acc[i]); \
    } \
    UNROLL for (uint i = 0; i < U * 8; ++i) part[sg * (U * 128) + i * 16 + l] = acc[i]; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    for (uint n = get_local_id(0); n < U * 128; n += G * 16) { \
        float t = 0.f; \
        UNROLL for (uint r = 0; r < G; ++r) t += part[r * (U * 128) + n]; \
        y[(ulong)who[p] * 768 + first * 128 + n] = t; \
    } \
}
DOWN_COLUMNS(nano_down_columns, 1, 32, 1)
#ifdef NANO_BENCH // Fassungen für nano_down_bench: Zeilen / 128, Untergruppen, vorausladen
DOWN_COLUMNS(columns_1_32_0, 1, 32, 0) DOWN_COLUMNS(columns_1_16_1, 1, 16, 1) DOWN_COLUMNS(columns_2_32_1, 2, 32, 1)
DOWN_COLUMNS(columns_2_16_1, 2, 16, 1) DOWN_COLUMNS(columns_2_16_0, 2, 16, 0) DOWN_COLUMNS(columns_3_16_1, 3, 16, 1)
#endif

// RMSNorm über D Werte einer gewichteten Summe von S Strömen: out = rms(sum_s c[s] X[s]) * w. Auch für die Experten
// (S = Zahl der Experten, c = ihre Gewichte) und als einfache Norm (S = 1, c = 1). cs, os: Abstand von c und out je Zeile.
// Höchstens 3072 Werte, D durch 64 teilbar: je Untergruppe bis zu drei Blöcke zu 64, die Summe bleibt in den Registern.
#define RD4(p) as_float4(intel_sub_group_block_read4((const global uint *)(p)))
#define WR4(p, v) intel_sub_group_block_write4((global uint *)(p), as_uint4(v))
kernel SG16 WG(256) void nano_rms(const global float *X, const global float *c, const global float *w, global float *out, uint S, uint D, float eps, uint cs, uint os) {
    uint from = get_sub_group_id() * 64, row = get_group_id(1);
    X += (ulong)row * S * D; c += row * cs; out += row * os;
    float4 v[3], q = 0.f;
    UNROLL for (uint b = 0; b < 3; ++b) {
        uint i = from + b * 1024;
        v[b] = 0.f;
        if (i < D) for (uint s = 0; s < S; ++s) v[b] = mad(c[s], RD4(X + s * D + i), v[b]);
        q = mad(v[b], v[b], q);
    }
    float k = 1.f / sqrt(work_group_reduce_add(q.x + q.y + q.z + q.w) / D + eps);
    UNROLL for (uint b = 0; b < 3; ++b) { uint i = from + b * 1024; if (i < D) WR4(out + i, v[b] * k * RD4(w + i)); }
}

kernel SG16 WG(256) void nano_layernorm(const global float *x, const global float *w, const global float *b, global float *out, uint D, float eps) {
    uint from = get_sub_group_id() * 64, row = get_group_id(1) * D;
    x += row; out += row;
    float4 v[3], a = 0.f, q = 0.f;
    UNROLL for (uint j = 0; j < 3; ++j) { v[j] = 0.f; if (from + j * 1024 < D) v[j] = RD4(x + from + j * 1024); a += v[j]; }
    float m = work_group_reduce_add(a.x + a.y + a.z + a.w) / D;
    UNROLL for (uint j = 0; j < 3; ++j) if (from + j * 1024 < D) { v[j] -= m; q = mad(v[j], v[j], q); }
    float k = 1.f / sqrt(work_group_reduce_add(q.x + q.y + q.z + q.w) / D + eps);
    UNROLL for (uint j = 0; j < 3; ++j) { uint i = from + j * 1024; if (i < D) WR4(out + i, mad(v[j] * k, RD4(w + i), RD4(b + i))); }
}

// X[s] = mix[s] X[s] + write[s] y. Die Mischmatrix ist in allen Schichten diagonal, `nemochonk::mix_diagonal` im Lader prüft das.
kernel SG16 void nano_hc_write(global float *X, const global float *mix, const global float *wr, const global float *y, uint S, uint D) {
    uint i = get_global_id(0) / 16 * 16, r = get_global_id(1);
    X += r * S * D;
    float v = RD(y + r * D + i);
    for (uint s = 0; s < S; ++s) WR(X + s * D + i, mad(mix[s], RD(X + s * D + i), wr[s] * v));
}

// Embedding-Zeilen e [Zeilen][D] in alle S Ströme.
kernel SG16 void nano_embed(const global float *e, global float *X, uint S, uint D) {
    uint i = get_global_id(0) / 16 * 16, r = get_global_id(1);
    float v = RD(e + (ulong)r * D + i);
    for (uint s = 0; s < S; ++s) WR(X + ((ulong)r * S + s) * D + i, v);
}

kernel SG16 void nano_add(global float *a, const global float *b) {
    uint i = get_global_id(1) * get_global_size(0) + get_global_id(0) / 16 * 16;
    WR(a + i, RD(a + i) + RD(b + i));
}

// Ergebnisse der CPU [n][D] aus dem RAM an ihre Stellen `at` in den Ausgängen der Experten.
kernel SG16 void nano_put(const global float *src, const global uint *at, global float *y, uint D) {
    uint r = get_global_id(1), i = get_global_id(0) / 16 * 16;
    WR(y + (ulong)at[r] * D + i, RD(src + (ulong)r * D + i));
}

// DeltaProduct, Teil 1: kausale Faltung über vier Zeilen und SiLU. pr und co: q [24][128], k [3][24][128], v [3][24][64].
// hist ist ein Ring aus acht Zeilen: drei zurückliegende und bis zu vier neue haben nebeneinander Platz. pos: Nummer der ersten.
kernel SG16 void nano_dp_conv(const global float *pr, const global float *cw, global float *hist, global float *co, uint pos) {
    enum { C = 16896 };
    uint i = get_global_id(0) / 16 * 16, l = get_sub_group_local_id(), r = get_global_id(1);
    float4 w = vload4(i + l, cw);
    float now = RD(pr + r * C + i), v = w.w * now;
    for (uint t = 0; t < 3; ++t) v = mad(w[t], RD((r + t >= 3 ? pr + (r + t - 3) * C : hist + (pos + r + t + DP_RING - 3) % DP_RING * C) + i), v);
    WR(hist + (pos + r) % DP_RING * C + i, now);
    WR(co + r * C + i, silu(v));
}

// Teil 2: q und k je Kopf auf Länge 1, q zusätzlich durch sqrt(128). Eine Untergruppe je Kopf, 96 Köpfe.
kernel SG16 void nano_dp_unit(global float *co) {
    uint h = get_global_id(0) / 16;
    global float *p = co + get_global_id(1) * 16896 + h * 128;
    float a = 0.f, v[8];
    for (uint i = 0; i < 8; ++i) { v[i] = RD(p + i * 16); a = mad(v[i], v[i], a); }
    float k = 1.f / sqrt(sub_group_reduce_add(a) + 1e-6f);
    if (h < 24) k *= 0.08838834764831845f;
    for (uint i = 0; i < 8; ++i) WR(p + i * 16, v[i] * k);
}

// Teil 3: Zustand S [slots][24][64][128]. Zeilen sind voneinander unabhängig, je Untergruppe vier. Zerfall einmal, dann drei
// Householder-Schritte nacheinander, danach lesen. Gelesen wird Platz from. Je vier Bits in targets geben das Ziel einer Zeile an.
// Kurzer Prefill nutzt immer from als Ziel. as, bs: Zeilenabstand von alpha und beta.
kernel SG16 void nano_dp_step(global float *S, const global float *co, const global float *alpha, const global float *dt,
                              const global float *a, const global float *beta, global float *out, uint from, uint targets, uint rows, uint as, uint bs) {
    uint row = get_global_id(0) / 16 * 4, h = row / 64, l = get_sub_group_local_id();
    global float *st = S + (ulong)from * DP_S + row * 128;
    float s[4][8], kv[8];
    for (uint r = 0; r < 4; ++r) for (uint i = 0; i < 8; ++i) s[r][i] = RD(st + r * 128 + i * 16);
    for (uint z = 0; z < rows; ++z, co += 16896, alpha += as, beta += bs, out += 1536) {
        float d = alpha[h] + dt[h];
        d = exp(a[h] * (max(d, 0.f) + log1p(exp(-fabs(d)))));
        for (uint r = 0; r < 4; ++r) for (uint i = 0; i < 8; ++i) s[r][i] *= d;
        for (uint p = 0; p < 3; ++p) {
            const global float *k = co + (24 + p * 24 + h) * 128, *v = co + 96 * 128 + p * 1536 + row;
            float b = squash(beta[p * 24 + h]);
            for (uint i = 0; i < 8; ++i) kv[i] = RD(k + i * 16);
            for (uint r = 0; r < 4; ++r) {
                float t = 0.f;
                for (uint i = 0; i < 8; ++i) t = mad(s[r][i], kv[i], t);
                t = (v[r] - sub_group_reduce_add(t)) * b;
                for (uint i = 0; i < 8; ++i) s[r][i] = mad(t, kv[i], s[r][i]);
            }
        }
        st = S + (ulong)((targets >> (4 * z)) & 15u) * DP_S + row * 128;
        for (uint i = 0; i < 8; ++i) kv[i] = RD(co + h * 128 + i * 16);
        for (uint r = 0; r < 4; ++r) {
            float t = 0.f;
            for (uint i = 0; i < 8; ++i) { t = mad(s[r][i], kv[i], t); WR(st + r * 128 + i * 16, s[r][i]); }
            t = sub_group_reduce_add(t);
            if (l == 0) out[row + r] = t;
        }
    }
}

// Teil 4: Gate vor der Norm, RMSNorm je Kopf über 64 Werte.
kernel SG16 void nano_dp_out(const global float *o, const global float *gate, const global float *w, global float *y, float eps, uint gs) {
    uint h = get_global_id(0) / 16 * 64, row = get_global_id(1) * 1536;
    o += row; gate += get_global_id(1) * gs; y += row;
    float v[4], a = 0.f;
    for (uint i = 0; i < 4; ++i) { v[i] = RD(o + h + i * 16) * silu(RD(gate + h + i * 16)); a = mad(v[i], v[i], a); }
    float k = 1.f / sqrt(sub_group_reduce_add(a) / 64.f + eps);
    for (uint i = 0; i < 4; ++i) WR(y + h + i * 16, v[i] * k * RD(w + h + i * 16));
}

// Attention: 16 Queryköpfe, ein K/V-Kopf, keine RoPE. Jede Spur ist ein Kopf. q kommt als [16][256] und wird [256][16].
kernel void nano_q_turn(const global float *q, global float *qt, uint qs) { uint i = get_global_id(0), r = get_global_id(1); qt[r * 4096 + i % 256 * 16 + i / 256] = q[r * qs + i]; }

// Je Untergruppe acht gewählte Zeilen: a[j][Kopf] = q·k / 16. ids nennt die Zeilen aufsteigend.
// Zeile r sieht min(n + r, top) Einträge, ihre ids beginnen bei r * top, ihre Scores bei r * ATT_ROW.
kernel SG16 void nano_attn_score(const global float *qt, const global KVT *k, const global uint *ids, global float *a, uint n, uint top) {
    uint z = get_global_id(1), j0 = get_global_id(0) / 16 * 8;
    n = min(n + z, top);
    if (j0 >= n) return;
    uint m = min(n - j0, 8u);
    qt += z * 4096; ids += z * top; a += z * ATT_ROW;
    float acc[8] = {0};
    const global KVT *row[8];
    float sc[8];
    for (uint r = 0; r < 8; ++r) { uint at = ids[j0 + min(r, m - 1)]; row[r] = KV_ROW(k, at); sc[r] = KV_SC(k, at) * (1.f / 16.f); }
    for (uint c = 0; c < 256; c += 16) {
        float kv[8], qv[16];
        for (uint r = 0; r < 8; ++r) kv[r] = KV_RD(row[r], c);
        for (uint i = 0; i < 16; ++i) qv[i] = RD(qt + (c + i) * 16);
        for (uint r = 0; r < 8; ++r) for (uint i = 0; i < 16; ++i) acc[r] = mad(sub_group_broadcast(kv[r], i), qv[i], acc[r]);
    }
    for (uint r = 0; r < m; ++r) WR(a + (j0 + r) * 16, acc[r] * sc[r]);
}

// Softmax und Wertsumme. Eine Gruppe je Spaltenblock (16) und Zeile, so rechnen viele Kerne. Jede Untergruppe nimmt jede 64. Position,
// Maximum und Nenner bestimmt jede Gruppe selbst. o [16][256]. part: erst Maxima [64][16], danach Teilsummen [64][17][16].
kernel SG16 WG(1024) void nano_attn_out(const global float *a, const global KVT *v, const global uint *ids, global float *o, uint n, uint top, local float *part) {
    uint z0 = get_group_id(1), col = get_group_id(0), sg = get_sub_group_id(), l = get_sub_group_local_id();
    n = min(n + z0, top); a += z0 * ATT_ROW; ids += z0 * top; o += z0 * 4096;
    float m = -INFINITY;
    for (uint j = sg; j < n; j += 64) m = fmax(m, RD(a + j * 16));
    part[sg * 16 + l] = m;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint i = 0; i < 64; ++i) m = fmax(m, part[i * 16 + l]);
    barrier(CLK_LOCAL_MEM_FENCE);
    float acc[16] = {0}, z = 0.f;
    for (uint j = sg; j < n; j += 64) {
        float w = exp(RD(a + j * 16) - m), x = KV_RD(KV_ROW(v, ids[j]), col * 16) * KV_SC(v, ids[j]);
        z += w;
        for (uint i = 0; i < 16; ++i) acc[i] = mad(w, sub_group_broadcast(x, i), acc[i]);
    }
    local float *mine = part + sg * 272;
    for (uint i = 0; i < 16; ++i) mine[i * 16 + l] = acc[i];
    mine[256 + l] = z;
    barrier(CLK_LOCAL_MEM_FENCE);
    // Untergruppe i sammelt Spalte i: ein Wert je Kopf.
    if (sg >= 16) return;
    float s = 0.f;
    z = 0.f;
    for (uint c = 0; c < 64; ++c) { s += part[c * 272 + sg * 16 + l]; z += part[c * 272 + 256 + l]; }
    o[l * 256 + col * 16 + sg] = s / z;
}

// K und V der neuen Zeile ablegen.
kernel SG16 WG(16) void nano_kv_put(const global float *k, const global float *v, global KVT *ks, global KVT *vs, uint pos) {
    uint r = get_global_id(1);
    if (get_group_id(0)) kv_store(v + r * 256, vs, pos + r); else kv_store(k + r * 256, ks, pos + r);
}
kernel void nano_ix_put(const global float *k, global IXT *ks, uint pos) {
    uint i = get_global_id(0), r = get_global_id(1);
    pos += r; k += r * 128;
#ifdef IX_I8
    float s = 0.f;
    for (uint j = 0; j < 128; ++j) s = max(s, fabs(k[j]));
    s = ix_step(s);
    if (i == 0) IX_PUT_SC(ks, pos, s);
#endif
    IX_PUT(ks, pos, i, k[i], s);
}

// score[u] = sum_h relu(q_h·k_u) w_h. Der feste Faktor 1/sqrt(512) ändert die Rangfolge nicht und entfällt. Schlüssel werden für
// alle Zeilen einmal gelesen. Scores hinter der eigenen Position sind ungültig, nano_ix_top liest sie nicht.
kernel SG16 void nano_ix_score(const global float *q, const global IXT *k, const global float *hw, global float *score, uint stride, uint rows, uint hs) {
    uint b = get_global_id(0) / 16;
    float a[ROWS][4] = {{0}};
    k += (ulong)b * IX_TILE;
#ifdef IX_I8
    for (uint c = 0; c < 128; c += 8) {
        float8 kf = convert_float8(as_char8(intel_sub_group_block_read_uc8((const global uchar *)(k + c * 16))));
        UNROLL for (uint t = 0; t < ROWS; ++t) if (t < rows) UNROLL for (uint h = 0; h < 4; ++h) {
            float8 qv = vload8(0, q + t * 512 + h * 128 + c);
            float v = a[t][h];
            v = mad(kf.s0, qv.s0, v); v = mad(kf.s1, qv.s1, v); v = mad(kf.s2, qv.s2, v); v = mad(kf.s3, qv.s3, v);
            v = mad(kf.s4, qv.s4, v); v = mad(kf.s5, qv.s5, v); v = mad(kf.s6, qv.s6, v); v = mad(kf.s7, qv.s7, v);
            a[t][h] = v;
        }
    }
    const float sc = IX_SC(k);
#else
    for (uint c = 0; c < 128; ++c) {
        float kv = IX_RD(k + c * 16);
        UNROLL for (uint t = 0; t < ROWS; ++t) if (t < rows) UNROLL for (uint h = 0; h < 4; ++h) a[t][h] = mad(kv, q[t * 512 + h * 128 + c], a[t][h]);
    }
    const float sc = 1.f;
#endif
    UNROLL for (uint t = 0; t < ROWS; ++t) if (t < rows) {
        float s = 0.f;
        UNROLL for (uint h = 0; h < 4; ++h) s = mad(max(a[t][h], 0.f), hw[t * hs + h], s);
        WR(score + (ulong)t * stride + b * 16, s * sc);
    }
}

// Die top größten von n Scores, Gleichstand an die kleinere Position, Ausgabe aufsteigend nach Position.
// Bei n <= top alle Positionen. Ohne Zähler im gemeinsamen Speicher: Die Scores liegen dicht, alle Spuren träfen dieselben Fächer.
// Im Prefill eine Gruppe je Zeile (Achse 1): Zeile r sieht n + r Positionen, ihre Scores beginnen bei r * stride.
inline uint order_key(float s) { uint u = as_uint(s); return u ^ ((uint)(as_int(u) >> 31) | 0x80000000u); }
// Jede Untergruppe hat einen zusammenhängenden Abschnitt und liest ihn am Stück.
inline uint4 order_key4(float4 s) { uint4 u = as_uint4(s); return u ^ (as_uint4(as_int4(u) >> 31) | 0x80000000u); }
inline uint8 order_key8(float8 s) { uint8 u = as_uint8(s); return u ^ (as_uint8(as_int8(u) >> 31) | 0x80000000u); }
kernel SG16 WG(1024) void nano_ix_top(const global float *score, global uint *ids, uint n, uint top, uint stride, local uint *hist) {
    score += (ulong)get_group_id(1) * stride; ids += (ulong)get_group_id(1) * top; n += get_group_id(1);
    uint g = get_sub_group_id(), l = get_sub_group_local_id(), part = (n + 1023) / 1024 * 16, from = g * part, to = min(from + part, n);
    if (n <= top) { for (uint i = from + l; i < to; i += 16) ids[i] = i; return; }
    // Schwelle durch Suche mit 15 Vergleichen je Durchgang. Es gilt: mindestens top Werte ab lo, weniger als top ab hi.
    uint lo = ~0u, hi = 0;
    for (uint i = from; i < to; i += 128) {
        uint8 k = order_key8(RD8(score + i));
        UNROLL for (uint b = 0; b < 8; ++b) if (i + b * 16 + l < to) { lo = min(lo, k[b]); hi = max(hi, k[b]); }
    }
    lo = work_group_reduce_min(lo); hi = work_group_reduce_max(hi) + 1;
    uint edge, need;
    while (true) {
        if (hi - lo == 1) { edge = lo; need = ~0u; break; }
        uint wide = (hi - lo + 15) / 16, c[15];
        UNROLL for (uint j = 0; j < 15; ++j) c[j] = 0;
        for (uint i = from; i < to; i += 64) {
            uint4 k = order_key4(RD4(score + i));
            UNROLL for (uint b = 0; b < 4; ++b) {
                uint v = i + b * 16 + l < to ? k[b] : 0;
                UNROLL for (uint j = 0; j < 15; ++j) c[j] += v >= lo + (j + 1) * wide;
            }
        }
        UNROLL for (uint j = 0; j < 15; ++j) c[j] = sub_group_reduce_add(c[j]);
        // Je Untergruppe eine Zeile im lokalen Speicher, dann summiert jede selbst.
        if (l < 15) { uint v = 0; UNROLL for (uint j = 0; j < 15; ++j) v = l == j ? c[j] : v; hist[g * 16 + l] = v; } else hist[g * 16 + l] = 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        uint sum = 0;
        for (uint i = 0; i < 64; ++i) sum += hist[i * 16 + l];
        barrier(CLK_LOCAL_MEM_FENCE);
        uint best = sub_group_reduce_max(l < 15 && sum >= top ? l + 1 : 0), hit = sub_group_reduce_max((uint)(l < 15 && l + 1 == best && sum == top));
        uint next = min(hi, lo + (best + 1) * wide);
        lo += best * wide;
        if (hit) { edge = lo - 1; need = 0; break; }
        hi = next;
    }
    if (need) {
        uint gt = 0;
        for (uint i = from; i < to; i += 16) gt += i + l < n && order_key(RD(score + i)) > edge;
        need = top - work_group_reduce_add(gt);
    }
    // need: so viele Zeilen mit genau dem Schwellenwert kommen noch hinein, die mit den kleinsten Nummern.
    uint eq = 0, gt = 0;
    for (uint i = from; i < to; i += 16) { uint k = order_key(RD(score + i)); eq += i + l < n && k == edge; gt += i + l < n && k > edge; }
    eq = sub_group_reduce_add(eq); gt = sub_group_reduce_add(gt);
    if (l) eq = gt = 0;
    uint eq0 = sub_group_broadcast(work_group_scan_exclusive_add(eq), 0), room = need > eq0 ? need - eq0 : 0;
    uint at = sub_group_broadcast(work_group_scan_exclusive_add(gt + min(eq, room)), 0);
    for (uint i = from; i < to; i += 16) {
        uint k = order_key(RD(score + i));
        uint same = i + l < n && k == edge, rank = sub_group_scan_exclusive_add(same), in = (i + l < n && k > edge) || (same && rank < room);
        uint slot = at + sub_group_scan_exclusive_add(in);
        if (in) ids[slot] = i + l;
        room -= min(room, sub_group_reduce_add(same));
        at += sub_group_reduce_add(in);
    }
}

// Router: die zehn größten nach sigmoid + bias, Gleichstand an die kleinere Nummer. Gewicht = sigmoid / Summe * scale.
// Alles bleibt in den Registern einer Untergruppe. Im Prefill eine Gruppe je Zeile, Logits im Abstand stride.
kernel SG16 WG(16) void nano_route(const global float *logit, const global float *bias, global uint *ids, global float *g, uint top, float scale, uint stride) {
    logit += (ulong)get_group_id(1) * stride; ids += get_group_id(1) * top; g += get_group_id(1) * top;
    uint l = get_sub_group_local_id();
    float s[32], sum = 0.f;
    UNROLL for (uint i = 0; i < 32; ++i) s[i] = squash(RD(logit + i * 16)) + RD(bias + i * 16);
    for (uint t = 0; t < top; ++t) {
        float m = -INFINITY;
        uint at = 0;
        UNROLL for (uint i = 0; i < 32; ++i) { bool more = s[i] > m; m = more ? s[i] : m; at = more ? i : at; }
        float best = sub_group_reduce_max(m);
        uint id = sub_group_reduce_min(m == best ? at * 16 + l : 0xffffffffu);
        UNROLL for (uint i = 0; i < 32; ++i) s[i] = i * 16 + l == id ? -INFINITY : s[i];
        float v = squash(logit[id]);
        sum += v;
        if (l == 0) { ids[t] = id; g[t] = v; }
    }
    if (l == 0) for (uint t = 0; t < top; ++t) g[t] = g[t] / sum * scale;
}

// Bestes Token je Zeile: out[r] = (Nummer, Logit, Wahrscheinlichkeit). Gleichstand an die kleinere Nummer. V durch 1024 teilbar.
kernel SG16 WG(1024) void nano_top1(const global float *logit, global float4 *out, uint V) {
    uint at = get_sub_group_id() * 16, r = get_group_id(1), id = 0;
    logit += (ulong)r * V;
    float m = -INFINITY, z = 0.f;
    for (uint i = at; i < V; i += 1024) { float v = RD(logit + i); if (v > m) { m = v; id = i + get_sub_group_local_id(); } }
    float best = work_group_reduce_max(m);
    id = work_group_reduce_min(m == best ? id : 0xffffffffu);
    for (uint i = at; i < V; i += 1024) z += exp(RD(logit + i) - best);
    z = work_group_reduce_add(z);
    if (get_local_id(0) == 0) out[r] = (float4)(as_float(id), best, 1.f / z, 0.f);
}
