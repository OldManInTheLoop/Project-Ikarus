"""Offline-Prüfung der Kernel mit -DFLASH_NEXT auf der CPU (Intel OpenCL CPU Runtime), ohne Grafikkarte.
Jeder Kernel rechnet gegen eine unabhängige numpy-Fassung der Formeln aus ikarus-prefill/src/forward.rs.
Aufruf: python3 checks/flash_kernels.py   (im Ordner ikarus-engine)"""
import ctypes as C, numpy as np, os, re, sys
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
cl = C.CDLL("/opt/intel/oneapi/compiler/latest/lib/libintelocl.so") if False else C.CDLL("libOpenCL.so.1")
P = C.c_void_p
for f in "clCreateContext clCreateCommandQueueWithProperties clCreateProgramWithSource clCreateKernel clCreateBuffer".split(): getattr(cl, f).restype = P
def ok(e, w=""):
    if e: raise SystemExit(f"OpenCL {w}: {e}")
n = C.c_uint(); ok(cl.clGetPlatformIDs(0, None, C.byref(n))); pl = (P * n.value)(); cl.clGetPlatformIDs(n, pl, None)
dev = None
for p in pl:
    d = P()
    if cl.clGetDeviceIDs(P(p), C.c_ulong(2), 1, C.byref(d), None) == 0: dev = d; break
if dev is None: raise SystemExit("keine OpenCL-CPU")
e = C.c_int(); ctx = P(cl.clCreateContext(None, 1, C.byref(dev), None, None, C.byref(e))); ok(e.value)
q = P(cl.clCreateCommandQueueWithProperties(ctx, dev, None, C.byref(e))); ok(e.value)
def program(src, opts):
    s = C.c_char_p(src.encode()); p = P(cl.clCreateProgramWithSource(ctx, 1, C.byref(s), None, C.byref(e))); ok(e.value)
    r = cl.clBuildProgram(p, 1, C.byref(dev), opts.encode(), None, None)
    if r:
        b = C.create_string_buffer(20000); cl.clGetProgramBuildInfo(p, dev, 0x1183, C.c_size_t(20000), b, None); raise SystemExit(b.value.decode()[:4000])
    return p
class Buf:
    def __init__(s, a): s.a = np.ascontiguousarray(a); s.h = P(cl.clCreateBuffer(ctx, C.c_ulong(1 | 32), C.c_size_t(s.a.nbytes), s.a.ctypes.data_as(P), C.byref(e))); ok(e.value)
    def get(s): o = np.empty_like(s.a); ok(cl.clEnqueueReadBuffer(q, s.h, 1, C.c_size_t(0), C.c_size_t(o.nbytes), o.ctypes.data_as(P), 0, None, None)); return o
def run(prog, name, local, groups, *args):
    k = P(cl.clCreateKernel(prog, name.encode(), C.byref(e))); ok(e.value, name)
    for i, a in enumerate(args):
        if isinstance(a, Buf): r = cl.clSetKernelArg(k, i, C.c_size_t(8), C.byref(a.h))
        else: v = a if not isinstance(a, int) else C.c_uint(a); r = cl.clSetKernelArg(k, i, C.c_size_t(C.sizeof(v)), C.byref(v))
        ok(r, f"{name} Argument {i}")
    L = (C.c_size_t * 3)(*local); G = (C.c_size_t * 3)(*[a * b for a, b in zip(local, groups)])
    ok(cl.clEnqueueNDRangeKernel(q, k, 3, None, G, L, 0, None, None), name); ok(cl.clFinish(q), name)
rd = lambda f: open(os.path.join(root, f)).read()
opt = "-cl-std=CL3.0 -DFLASH_NEXT"
glue = program(rd("ikarus-engine/kernels/glue.cl"), opt)
iq = program(rd("ikarus-decode/kernels/decode_iq_experts.cl"), opt)
gdn = program(rd("ikarus-prefill/kernels/gdn.cl"), opt)
src = rd("ikarus-prefill/kernels/qsa.cl")
def kernel(name):  # ein Kernel samt Attributen, ohne die DPAS-Kernel der Datei
    a = src.index(f"kernel void {name}("); a = src.rindex("__attribute__((intel_reqd_sub_group_size", 0, a); return src[a:src.index("\n}\n", a) + 3]
qsa = program("#define DIRECT_POOL 1\n" + src.split("// Neon: Langkontext-Decode Split-KV")[0] + kernel("prefill_pool_decode_split") + kernel("prefill_pool_decode_reduce") + "\n#endif\n", opt)
rng = np.random.default_rng(7); F = np.float32
rnd = lambda *s: rng.standard_normal(s).astype(F)
bad = 0
def cmp(name, got, want, tol=2e-5):
    global bad
    r = np.linalg.norm(got.astype(np.float64) - want) / np.linalg.norm(want); good = np.isfinite(got).all() and r < tol; bad += not good
    print(f"{'ok ' if good else 'FALSCH'} {name}: rel {r:.1e}")
sig = lambda x: 1 / (1 + np.exp(-x.astype(np.float64)))

# --- Blockformate mit zufälligen Bytes, Skalen klein und auch negativ
NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113])
def blocks(rows, count, size):
    b = rng.integers(0, 256, (rows, count, size), dtype=np.uint8)
    b[..., :2] = (rng.standard_normal((rows, count)) * 0.01).astype(np.float16)[..., None].view(np.uint8); return b
scale = lambda b: b[..., :2].copy().view(np.float16).astype(np.float64)
def nl(b): x = b[..., 2:]; return (NL[np.concatenate([x & 15, x >> 4], -1)] * scale(b)).reshape(len(b), -1)
def q2(b): x = b[..., 2:, None] >> np.array([0, 2, 4, 6], np.uint8); return (((x & 3).astype(int) - 1).reshape(*b.shape[:2], 64) * scale(b)).reshape(len(b), -1)
grid = np.array([int(x, 0) for x in re.search(r"pub const IQ3S_GRID: \[u32; 512\] = \[(.*?)\];", rd("ikarus-decode/src/iq_tables.rs"), re.S)[1].replace("\n", " ").split(",") if x.strip()], np.uint32)
lut = np.zeros(15488 + 2048, np.uint8); lut[15488:] = grid.view(np.uint8)
def iq3s(b):
    out = np.empty((*b.shape[:2], 256)); g = grid.view(np.uint8).reshape(512, 4).astype(float)
    qs, qh, sg, sc = b[..., 2:66], b[..., 66:74], b[..., 74:106], b[..., 106:110]
    for i in range(64):
        idx = qs[..., i].astype(int) | (((qh[..., i // 8] >> (i % 8)) & 1).astype(int) << 8)
        for j in range(4):
            v = i * 4 + j; s = np.where((sg[..., v // 8] >> (v % 8)) & 1, -1.0, 1.0)
            n4 = (sc[..., v // 64] >> (4 * (v // 32 % 2))) & 15
            out[..., v] = g[idx, j] * s * (1 + 2 * n4.astype(int))
    return (out * scale(b)).reshape(len(b), -1)
top, R = 10, 3
for name, dec, k, per, size in [("iq4_nl", nl, 640, 32, 18), ("q2_0", q2, 640, 64, 18), ("iq3_s", iq3s, 2560, 256, 110)]:
    nout = 24; slots = 7; w = blocks(slots * nout, k // per, size); W = dec(w).reshape(slots, nout, k)
    stride = nout * (k // per) * size; unit = 16; pad = (stride + unit - 1) // unit * unit
    pool = np.zeros((slots, pad), np.uint8); pool[:, :stride] = w.reshape(slots, -1)
    ids = rng.integers(0, slots, (R, top)).astype(np.uint32); route = (ids * (pad // unit)).astype(np.uint32)
    for per_expert in (0, 1):
        x = rnd(R, top, k) if per_expert else rnd(R, k); o = Buf(np.zeros((R, top, nout), F))
        run(iq, f"decode_moe_{name}_gemv", (16, 8, 1), (3, top, 1), Buf(pool), Buf(x), Buf(route), Buf(lut), o, C.c_ulong(unit), nout, k, R, 1, per_expert)
        X = x if per_expert else np.repeat(x[:, None], top, 1)
        cmp(f"Experten {name} je Experte {per_expert}", o.get(), np.einsum("rtnk,rtk->rtn", W[ids], X.astype(float)))
    x = rnd(R, k); o = Buf(np.zeros((R, nout), F))
    run(iq, f"decode_{name}_gemv", (16, 8, 1), (3, 1, 1), Buf(w), Buf(x), o, nout, k, R, Buf(lut))
    cmp(f"dicht {name}", o.get(), x.astype(float) @ W[0].T)

# --- Router Top-10 aus 512, Combine über 2560
H = 2560; lg, x, ws = rnd(R, 512), rnd(R, H), rnd(H) * F(0.01); lg[1, 100] = lg[1, 400] = 9
ids, tw, sw = Buf(np.zeros((R, top), np.uint32)), Buf(np.zeros((R, top), F)), Buf(np.zeros(R, F))
run(glue, "ik_router_top8", (256, 1, 1), (1, R, 1), Buf(lg), Buf(x), Buf(ws), ids, tw, sw, H)
order = np.argsort(-lg, 1, kind="stable")[:, :top]; v = np.take_along_axis(lg, order, 1).astype(float); W = np.exp(v - v[:, :1]); W /= W.sum(1, keepdims=True)
if not (ids.get() == order).all(): bad += 1; print("FALSCH Router-IDs")
cmp("Router-Gewichte", tw.get(), W); cmp("Router geteilt", sw.get(), sig(x @ ws))
eo, so = rnd(R, top, H), rnd(R, H); y = Buf(np.zeros((R, H), F))
run(glue, "ik_moe_combine", (256, 1, 1), (10, R, 1), Buf(eo), tw, Buf(so), sw, y, H)
cmp("Combine", y.get(), np.einsum("rt,rth->rh", W, eo.astype(float)) + sig(x @ ws)[:, None] * so)
em = rnd(R, H); y = Buf(np.zeros((R, 4, H), F)); run(glue, "ik_embed_f32", (256, 1, 1), (10, R, 1), Buf(em), y, H); cmp("Embedding", y.get(), np.repeat(em[:, None], 4, 1), 1e-12)

# --- GDN: 48 Wertköpfe, 16 Gruppen für q und k
V, CV = 48, 10240; PK = CV + 2 * V
qkv, st0, w, ab, a, bias = rnd(R, CV), rnd(3, CV), rnd(CV, 4), rnd(R, 2 * V), -np.abs(rnd(V)), rnd(V)
h = np.concatenate([st0, qkv]).astype(float); z = sum(w[:, j] * h[j:j + R] for j in range(4)); z = z * sig(z)
want = np.empty((R, PK)); u = ab[:, V:].astype(float) + bias
qk = z[:, :4096].reshape(R, 32, 128); want[:, :4096] = (qk / np.sqrt((qk ** 2).sum(-1, keepdims=True) + 1e-6)).reshape(R, -1)
want[:, 4096:CV] = z[:, 4096:]; want[:, CV:CV + V] = sig(ab[:, :V]); want[:, CV + V:] = np.exp(a * np.logaddexp(0, u))
s1, p1 = Buf(st0), Buf(np.zeros((R, PK), F))
run(gdn, "prefill_gdn_decode_prep_fused", (16, 1, 1), (33 + V, 1, 1), Buf(qkv), s1, Buf(w), 0, Buf(ab), Buf(a), Buf(bias), p1, R)
cmp("GDN-Vorbereitung", p1.get(), want); cmp("GDN-Faltungszustand", s1.get(), h[-3:], 1e-12)
s0 = rnd(V, 128, 128) * F(0.1); S = s0.astype(float); out = np.empty((R, V, 128)); X = p1.get().astype(float)
for r in range(R):
    for i in range(V):
        g = i % 16; Q, K = X[r, g * 128:][:128], X[r, 2048 + g * 128:][:128]; S[i] *= X[r, CV + V + i]
        S[i] += np.outer(K * X[r, CV + i], X[r, 4096 + i * 128:][:128] - K @ S[i]); out[r, i] = Q / np.sqrt(128) @ S[i]
s1, o = Buf(s0), Buf(np.zeros((R, V, 128), F)); run(gdn, "prefill_gdn", (128, 1, 1), (8, V, 1), s1, p1, o, R, PK)
cmp("GDN-Rekurrenz", o.get(), out); cmp("GDN-Zustand", s1.get(), S)
s2, ys = Buf(s0), []
for r in range(R):
    o = Buf(np.zeros((V, 128), F)); run(gdn, "prefill_gdn_decode_step1", (128, 1, 1), (8, V, 1), s2, Buf(X[r].astype(F)), o); ys.append(o.get())
cmp("GDN einzeln", np.stack(ys), out)

# --- QSA: 12 Query-Köpfe je KV-Kopf, 4-Bit-KV, 14 Token (volle Gruppen und Rest)
first, T = 11, 14; hist = np.zeros((T, 528), np.uint8); nib = rng.integers(-7, 8, (T, 4, 256)); hist[:, :512] = ((nib[..., ::2] & 15) | ((nib[..., 1::2] & 15) << 4)).reshape(T, 512)
sc = np.abs(rnd(T, 4)) * F(0.2) + F(0.05); hist[:, 512:] = sc.view(np.uint8).reshape(T, 16); KV = nib * sc[..., None].astype(float)
qg = rnd(R, 24, 512); groups, counts = np.zeros((R, 512), np.uint32), np.zeros(R, np.uint32); want = np.empty((R, 24, 256))
for r in range(R):
    c = (first + r + 1) // 4; counts[r] = c; groups[r, :c] = np.arange(c)
    for hd in range(24):
        k = hd // 12; s = KV[:first + r + 1, k] @ qg[r, hd, :256].astype(float) / 16; p = np.exp(s - s.max()); p /= p.sum()
        want[r, hd] = p @ KV[:first + r + 1, 2 + k] * sig(qg[r, hd, 256:])
o = Buf(np.zeros((R, 24, 256), F))
run(qsa, "prefill_pool", (192, 1, 1), (2, R, 1), Buf(qg), Buf(hist), o, R, first, Buf(groups), Buf(counts), Buf(np.zeros((T, 4), np.uint8)))
cmp("QSA mit 24 Köpfen", o.get(), want)
part, o = Buf(np.zeros((R, 24, 16, 258), F)), Buf(np.zeros((R, 24, 256), F))
run(qsa, "prefill_pool_decode_split", (192, 1, 1), (2, R, 16), Buf(qg), Buf(hist), part, R, first, Buf(groups), Buf(counts), Buf(np.zeros((T, 4), np.uint8)), 16)
run(qsa, "prefill_pool_decode_reduce", (16, 1, 1), (24, R, 1), Buf(qg), part, o, R, 16)
cmp("QSA geteilt (Decode)", o.get(), want)
x, w = rnd(R, 24, 512), rnd(256); y = Buf(x); run(glue, "ik_norm_rope", (128, 1, 1), (24, R, 1), y, Buf(w), 256, 512 * 24, 512, 5, P(None))
v = x[..., :256].astype(float); v = v / np.sqrt((v ** 2).mean(-1, keepdims=True) + 1e-6) * w; ang = (5 + np.arange(R))[:, None, None] * 1e7 ** (-np.arange(32) / 32)
W = x.astype(float).copy(); W[..., :256] = v; W[..., :32] = v[..., :32] * np.cos(ang) - v[..., 32:64] * np.sin(ang); W[..., 32:64] = v[..., :32] * np.sin(ang) + v[..., 32:64] * np.cos(ang)
cmp("Norm und RoPE", y.get(), W)

# --- XMX-Prefill: der Matrixbefehl nachgebildet (Zeile r, Spalte n: Summe über k von a[r][k] * b[k][n], FP16-Eingaben)
MAD = """#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
float8 emu_mad(short8 a, int8 b, float8 c) {
  for (uint k = 0; k < 16; k++) { half w = as_half2(b[k / 2])[k % 2];
    for (uint r = 0; r < 8; r++) c[r] = fma((float)as_half((short)sub_group_broadcast((int)a[r], k)), (float)w, c[r]); }
  return c; }
#define intel_sub_group_f16_f16_matrix_mad_k16 emu_mad
"""
xs = rd("ikarus-prefill/kernels/xmx.cl")
def part(a, b): i = xs.index(a); return xs[i:xs.index(b, i)]
xmx = program(MAD + rd("ikarus-prefill/kernels/dense.cl") + rd("ikarus-prefill/kernels/unpack16.cl") + part("#pragma OPENCL", "// 32x64x32 SLM-Tiled")
    + part("inline uint pair_q8(", "// 64x64x32 SLM-Tiled") + part("SG8 kernel void prefill_pack_a_f16(", "__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16,1,1))) kernel void prefill_pair_8x16(")
    + part("// Pure FP16 XMX GEMM 128x64 (0 SLM", "// Pure FP16 XMX GEMM 128x64 mit FP16-Ausgabe") + part("#define SG16 ", "#define EXPERT_FUSED_GU(") + rd("ikarus-prefill/kernels/flash_experts.cl"), opt)
T = {k: np.array([int(x, 0) for x in re.search(rf"pub const {k}: \[\w+; \d+\] = \[(.*?)\];", rd("ikarus-decode/src/iq_tables.rs"), re.S)[1].replace("\n", " ").split(",") if x.strip()]) for k in re.findall(r"pub const (\w+): \[", rd("ikarus-decode/src/iq_tables.rs"))}
f16 = lambda v: np.asarray(v).astype(np.float16).astype(float)
def mm(name, w, x, nout, k, *lutarg):
    R = len(x); a, b = Buf(np.zeros((R + 7) // 8 * k * 8, np.uint16)), Buf(np.zeros((nout + 15) // 16 * k * 8, np.uint32)); o = Buf(np.zeros((R, nout), F))
    run(xmx, "prefill_pack_a_f16", (128, 1, 1), (k // 16, (R + 63) // 64, 1), Buf(x), a, R, k)
    run(xmx, f"prefill_dequant_{name}", (128, 1, 1), ((nout + 15) // 16, (k + 255) // 256, 1), Buf(w), b, nout, k, *lutarg)
    bm = 64 if nout <= 512 else 128; g = ((R + bm - 1) // bm, (nout + 63) // 64)
    run(xmx, f"prefill_gemm_f16_{bm}", (128, 1, 1), (*(g if nout > R else g[::-1]), 1), a, b, o, R, k, nout); return o.get()
for name, dec, k, per, size in [("iq3s", iq3s, 2560, 256, 110), ("iq4nl", nl, 640, 32, 18), ("q2_0", q2, 640, 64, 18)]:
    x, w = rnd(37, k), blocks(324, k // per, size); cmp(f"XMX dicht {name}", mm(name, w, x, 324, k, Buf(lut)), f16(x) @ f16(dec(w)).T)
x, w = rnd(70, 10240), rnd(324, 10240) * F(0.01); b = w.view(np.uint32) >> 16; W = (b << 16).view(F)
cmp("XMX dicht bf16, K = 10240", mm("bf16", b.astype(np.uint16), x, 324, 10240), f16(x) @ f16(W).T)

# Kacheln wie im Host (engine/experts.rs): je Experte 8er-Blöcke, höchstens 256 Zeilen, Pool-Plätze durcheinander
def tiles_of(ids, place):
    t, slot = [], []
    for e in rng.permutation(np.unique(ids)):
        at = np.flatnonzero(ids.reshape(-1) == e)
        for i in range(0, len(at), 256):
            c = at[i:i + 256]; t.append((place[e], len(slot) // 8, len(c), 0)); slot += list(c) + [0xFFFFFFFF] * (-len(c) % 8)
    return np.array(t, np.uint32), np.array(slot, np.uint32)
def experts(gty, gsize, dty, ddec, dper, gdec, table):
    R, E, k, ff, n = 150, 6, 256, 64, 128   # kleine Maße, dieselben Kernel
    gw, uw, dw = blocks(E * ff, k // 256, gsize), blocks(E * ff, k // 256, gsize), blocks(E * n, 2, 18) if dper == 32 else blocks(E * n, 1, 18)
    up = -(-ff * gsize // 64) * 64; dn = 2 * up; st = dn + -(-n * dw.shape[1] * 18 // 64) * 64
    order = rng.permutation(E); pool = np.zeros((E, st), np.uint8)
    for e in range(E):
        p = pool[order[e]]
        for o, w, m in ((0, gw, ff), (up, uw, ff), (dn, dw, n)): v = w[e * m:(e + 1) * m].reshape(-1); p[o:o + len(v)] = v
    ids = np.stack([np.append(rng.choice(E - 1, 4, replace=False), E - 1) for _ in range(R)] * 2, 0).reshape(2, R, 5).transpose(1, 0, 2).reshape(R, 10)
    x = rnd(R, k); t, slot = tiles_of(ids, order * (st // 64)); nb = len(slot) // 8
    a, mid, o = Buf(np.zeros(nb * k * 8, np.uint16)), Buf(np.zeros(nb * ff * 8, np.uint16)), Buf(np.zeros((R, 10, n), F)); S, Tl, L = Buf(slot), Buf(t), Buf(table)
    run(xmx, "prefill_pack_tiles", (128, 1, 1), (k // 16, (nb + 7) // 8, 1), Buf(x), a, S, k, nb)
    run(xmx, f"prefill_tiles_gu_{gty}", (512, 1, 1), (ff // 64, len(t), 1), a, Buf(pool), Buf(pool[:, :].reshape(-1)[up:].copy()), mid, Tl, L, k, ff)
    run(xmx, f"prefill_tiles_dn_{dty}", (512, 1, 1), (n // 64, len(t), 1), mid, Buf(pool.reshape(-1)[dn:].copy()), o, Tl, S, ff, n)
    G, U, D = (f16(d(w)).reshape(E, m, -1) for d, w, m in ((gdec, gw, ff), (gdec, uw, ff), (ddec, dw, n)))
    X = f16(x); g, u = np.einsum("rk,rtnk->rtn", X, G[ids]), np.einsum("rk,rtnk->rtn", X, U[ids])
    cmp(f"XMX-Experten {gty} / {dty}, {len(t)} Kacheln", o.get(), np.einsum("rtk,rtnk->rtn", f16(g * sig(g) * u), D[ids]), 3e-4)
full = np.zeros(33920, np.uint8); full[:128] = T["KSIGNS_IQ2XS"]
G8 = {}
for name, at, ty in (("IQ2XXS", 128, np.uint64), ("IQ2XS", 2176, np.uint64), ("IQ2S", 6272, np.uint64), ("IQ3XXS", 14464, np.uint32), ("IQ3S", 15488, np.uint32)):
    v = T[name + "_GRID"].astype(ty).view(np.uint8); full[at:at + len(v)] = v; G8[name] = v.reshape(len(T[name + "_GRID"]), -1).astype(float)
bits = lambda s: 1.0 - 2.0 * ((np.asarray(s).astype(int)[..., None] >> np.arange(8)) & 1)
def iq(fmt):
    def dec(b):
        out = np.empty((*b.shape[:2], 32, 8)); B = b.astype(np.uint32); sg = T["KSIGNS_IQ2XS"]; nib = lambda o, i: (B[..., o + i // 2] >> (4 * (i % 2))) & 15
        for i in range(32):
            g, j = divmod(i, 4)
            if fmt in ("iq2xxs", "iq3xxs"):
                o = 6 + 8 * g if fmt == "iq2xxs" else 66 + 4 * g; w = B[..., o] | B[..., o + 1] << 8 | B[..., o + 2] << 16 | B[..., o + 3] << 24
                sign, sc = sg[(w >> (7 * j)) & 127], 0.5 + (w >> 28)
                mag = G8["IQ2XXS"][B[..., 2 + 8 * g + j]] if fmt == "iq2xxs" else np.concatenate([G8["IQ3XXS"][B[..., 2 + 2 * i + h]] for h in (0, 1)], -1)
                sc = sc * (0.25 if fmt == "iq2xxs" else 0.5)
            elif fmt == "iq2xs": c = B[..., 2 + 2 * i] | B[..., 3 + 2 * i] << 8; sign, sc, mag = sg[c >> 9], (0.5 + nib(66, i // 2)) * 0.25, G8["IQ2XS"][c & 511]
            else: c = B[..., 2 + i] | ((B[..., 66 + g] >> (2 * j)) & 3) << 8; sign, sc, mag = B[..., 34 + i], (0.5 + nib(74, i // 2)) * 0.25, G8["IQ2S"][c]
            out[..., i, :] = bits(sign) * mag * np.asarray(sc)[..., None]
        return (out.reshape(*b.shape[:2], 256) * scale(b)).reshape(len(b), -1)
    return dec
experts("iq3s", 110, "iq4nl", nl, 32, iq3s, full); experts("iq3s", 110, "q2_0", q2, 64, iq3s, full)
for f, size in (("iq2xxs", 66), ("iq2xs", 74), ("iq2s", 82), ("iq3xxs", 98)): experts(f, size, "q2_0", q2, 64, iq(f), full)
# --- HC: Streuen und Norm in einem Start, gegen numpy und gegen die getrennten Kernel
for name, prog, D in (("Flash", glue, 2560), ("Qwen4", program(rd("ikarus-engine/kernels/glue.cl"), "-cl-std=CL3.0"), 2048)):
    for R in (1, 4, 63):
        hc, y, inj, w = 3 * rnd(R, 4, D), rnd(R, D), 2 * rnd(R, 4), rnd(4, D)
        a, b, xa, xb, Y, I, W = Buf(hc), Buf(hc), Buf(np.zeros_like(hc)), Buf(np.zeros_like(hc)), Buf(y), Buf(inj), Buf(w)
        eps = C.c_float(1e-6)
        run(prog, "ik_hc_scatter", (256, 1, 1), (D // 256, R, 1), a, Y, I, D)
        run(prog, "ik_group_rmsnorm", (256, 1, 1), (4, R, 1), a, W, xa, D, 4 * D, D, D, eps)
        run(prog, "ik_hc_scatter_norm", (256, 1, 1), (4, R, 1), b, Y, I, W, xb, eps)
        want = hc + y[:, None].astype(np.float64) * 2 * sig(inj / 4)[..., None]
        cmp(f"{name} hc_scatter_norm Strom R={R}", b.get(), want)
        cmp(f"{name} hc_scatter_norm Norm R={R}", xb.get(), want / np.sqrt((want ** 2).mean(-1, keepdims=True) + 1e-6) * w)
        eq = (a.get() == b.get()).all() and (xa.get() == xb.get()).all(); d = np.abs(xa.get() - xb.get()).max()
        print(f"    gegen getrennte Kernel: {'bitgleich' if eq else f'größte Abweichung {d:.1e}'}")
print("Fehler:", bad); sys.exit(bad != 0)
