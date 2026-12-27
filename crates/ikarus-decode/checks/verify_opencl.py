#!/usr/bin/env python3
"""Offline CPU-OpenCL numerical verification of all 12 decode_ops.cl kernels against FP64 reference.
Zero B70 GPU load: strictly selects CL_DEVICE_TYPE_CPU."""
import ctypes
import math
import random
import struct
import sys
from pathlib import Path

CL_DEVICE_TYPE_CPU = 1 << 1
CL_MEM_READ_ONLY = 1 << 2
CL_MEM_WRITE_ONLY = 1 << 1
CL_MEM_READ_WRITE = 1 << 0
CL_MEM_COPY_HOST_PTR = 1 << 5
CL_TRUE = 1

lib = ctypes.CDLL("libOpenCL.so.1")
c_int = ctypes.c_int
c_uint = ctypes.c_uint
c_size_t = ctypes.c_size_t
c_void_p = ctypes.c_void_p
c_char_p = ctypes.c_char_p

def ck(err, msg=""):
    if err != 0:
        raise RuntimeError(f"OpenCL error {err}: {msg}")

# Discover CPU OpenCL device
num_plat = c_uint(0)
ck(lib.clGetPlatformIDs(0, None, ctypes.byref(num_plat)), "get plat count")
plats = (c_void_p * num_plat.value)()
ck(lib.clGetPlatformIDs(num_plat.value, plats, None), "get plats")

cpu_dev = None
for p in plats:
    nd = c_uint(0)
    rc = lib.clGetDeviceIDs(c_void_p(p), CL_DEVICE_TYPE_CPU, 0, None, ctypes.byref(nd))
    if rc == 0 and nd.value > 0:
        devs = (c_void_p * nd.value)()
        ck(lib.clGetDeviceIDs(c_void_p(p), CL_DEVICE_TYPE_CPU, nd.value, devs, None))
        cpu_dev = c_void_p(devs[0])
        break

if cpu_dev is None:
    print("ERROR: No CPU OpenCL device found", file=sys.stderr)
    sys.exit(2)

err = c_int(0)
lib.clCreateContext.restype = c_void_p
ctx = c_void_p(lib.clCreateContext(None, 1, ctypes.byref(cpu_dev), None, None, ctypes.byref(err)))
ck(err.value, "clCreateContext")

lib.clCreateCommandQueue.restype = c_void_p
queue = c_void_p(lib.clCreateCommandQueue(ctx, cpu_dev, 0, ctypes.byref(err)))
ck(err.value, "clCreateCommandQueue")

src_path = Path(__file__).resolve().parent.parent / "kernels/decode_ops.cl"
src_bytes = src_path.read_bytes()
src_ptr = ctypes.c_char_p(src_bytes)
src_len = c_size_t(len(src_bytes))

lib.clCreateProgramWithSource.restype = c_void_p
prog = c_void_p(lib.clCreateProgramWithSource(ctx, 1, ctypes.byref(src_ptr), ctypes.byref(src_len), ctypes.byref(err)))
ck(err.value, "clCreateProgramWithSource")

rc = lib.clBuildProgram(prog, 1, ctypes.byref(cpu_dev), b"-cl-std=CL3.0 -cl-mad-enable", None, None)
if rc != 0:
    log_sz = c_size_t(0)
    lib.clGetProgramBuildInfo(prog, cpu_dev, 0x1183, 0, None, ctypes.byref(log_sz))
    buf = ctypes.create_string_buffer(log_sz.value)
    lib.clGetProgramBuildInfo(prog, cpu_dev, 0x1183, log_sz.value, buf, None)
    print(buf.value.decode("utf-8", "replace"), file=sys.stderr)
    ck(rc, "clBuildProgram")

lib.clCreateBuffer.restype = c_void_p
lib.clCreateKernel.restype = c_void_p

def mk_buf(flags, data_bytes):
    e = c_int(0)
    b = c_void_p(lib.clCreateBuffer(ctx, flags, c_size_t(len(data_bytes)), ctypes.c_char_p(data_bytes), ctypes.byref(e)))
    ck(e.value, "clCreateBuffer")
    return b

def mk_out(nbytes):
    e = c_int(0)
    b = c_void_p(lib.clCreateBuffer(ctx, CL_MEM_READ_WRITE, c_size_t(nbytes), None, ctypes.byref(e)))
    ck(e.value, "clCreateBuffer out")
    return b

def read_f32(buf, count):
    arr = (ctypes.c_float * count)()
    ck(lib.clEnqueueReadBuffer(queue, buf, CL_TRUE, c_size_t(0), c_size_t(count * 4), arr, 0, None, None), "read")
    return list(arr)

def run_kernel(name, args, gsize, lsize):
    e = c_int(0)
    k = c_void_p(lib.clCreateKernel(prog, name.encode(), ctypes.byref(e)))
    ck(e.value, f"clCreateKernel {name}")
    for i, a in enumerate(args):
        ck(lib.clSetKernelArg(k, i, c_size_t(ctypes.sizeof(a)), ctypes.byref(a)), f"setArg {name}[{i}]")
    dim = len(gsize)
    g = (c_size_t * dim)(*gsize)
    l = (c_size_t * dim)(*lsize)
    ck(lib.clEnqueueNDRangeKernel(queue, k, dim, None, g, l, 0, None, None), f"enqueue {name}")
    ck(lib.clFinish(queue), f"finish {name}")
    lib.clReleaseKernel(k)

def f16_to_f32(bits):
    return struct.unpack("<e", struct.pack("<H", bits))[0]

def f32_to_f16_bits(val):
    return struct.unpack("<H", struct.pack("<e", val))[0]

def pack_f32(vals):
    return struct.pack(f"<{len(vals)}f", *vals)

def check_close(name, got, want, tol=1e-4):
    max_err = max(abs(a - b) for a, b in zip(got, want))
    assert max_err <= tol, f"{name}: max_err={max_err:.3e} > tol={tol:.1e}"
    print(f"  [PASS] {name:24s} max_abs_err={max_err:.3e}")

# Deterministic PRNG
seed = 123456789
def rand_u8():
    global seed
    seed = (1103515245 * seed + 12345) & 0x7FFFFFFF
    return (seed >> 16) & 0xFF

def rand_f32():
    return (rand_u8() / 255.0 - 0.5) * 1.5

# 1. decode_rmsnorm_f32
dim, rows = 64, 3
x = [rand_f32() for _ in range(rows * dim)]
w = [0.5 + rand_f32() * 0.2 for _ in range(dim)]
eps = 1e-6
want = []
for r in range(rows):
    xr = x[r*dim:(r+1)*dim]
    inv = 1.0 / math.sqrt(sum(v*v for v in xr) / dim + eps)
    want.extend([xr[i] * inv * w[i] for i in range(dim)])
bx, bw, by = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, pack_f32(x)), mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, pack_f32(w)), mk_out(rows * dim * 4)
run_kernel("decode_rmsnorm_f32", [bx, bw, by, c_uint(dim), ctypes.c_float(eps)], (rows * 16,), (16,))
check_close("decode_rmsnorm_f32", read_f32(by, rows * dim), want, tol=1e-5)

# 2. decode_swiglu_f32
n_el = 128
gate = [rand_f32() for _ in range(n_el)]
up = [rand_f32() for _ in range(n_el)]
want = [(g / (1.0 + math.exp(-g))) * u for g, u in zip(gate, up)]
bg, bu, bo = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, pack_f32(gate)), mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, pack_f32(up)), mk_out(n_el * 4)
run_kernel("decode_swiglu_f32", [bg, bu, bo, c_uint(n_el)], (n_el,), (16,))
check_close("decode_swiglu_f32", read_f32(bo, n_el), want, tol=1e-5)

# 3. decode_gdn_step_fp32 (d_k=32, d_v=32, n_heads=4, n_k_heads=2, batch=2 — 2:1-Ratio & 1/sqrt(d_k) wie forward.rs)
dk, dv, nh, nkh, bs = 32, 32, 4, 2, 2
state = [rand_f32() * 0.2 for _ in range(bs * nh * dk * dv)]
q = [rand_f32() * 0.5 for _ in range(bs * nkh * dk)]
k_vec = [rand_f32() * 0.5 for _ in range(bs * nkh * dk)]
v_vec = [rand_f32() * 0.5 for _ in range(bs * nh * dv)]
dec = [0.85, 0.92, 0.77, 0.95, 0.81, 0.89, 0.73, 0.94]
bet = [0.4, 0.6, 0.5, 0.3, 0.45, 0.55, 0.35, 0.65]
q_scale = 1.0 / math.sqrt(dk)
s_ref = list(state)
o_ref = [0.0] * (bs * nh * dv)
for b in range(bs):
    for h in range(nh):
        bh = b * nh + h
        bkh = b * nkh + (h % nkh)
        soff = bh * dk * dv
        for idx in range(dk * dv):
            s_ref[soff + idx] *= dec[bh]
        for j in range(dv):
            vp = sum(s_ref[soff + i * dv + j] * k_vec[bkh * dk + i] for i in range(dk))
            dl = bet[bh] * (v_vec[bh * dv + j] - vp)
            oj = 0.0
            for i in range(dk):
                s_ref[soff + i * dv + j] += k_vec[bkh * dk + i] * dl
                oj += s_ref[soff + i * dv + j] * (q[bkh * dk + i] * q_scale)
            o_ref[bh * dv + j] = oj
bs_b = mk_buf(CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, pack_f32(state))
bq_b = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, pack_f32(q))
bk_b = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, pack_f32(k_vec))
bv_b = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, pack_f32(v_vec))
bd_b = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, pack_f32(dec))
bb_b = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, pack_f32(bet))
bo_b = mk_out(bs * nh * dv * 4)
run_kernel("decode_gdn_step_fp32", [bs_b, bq_b, bk_b, bv_b, bd_b, bb_b, bo_b, c_uint(dk), c_uint(dv), c_uint(nh), c_uint(nkh)], (dv, nh, bs), (16, 1, 1))
check_close("decode_gdn_step_fp32(o)", read_f32(bo_b, bs * nh * dv), o_ref, tol=1e-5)
check_close("decode_gdn_step_fp32(S)", read_f32(bs_b, bs * nh * dk * dv), s_ref, tol=1e-5)

# Helper for GEMV tests (n_out=4, k=512, rows=3, split_k=2)
N_OUT, K_DIM, ROWS, SPLIT_K = 4, 512, 3, 2
act = [rand_f32() * 0.25 for _ in range(ROWS * K_DIM)]
b_act = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, pack_f32(act))

def test_gemv(kname, w_bytes, w_f64_mat):
    bw = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, w_bytes)
    # Beide Pfade prüfen: B1-Schnellpfad (rows=1) und Multi-Row-Pfad (rows=ROWS) (Neon-2)
    for test_rows in (1, ROWS):
        bo = mk_out(SPLIT_K * test_rows * N_OUT * 4)
        run_kernel(kname, [bw, b_act, bo, c_uint(N_OUT), c_uint(K_DIM), c_uint(test_rows), c_uint(SPLIT_K)], (N_OUT * 16, SPLIT_K), (16, 1))
        raw = read_f32(bo, SPLIT_K * test_rows * N_OUT)
        got = [sum(raw[sp * test_rows * N_OUT + r * N_OUT + n] for sp in range(SPLIT_K)) for r in range(test_rows) for n in range(N_OUT)]
        want = [sum(w_f64_mat[n][ki] * act[r * K_DIM + ki] for ki in range(K_DIM)) for r in range(test_rows) for n in range(N_OUT)]
        check_close(f"{kname}(r={test_rows})", got, want, tol=1e-3)

def qk_sc_min(sc, j):
    if j < 4: return sc[j] & 63, sc[j + 4] & 63
    return (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)

# 4. Q5_K
w_q5k = bytearray()
m_q5k = []
for _ in range(N_OUT):
    row = []
    for _ in range(K_DIM // 256):
        d_b, dm_b = f32_to_f16_bits(0.02 + rand_u8() / 5000.0), f32_to_f16_bits(0.01 + rand_u8() / 5000.0)
        sc = bytes(rand_u8() for _ in range(12))
        qh = bytes(rand_u8() for _ in range(32))
        qs = bytes(rand_u8() for _ in range(128))
        w_q5k += struct.pack("<HH", d_b, dm_b) + sc + qh + qs
        d, dm = f16_to_f32(d_b), f16_to_f32(dm_b)
        blk = [0.0] * 256
        for ig in range(4):
            s0, m0 = qk_sc_min(sc, ig*2); s1, m1 = qk_sc_min(sc, ig*2+1)
            u1, u2 = 1 << (ig*2), 1 << (ig*2+1)
            for l in range(32):
                qb, hb = qs[ig*32+l], qh[l]
                blk[ig*64+l] = d*s0*((qb&15)|(16 if hb&u1 else 0)) - dm*m0
                blk[ig*64+32+l] = d*s1*((qb>>4)|(16 if hb&u2 else 0)) - dm*m1
        row.extend(blk)
    m_q5k.append(row)
test_gemv("decode_q5_k_gemv", bytes(w_q5k), m_q5k)

# 5. Q6_K
w_q6k = bytearray()
m_q6k = []
for _ in range(N_OUT):
    row = []
    for _ in range(K_DIM // 256):
        ql = bytes(rand_u8() for _ in range(128))
        qh = bytes(rand_u8() for _ in range(64))
        sc = bytes(rand_u8() for _ in range(16))
        d_b = f32_to_f16_bits(0.015 + rand_u8() / 5000.0)
        w_q6k += ql + qh + sc + struct.pack("<H", d_b)
        d = f16_to_f32(d_b)
        blk = [0.0] * 256
        for n128 in range(2):
            for l in range(32):
                is_ = l // 16
                ql0, ql1, qhb = ql[n128*64+l], ql[n128*64+32+l], qh[n128*32+l]
                q1 = ((ql0&15)|((qhb&3)<<4)) - 32
                q2 = ((ql1&15)|(((qhb>>2)&3)<<4)) - 32
                q3 = ((ql0>>4)|(((qhb>>4)&3)<<4)) - 32
                q4 = ((ql1>>4)|(((qhb>>6)&3)<<4)) - 32
                s8 = lambda b: b - 256 if b >= 128 else b
                blk[n128*128+l] = d * s8(sc[n128*8+is_]) * q1
                blk[n128*128+32+l] = d * s8(sc[n128*8+is_+2]) * q2
                blk[n128*128+64+l] = d * s8(sc[n128*8+is_+4]) * q3
                blk[n128*128+96+l] = d * s8(sc[n128*8+is_+6]) * q4
        row.extend(blk)
    m_q6k.append(row)
test_gemv("decode_q6_k_gemv", bytes(w_q6k), m_q6k)

# 6. Q8_0
w_q8 = bytearray()
m_q8 = []
for _ in range(N_OUT):
    row = []
    for _ in range(K_DIM // 32):
        d_b = f32_to_f16_bits(0.01 + rand_u8() / 5000.0)
        qs = bytes(rand_u8() for _ in range(32))
        w_q8 += struct.pack("<H", d_b) + qs
        d = f16_to_f32(d_b)
        row.extend(d * (b - 256 if b >= 128 else b) for b in qs)
    m_q8.append(row)
test_gemv("decode_q8_0_gemv", bytes(w_q8), m_q8)

# 7. Q4_K
w_q4k = bytearray()
m_q4k = []
for _ in range(N_OUT):
    row = []
    for _ in range(K_DIM // 256):
        d_b, dm_b = f32_to_f16_bits(0.02 + rand_u8() / 5000.0), f32_to_f16_bits(0.01 + rand_u8() / 5000.0)
        sc = bytes(rand_u8() for _ in range(12))
        qs = bytes(rand_u8() for _ in range(128))
        w_q4k += struct.pack("<HH", d_b, dm_b) + sc + qs
        d, dm = f16_to_f32(d_b), f16_to_f32(dm_b)
        blk = [0.0] * 256
        for ig in range(4):
            s0, m0 = qk_sc_min(sc, ig*2); s1, m1 = qk_sc_min(sc, ig*2+1)
            for l in range(32):
                qb = qs[ig*32+l]
                blk[ig*64+l] = d*s0*(qb&15) - dm*m0
                blk[ig*64+32+l] = d*s1*(qb>>4) - dm*m1
        row.extend(blk)
    m_q4k.append(row)
test_gemv("decode_q4_k_gemv", bytes(w_q4k), m_q4k)

# 8. IQ4_XS
IQ4NL = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
w_iq4 = bytearray()
m_iq4 = []
for _ in range(N_OUT):
    row = []
    for _ in range(K_DIM // 256):
        d_b = f32_to_f16_bits(0.005 + rand_u8() / 20000.0)
        sc_h = rand_u8() | (rand_u8() << 8)
        sc_l = bytes(rand_u8() for _ in range(4))
        qs = bytes(rand_u8() for _ in range(128))
        w_iq4 += struct.pack("<HH", d_b, sc_h) + sc_l + qs
        d = f16_to_f32(d_b)
        blk = [0.0] * 256
        for ib in range(8):
            ls = ((sc_l[ib//2] >> ((ib&1)*4)) & 15) | (((sc_h >> (ib*2)) & 3) << 4)
            dl = d * (ls - 32)
            for l in range(16):
                qb = qs[ib*16+l]
                blk[ib*32+l] = dl * IQ4NL[qb & 15]
                blk[ib*32+16+l] = dl * IQ4NL[qb >> 4]
        row.extend(blk)
    m_iq4.append(row)
test_gemv("decode_iq4_xs_gemv", bytes(w_iq4), m_iq4)

# 9. BF16
w_bf16 = bytearray()
m_bf16 = []
for _ in range(N_OUT):
    row = []
    for _ in range(K_DIM):
        v = rand_f32() * 0.5
        u32 = struct.unpack("<I", struct.pack("<f", v))[0]
        h16 = (u32 >> 16) & 0xFFFF
        w_bf16 += struct.pack("<H", h16)
        row.append(struct.unpack("<f", struct.pack("<I", h16 << 16))[0])
    m_bf16.append(row)
test_gemv("decode_bf16_gemv", bytes(w_bf16), m_bf16)

# 10. decode_qsa_attention_ikv4 (real IKV4G401 2112-B groups + tail tokens)
rng = random.Random(20261218)
N_QH = 16
BATCH = 2
MAX_G = 8
NUM_POOL = 6
D_HEAD = 256
SCALE = 1.0 / math.sqrt(D_HEAD)

def pack_ikv4_token():
    raw = bytearray()
    vecs = []
    for _ in range(4):
        vals = [rng.randint(-7, 7) for _ in range(D_HEAD)]
        vecs.append(vals)
        for i in range(0, D_HEAD, 2):
            lo = vals[i] & 0x0F
            hi = vals[i + 1] & 0x0F
            raw.append(lo | (hi << 4))
    scales = [rng.uniform(0.05, 0.25) for _ in range(4)]
    for s in scales:
        raw += struct.pack("<f", s)
    assert len(raw) == 528
    deq = [[v * s for v in vec] for vec, s in zip(vecs, scales)]
    return bytes(raw), deq

kv_pool_bytes = bytearray()
kv_pool_deq = []
for _ in range(NUM_POOL):
    grp_deq = []
    for _ in range(4):
        tb, td = pack_ikv4_token()
        kv_pool_bytes += tb
        grp_deq.append(td)
    kv_pool_deq.append(grp_deq)

tail_bytes = bytearray()
tail_deq = []
for _ in range(BATCH):
    grp_deq = []
    for _ in range(4):
        tb, td = pack_ikv4_token()
        tail_bytes += tb
        grp_deq.append(td)
    tail_deq.append(grp_deq)

selected_ids_per_b = [[4, 1, 5], [0, 3]]
n_selected_list = [len(x) for x in selected_ids_per_b]
n_tail_list = [3, 1]
selected_ids_flat = []
for row in selected_ids_per_b:
    selected_ids_flat.extend(row + [0] * (MAX_G - len(row)))

q_all = [rand_f32() * 0.5 for _ in range(BATCH * N_QH * D_HEAD)]

buf_q = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, struct.pack(f"<{len(q_all)}f", *q_all))
buf_kv = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes(kv_pool_bytes))
buf_sids = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, struct.pack(f"<{len(selected_ids_flat)}I", *selected_ids_flat))
buf_nsel = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, struct.pack(f"<{BATCH}I", *n_selected_list))
buf_tail = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes(tail_bytes))
buf_ntail = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, struct.pack(f"<{BATCH}I", *n_tail_list))
buf_qsa_out = mk_out(BATCH * N_QH * D_HEAD * 4)

run_kernel(
    "decode_qsa_attention_ikv4",
    [buf_q, buf_kv, buf_sids, buf_nsel, buf_tail, buf_ntail, buf_qsa_out, c_uint(N_QH), c_uint(MAX_G), ctypes.c_float(SCALE)],
    (16 * N_QH, BATCH),
    (16, 1),
)
got_qsa = read_f32(buf_qsa_out, BATCH * N_QH * D_HEAD)

max_err_qsa = 0.0
for b in range(BATCH):
    toks = []
    for gid in selected_ids_per_b[b]:
        toks.extend(kv_pool_deq[gid])
    for t in range(n_tail_list[b]):
        toks.append(tail_deq[b][t])
    for qh in range(N_QH):
        kvh = qh // (N_QH // 2)
        q_vec = q_all[(b * N_QH + qh) * D_HEAD : (b * N_QH + qh + 1) * D_HEAD]
        scores = [sum(q_vec[d] * tok[kvh][d] for d in range(D_HEAD)) * SCALE for tok in toks]
        m = max(scores)
        exps = [math.exp(s - m) for s in scores]
        inv_l = 1.0 / sum(exps)
        for d in range(D_HEAD):
            ref = sum(exps[ti] * toks[ti][2 + kvh][d] for ti in range(len(toks))) * inv_l
            err = abs(got_qsa[(b * N_QH + qh) * D_HEAD + d] - ref)
            if err > max_err_qsa:
                max_err_qsa = err
assert max_err_qsa < 2e-5, f"qsa max_err={max_err_qsa}"
print(f"  [PASS] decode_qsa_attention_ikv4 max_abs_err={max_err_qsa:.3e}")

# 11. decode_moe_router_topk8 (256 experts, deterministic tie-breaking + softmax norm)
R_ROWS = 3
logits_flat = []
for r in range(R_ROWS):
    row = [rand_f32() * 2.0 for _ in range(256)]
    if r == 1:
        row[17] = 5.0
        row[103] = 5.0
        row[240] = 5.0
    logits_flat.extend(row)

buf_logits = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, struct.pack(f"<{len(logits_flat)}f", *logits_flat))
buf_top_ids = mk_out(R_ROWS * 8 * 4)
buf_top_w = mk_out(R_ROWS * 8 * 4)
run_kernel("decode_moe_router_topk8", [buf_logits, buf_top_ids, buf_top_w], (16 * R_ROWS,), (16,))

ids_arr = (ctypes.c_uint * (R_ROWS * 8))()
ck(lib.clEnqueueReadBuffer(queue, buf_top_ids, CL_TRUE, c_size_t(0), c_size_t(R_ROWS * 8 * 4), ids_arr, 0, None, None), "read ids")
got_ids = list(ids_arr)
got_w = read_f32(buf_top_w, R_ROWS * 8)

max_err_router = 0.0
for r in range(R_ROWS):
    row = logits_flat[r * 256 : (r + 1) * 256]
    m = max(row)
    probs = [math.exp(x - m) for x in row]
    s = sum(probs)
    probs = [p / s for p in probs]
    ref_ids = sorted(range(256), key=lambda i: (-probs[i], i))[:8]
    top_s = sum(probs[i] for i in ref_ids)
    ref_w = [probs[i] / top_s for i in ref_ids]
    assert got_ids[r * 8 : (r + 1) * 8] == ref_ids, f"router ids mismatch row={r}: {got_ids[r*8:(r+1)*8]} vs {ref_ids}"
    for k_i in range(8):
        err = abs(got_w[r * 8 + k_i] - ref_w[k_i])
        if err > max_err_router:
            max_err_router = err
assert max_err_router < 1e-5, f"router w max_err={max_err_router}"
print(f"  [PASS] decode_moe_router_topk8  exact IDs + max_w_err={max_err_router:.3e}")

# 12. decode_moe_combine_f32 (mit shared_w-Gate + Test mit und ohne residual für HC-Scatter, #71/#80/#81)
C_DIM = 2048
C_ROWS = 2
routed_out = [rand_f32() for _ in range(C_ROWS * 8 * C_DIM)]
top_w = [rng.uniform(0.05, 0.25) for _ in range(C_ROWS * 8)]
shared_out = [rand_f32() for _ in range(C_ROWS * C_DIM)]
shared_w = [1.0 / (1.0 + math.exp(-rand_f32() * 2.0)) for _ in range(C_ROWS)]
residual = [rand_f32() for _ in range(C_ROWS * C_DIM)]

buf_routed = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, struct.pack(f"<{len(routed_out)}f", *routed_out))
buf_tw = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, struct.pack(f"<{len(top_w)}f", *top_w))
buf_shared = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, struct.pack(f"<{len(shared_out)}f", *shared_out))
buf_sw = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, struct.pack(f"<{len(shared_w)}f", *shared_w))
buf_res = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, struct.pack(f"<{len(residual)}f", *residual))
buf_comb = mk_out(C_ROWS * C_DIM * 4)

# 12a: mit residual
run_kernel(
    "decode_moe_combine_f32",
    [buf_routed, buf_tw, buf_shared, buf_sw, buf_res, buf_comb, c_uint(C_DIM), c_uint(C_ROWS)],
    (C_DIM, C_ROWS),
    (16, 1),
)
got_comb = read_f32(buf_comb, C_ROWS * C_DIM)

max_err_comb = 0.0
for r in range(C_ROWS):
    for d in range(C_DIM):
        ref = 0.0
        for k_i in range(8):
            ref += top_w[r * 8 + k_i] * routed_out[(r * 8 + k_i) * C_DIM + d]
        ref += shared_w[r] * shared_out[r * C_DIM + d] + residual[r * C_DIM + d]
        err = abs(got_comb[r * C_DIM + d] - ref)
        if err > max_err_comb:
            max_err_comb = err
assert max_err_comb < 1e-5, f"combine(+res) max_err={max_err_comb}"
print(f"  [PASS] decode_moe_combine_f32(+res) max_abs_err={max_err_comb:.3e}")

# 12b: ohne residual (NULL für HC-Scatter-Graph in #81)
run_kernel(
    "decode_moe_combine_f32",
    [buf_routed, buf_tw, buf_shared, buf_sw, c_void_p(0), buf_comb, c_uint(C_DIM), c_uint(C_ROWS)],
    (C_DIM, C_ROWS),
    (16, 1),
)
got_comb_nores = read_f32(buf_comb, C_ROWS * C_DIM)

max_err_comb_nores = 0.0
for r in range(C_ROWS):
    for d in range(C_DIM):
        ref = 0.0
        for k_i in range(8):
            ref += top_w[r * 8 + k_i] * routed_out[(r * 8 + k_i) * C_DIM + d]
        ref += shared_w[r] * shared_out[r * C_DIM + d]
        err = abs(got_comb_nores[r * C_DIM + d] - ref)
        if err > max_err_comb_nores:
            max_err_comb_nores = err
assert max_err_comb_nores < 1e-5, f"combine(null) max_err={max_err_comb_nores}"
print(f"  [PASS] decode_moe_combine_f32(null) max_abs_err={max_err_comb_nores:.3e}")

print("ALL 12 DECODE OPENCL KERNELS PASSED CPU-OPENCL NUMERICAL VERIFICATION.")
