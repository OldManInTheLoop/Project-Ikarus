#!/usr/bin/env python3
"""Offline CPU-OpenCL numerical verification of all 6 Routed-MoE IQ kernels
(`decode_iq_experts.cl`) against exact GGML FP64 dequantization (`ggml-quants.c`).
Zero B70 GPU load: strictly selects CL_DEVICE_TYPE_CPU."""
import ctypes
import random
import re
import struct
import sys
from pathlib import Path

CL_DEVICE_TYPE_CPU = 1 << 1
CL_MEM_READ_ONLY = 1 << 2
CL_MEM_READ_WRITE = 1 << 0
CL_MEM_COPY_HOST_PTR = 1 << 5
CL_TRUE = 1

lib = ctypes.CDLL("libOpenCL.so.1")
c_int = ctypes.c_int
c_uint = ctypes.c_uint
c_ulong = ctypes.c_ulong
c_size_t = ctypes.c_size_t
c_void_p = ctypes.c_void_p

def ck(err, msg=""):
    if err != 0:
        raise RuntimeError(f"OpenCL error {err}: {msg}")

num_plat = c_uint(0)
ck(lib.clGetPlatformIDs(0, None, ctypes.byref(num_plat)))
plats = (c_void_p * num_plat.value)()
ck(lib.clGetPlatformIDs(num_plat.value, plats, None))
cpu_dev = None
for p in plats:
    nd = c_uint(0)
    if lib.clGetDeviceIDs(c_void_p(p), CL_DEVICE_TYPE_CPU, 0, None, ctypes.byref(nd)) == 0 and nd.value > 0:
        devs = (c_void_p * nd.value)()
        ck(lib.clGetDeviceIDs(c_void_p(p), CL_DEVICE_TYPE_CPU, nd.value, devs, None))
        cpu_dev = c_void_p(devs[0])
        break
assert cpu_dev is not None, "No CPU OpenCL device"

err = c_int(0)
lib.clCreateContext.restype = c_void_p
ctx = c_void_p(lib.clCreateContext(None, 1, ctypes.byref(cpu_dev), None, None, ctypes.byref(err)))
ck(err.value)
lib.clCreateCommandQueue.restype = c_void_p
queue = c_void_p(lib.clCreateCommandQueue(ctx, cpu_dev, 0, ctypes.byref(err)))
ck(err.value)

root = Path(__file__).resolve().parent.parent
src_bytes = (root / "kernels/decode_iq_experts.cl").read_bytes()
src_ptr = ctypes.c_char_p(src_bytes)
src_len = c_size_t(len(src_bytes))
lib.clCreateProgramWithSource.restype = c_void_p
prog = c_void_p(lib.clCreateProgramWithSource(ctx, 1, ctypes.byref(src_ptr), ctypes.byref(src_len), ctypes.byref(err)))
ck(err.value)
rc = lib.clBuildProgram(prog, 1, ctypes.byref(cpu_dev), b"-cl-std=CL3.0 -cl-mad-enable", None, None)
if rc != 0:
    sz = c_size_t(0)
    lib.clGetProgramBuildInfo(prog, cpu_dev, 0x1183, 0, None, ctypes.byref(sz))
    buf = ctypes.create_string_buffer(sz.value)
    lib.clGetProgramBuildInfo(prog, cpu_dev, 0x1183, sz.value, buf, None)
    print(buf.value.decode("utf-8", "replace"), file=sys.stderr)
    ck(rc, "clBuildProgram")

lib.clCreateBuffer.restype = c_void_p
lib.clCreateKernel.restype = c_void_p

def mk_buf(data_bytes):
    e = c_int(0)
    b = c_void_p(lib.clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, c_size_t(len(data_bytes)), ctypes.c_char_p(data_bytes), ctypes.byref(e)))
    ck(e.value)
    return b

def mk_out(nbytes):
    e = c_int(0)
    b = c_void_p(lib.clCreateBuffer(ctx, CL_MEM_READ_WRITE, c_size_t(nbytes), None, ctypes.byref(e)))
    ck(e.value)
    return b

def read_f32(buf, count):
    arr = (ctypes.c_float * count)()
    ck(lib.clEnqueueReadBuffer(queue, buf, CL_TRUE, c_size_t(0), c_size_t(count * 4), arr, 0, None, None))
    return list(arr)

def run_kernel(name, args, gsize, lsize):
    e = c_int(0)
    k = c_void_p(lib.clCreateKernel(prog, name.encode(), ctypes.byref(e)))
    ck(e.value, name)
    for i, a in enumerate(args):
        ck(lib.clSetKernelArg(k, i, c_size_t(ctypes.sizeof(a)), ctypes.byref(a)), f"{name}[{i}]")
    g = (c_size_t * len(gsize))(*gsize)
    l = (c_size_t * len(lsize))(*lsize)
    ck(lib.clEnqueueNDRangeKernel(queue, k, len(gsize), None, g, l, 0, None, None), name)
    ck(lib.clFinish(queue))

# Parse canonical tables directly from src/iq_tables.rs to guarantee 1:1 parity
rs_src = (root / "src/iq_tables.rs").read_text()
def parse_rs_array(name):
    m = re.search(rf"pub const {name}:\s*\[[^;]+;\s*\d+\]\s*=\s*\[(.*?)\];", rs_src, re.S)
    assert m, f"missing {name}"
    return [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", m.group(1))]

ksigns = parse_rs_array("KSIGNS_IQ2XS")
iq2xxs = parse_rs_array("IQ2XXS_GRID")
iq2xs  = parse_rs_array("IQ2XS_GRID")
iq2s   = parse_rs_array("IQ2S_GRID")
iq3xxs = parse_rs_array("IQ3XXS_GRID")
iq3s   = parse_rs_array("IQ3S_GRID")
iq1s   = parse_rs_array("IQ1S_GRID")

blob = bytearray(ksigns)
for arr, fmt in [(iq2xxs, "<Q"), (iq2xs, "<Q"), (iq2s, "<Q"), (iq3xxs, "<I"), (iq3s, "<I"), (iq1s, "<Q")]:
    for v in arr:
        blob += struct.pack(fmt, v)
assert len(blob) == 33_920
buf_tables = mk_buf(bytes(blob))

def f16_to_f32(u16):
    return struct.unpack("<e", struct.pack("<H", u16))[0]

def f32_to_f16(v):
    return struct.unpack("<H", struct.pack("<e", v))[0]

def deq_iq2_xxs(bp):
    d = f16_to_f32(struct.unpack_from("<H", bp, 0)[0])
    out = []
    for ib32 in range(8):
        a0, a1 = struct.unpack_from("<II", bp, 2 + ib32 * 8)
        db = d * (0.5 + (a1 >> 28)) * 0.25
        for l in range(4):
            g64 = iq2xxs[(a0 >> (8 * l)) & 0xFF]
            sg = ksigns[(a1 >> (7 * l)) & 127]
            for j in range(8):
                gv = (g64 >> (8 * j)) & 0xFF
                out.append(db * gv * (-1.0 if (sg & (1 << j)) else 1.0))
    return out

def deq_iq2_xs(bp):
    d = f16_to_f32(struct.unpack_from("<H", bp, 0)[0])
    out = []
    for ib32 in range(8):
        sc = bp[66 + ib32]
        dbs = [d * (0.5 + (sc & 0xF)) * 0.25, d * (0.5 + (sc >> 4)) * 0.25]
        for l in range(4):
            q16 = struct.unpack_from("<H", bp, 2 + (ib32 * 4 + l) * 2)[0]
            g64 = iq2xs[q16 & 511]
            sg = ksigns[q16 >> 9]
            for j in range(8):
                gv = (g64 >> (8 * j)) & 0xFF
                out.append(dbs[l // 2] * gv * (-1.0 if (sg & (1 << j)) else 1.0))
    return out

def deq_iq2_s(bp):
    d = f16_to_f32(struct.unpack_from("<H", bp, 0)[0])
    out = []
    for ib32 in range(8):
        sc = bp[74 + ib32]
        dbs = [d * (0.5 + (sc & 0xF)) * 0.25, d * (0.5 + (sc >> 4)) * 0.25]
        qh = bp[66 + ib32]
        for l in range(4):
            g = ib32 * 4 + l
            idx = bp[2 + g] | ((qh << (8 - 2 * l)) & 0x300)
            g64 = iq2s[idx]
            sg = bp[34 + g]
            for j in range(8):
                gv = (g64 >> (8 * j)) & 0xFF
                out.append(dbs[l // 2] * gv * (-1.0 if (sg & (1 << j)) else 1.0))
    return out

def deq_iq3_xxs(bp):
    d = f16_to_f32(struct.unpack_from("<H", bp, 0)[0])
    out = []
    for ib32 in range(8):
        aux32 = struct.unpack_from("<I", bp, 66 + ib32 * 4)[0]
        db = d * (0.5 + (aux32 >> 28)) * 0.5
        for l in range(4):
            g = ib32 * 4 + l
            sg = ksigns[(aux32 >> (7 * l)) & 127]
            g1 = iq3xxs[bp[2 + 2 * g]]
            g2 = iq3xxs[bp[2 + 2 * g + 1]]
            for j in range(4):
                out.append(db * ((g1 >> (8 * j)) & 0xFF) * (-1.0 if (sg & (1 << j)) else 1.0))
            for j in range(4):
                out.append(db * ((g2 >> (8 * j)) & 0xFF) * (-1.0 if (sg & (1 << (j + 4))) else 1.0))
    return out

def deq_iq3_s(bp):
    d = f16_to_f32(struct.unpack_from("<H", bp, 0)[0])
    out = []
    for ib32 in range(8):
        sc_b = bp[106 + (ib32 // 2)]
        sc_nib = (sc_b & 0xF) if (ib32 % 2 == 0) else (sc_b >> 4)
        db = d * (1 + 2 * sc_nib)
        qh = bp[66 + ib32]
        for l in range(4):
            g = ib32 * 4 + l
            g1 = iq3s[bp[2 + 2 * g] | ((qh << (8 - 2 * l)) & 256)]
            g2 = iq3s[bp[2 + 2 * g + 1] | ((qh << (7 - 2 * l)) & 256)]
            sg = bp[74 + g]
            for j in range(4):
                out.append(db * ((g1 >> (8 * j)) & 0xFF) * (-1.0 if (sg & (1 << j)) else 1.0))
            for j in range(4):
                out.append(db * ((g2 >> (8 * j)) & 0xFF) * (-1.0 if (sg & (1 << (j + 4))) else 1.0))
    return out

def deq_iq1_m(bp):
    sc = struct.unpack_from("<4H", bp, 48)
    d_bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000)
    d = f16_to_f32(d_bits)
    out = []
    for ib in range(8):
        sc_w = sc[ib // 2]
        dl1 = d * (2 * ((sc_w >> (6 * (ib % 2) + 0)) & 0x7) + 1)
        dl2 = d * (2 * ((sc_w >> (6 * (ib % 2) + 3)) & 0x7) + 1)
        qh0, qh1 = bp[32 + 2 * ib], bp[32 + 2 * ib + 1]
        idxs = [
            bp[4 * ib + 0] | ((qh0 << 8) & 0x700),
            bp[4 * ib + 1] | ((qh0 << 4) & 0x700),
            bp[4 * ib + 2] | ((qh1 << 8) & 0x700),
            bp[4 * ib + 3] | ((qh1 << 4) & 0x700),
        ]
        deltas = [
            -0.125 if (qh0 & 0x08) else 0.125,
            -0.125 if (qh0 & 0x80) else 0.125,
            -0.125 if (qh1 & 0x08) else 0.125,
            -0.125 if (qh1 & 0x80) else 0.125,
        ]
        for l in range(4):
            dl = dl1 if l < 2 else dl2
            g64 = iq1s[idxs[l]]
            for j in range(8):
                b = (g64 >> (8 * j)) & 0xFF
                s8 = b - 256 if b >= 128 else b
                out.append(dl * (s8 + deltas[l]))
    return out

rng = random.Random(20261218)
N_EXPERTS = 12
N_OUT = 16
K_DIM = 512  # 2 superblocks
N_BLK = K_DIM // 256
ROWS = 2
SPLIT_K = 2

top_ids = [[0, 3, 5, 7, 1, 9, 11, 2], [10, 4, 8, 6, 11, 0, 2, 5]]
top_ids_flat = [x for row in top_ids for x in row]
buf_top_ids = mk_buf(struct.pack(f"<{len(top_ids_flat)}I", *top_ids_flat))

act_shared = [rng.uniform(-0.5, 0.5) for _ in range(ROWS * K_DIM)]
act_per_exp = [rng.uniform(-0.5, 0.5) for _ in range(ROWS * 8 * K_DIM)]
buf_act_shared = mk_buf(struct.pack(f"<{len(act_shared)}f", *act_shared))
buf_act_per_exp = mk_buf(struct.pack(f"<{len(act_per_exp)}f", *act_per_exp))

SPECS = [
    ("decode_moe_iq2_xxs_gemv", 66, deq_iq2_xxs, True),
    ("decode_moe_iq2_xs_gemv",  74, deq_iq2_xs,  True),
    ("decode_moe_iq2_s_gemv",   82, deq_iq2_s,   True),
    ("decode_moe_iq3_xxs_gemv", 98, deq_iq3_xxs, True),
    ("decode_moe_iq3_s_gemv",  110, deq_iq3_s,   True),
    ("decode_moe_iq1_m_gemv",   56, deq_iq1_m,   False),
]

for kname, blk_bytes, deq_fn, has_d_header in SPECS:
    # Build random valid GGUF blocks for N_EXPERTS * N_OUT * N_BLK
    raw = bytearray()
    deq_mat = []  # [expert][n_out][K_DIM]
    for e in range(N_EXPERTS):
        e_rows = []
        for n in range(N_OUT):
            row_vals = []
            for _ in range(N_BLK):
                blk = bytearray(rng.getrandbits(8) for _ in range(blk_bytes))
                if has_d_header:
                    struct.pack_into("<H", blk, 0, f32_to_f16(rng.uniform(0.01, 0.08)))
                else:
                    # IQ1_M: pack a small finite f16 d into the top 4 bits of sc[0..3]
                    dh = f32_to_f16(rng.uniform(0.01, 0.08))
                    sc = list(struct.unpack_from("<4H", blk, 48))
                    sc[0] = (sc[0] & 0x0FFF) | ((dh & 0x000F) << 12)
                    sc[1] = (sc[1] & 0x0FFF) | ((dh & 0x00F0) << 8)
                    sc[2] = (sc[2] & 0x0FFF) | ((dh & 0x0F00) << 4)
                    sc[3] = (sc[3] & 0x0FFF) | (dh & 0xF000)
                    struct.pack_into("<4H", blk, 48, *sc)
                raw += blk
                row_vals.extend(deq_fn(blk))
            e_rows.append(row_vals)
        deq_mat.append(e_rows)

    exp_stride = N_OUT * N_BLK * blk_bytes
    buf_w = mk_buf(bytes(raw))
    buf_out = mk_out(SPLIT_K * ROWS * 8 * N_OUT * 4)

    for act_mode, buf_act, act_arr in [(0, buf_act_shared, act_shared), (1, buf_act_per_exp, act_per_exp)]:
        run_kernel(
            kname,
            [
                buf_w, buf_act, buf_top_ids, buf_tables, buf_out,
                c_ulong(exp_stride), c_uint(N_OUT), c_uint(K_DIM),
                c_uint(ROWS), c_uint(SPLIT_K), c_uint(act_mode),
            ],
            (16 * N_OUT, 8, SPLIT_K),
            (16, 1, 1),
        )
        got = read_f32(buf_out, SPLIT_K * ROWS * 8 * N_OUT)
        max_err = 0.0
        max_rel = 0.0
        for r in range(ROWS):
            for slot in range(8):
                eid = top_ids[r][slot]
                a_off = (r * 8 + slot) * K_DIM if act_mode else r * K_DIM
                a_vec = act_arr[a_off : a_off + K_DIM]
                for n in range(N_OUT):
                    w_vec = deq_mat[eid][n]
                    ref = sum(w_vec[i] * a_vec[i] for i in range(K_DIM))
                    gpu_sum = sum(got[((sp * ROWS + r) * 8 + slot) * N_OUT + n] for sp in range(SPLIT_K))
                    err = abs(gpu_sum - ref)
                    rel = err / max(abs(ref), 1.0)
                    if err > max_err:
                        max_err = err
                    if rel > max_rel:
                        max_rel = rel
        assert max_rel < 2e-5 and max_err < 2e-4, f"{kname} act_mode={act_mode} max_err={max_err} max_rel={max_rel}"
    print(f"  [PASS] {kname:<24} (act_mode 0 & 1, split_k=2) max_abs_err={max_err:.3e} max_rel_err={max_rel:.3e}")

print("ALL 6 ROUTED-MoE IQ OPENCL KERNELS PASSED CPU-OPENCL NUMERICAL VERIFICATION.")
