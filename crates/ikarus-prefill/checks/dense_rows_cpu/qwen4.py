#!/usr/bin/env python3
"""Zeilenkernel von Flash Next an den Formen von Qwen4, ohne Karte.

Echte Gewichte aus dem GGUF, Zufallseingaben. Vergleicht je Form:
  neu   kernels/esimd_dense.hpp auf der CPU (qwen4.cpp), 1 bis 8 Zeilen, jede gegen den Einzellauf
  heute crates/ikarus-decode/kernels/decode_ops.cl über OpenCL auf der CPU, wie proj.rs sie im Decode aufruft
  Bezug GGUF-Gewichte nach gguf-py, gerechnet in FP64
Aufruf: python qwen4.py GGUF [Ausgabezeilen je Matrix]. Braucht numpy, gguf, g++ ab 14 und einen OpenCL-Treiber für die CPU."""
import ctypes as C, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from gguf import GGUFReader, quants

here = Path(__file__).resolve().parent
N = int(sys.argv[2]) if len(sys.argv) > 2 else 256
FORMS = [  # Tensorart, Form in row_dense.rs, Kern im Decode heute
    ('output.weight', 'Q6_K', 'wave', 'planar'), ('ssm_out', 'Q6_K', 'fine', 'planar'), ('attn_output', 'Q6_K', 'fine', 'planar'),
    ('attn_qkv_gate', 'Q5_K', 'wave', 'decode_q5_k_gemv_p2'), ('attn_q', 'Q5_K', 'wave', 'decode_q5_k_gemv_p2'), ('ssm_out', 'Q5_K', 'fine', 'decode_q5_k_gemv_p2'),
    ('attn_qkv_gate', 'IQ4_XS', 'wave', 'decode_iq4_xs_gemv_p2'), ('attn_q', 'IQ4_XS', 'wave', 'decode_iq4_xs_gemv_p2'), ('ssm_out', 'IQ4_XS', 'fine', 'decode_iq4_xs_gemv_p2'),
    ('attn_qkv_gate', 'Q4_K', 'wave', 'decode_q4_k_gemv_p2'), ('ssm_out', 'Q4_K', 'fine', 'decode_q4_k_gemv_p2'), ('eh_proj', 'Q4_K', 'fine', 'decode_q4_k_gemv_p2'),
    ('ple_key', 'BF16', 'four', 'decode_bf16_gemv'), ('attn_k', 'BF16', 'fine', 'decode_bf16_gemv'),
]

class Cl:
    def __init__(s):
        L = s.L = C.CDLL('libOpenCL.so.1'); n = C.c_uint(); L.clGetPlatformIDs(0, None, C.byref(n)); ps = (C.c_void_p * n.value)(); L.clGetPlatformIDs(n, ps, None)
        s.d = None
        for p in ps:
            d = C.c_void_p(); m = C.c_uint()
            if L.clGetDeviceIDs(C.c_void_p(p), C.c_uint64(2), 1, C.byref(d), C.byref(m)) == 0 and m.value: s.d = d; break   # 2 = nur CPU
        assert s.d, 'kein OpenCL für die CPU'
        for f in ('clCreateContext', 'clCreateCommandQueue', 'clCreateProgramWithSource', 'clCreateBuffer', 'clCreateKernel'): getattr(L, f).restype = C.c_void_p
        e = C.c_int(); s.c = C.c_void_p(L.clCreateContext(None, 1, C.byref(s.d), None, None, C.byref(e))); s.q = C.c_void_p(L.clCreateCommandQueue(s.c, s.d, C.c_uint64(0), C.byref(e)))
        src = (here / '../../../ikarus-decode/kernels/decode_ops.cl').read_bytes(); sp, sl = C.c_char_p(src), C.c_size_t(len(src))
        s.p = C.c_void_p(L.clCreateProgramWithSource(s.c, 1, C.byref(sp), C.byref(sl), C.byref(e)))
        assert L.clBuildProgram(s.p, 1, C.byref(s.d), b'-cl-std=CL3.0 -cl-mad-enable', None, None) == 0, 'Bau'
    def buf(s, a):
        e = C.c_int(); b = C.c_void_p(s.L.clCreateBuffer(s.c, C.c_uint64(1 | 32), C.c_size_t(a.nbytes), a.ctypes.data_as(C.c_void_p), C.byref(e))); assert e.value == 0; return b
    def run(s, name, groups, *args):
        e = C.c_int(); k = C.c_void_p(s.L.clCreateKernel(s.p, name.encode(), C.byref(e))); assert e.value == 0, name
        for i, a in enumerate(args):
            a = a if isinstance(a, C.c_void_p) else C.c_uint(a); assert s.L.clSetKernelArg(k, i, C.c_size_t(C.sizeof(a)), C.byref(a)) == 0, (name, i)
        g, l = (C.c_size_t * 3)(groups * 16, 8, 1), (C.c_size_t * 3)(16, 8, 1)
        assert s.L.clEnqueueNDRangeKernel(s.q, k, 3, None, g, l, 0, None, None) == 0, name
        assert s.L.clFinish(s.q) == 0
    def read(s, b, shape):
        o = np.empty(shape, np.float32); assert s.L.clEnqueueReadBuffer(s.q, b, 1, C.c_size_t(0), C.c_size_t(o.nbytes), o.ctypes.data_as(C.c_void_p), 0, None, None) == 0; return o

def heute(cl, kern, raw, x, n, k):
    pad = np.concatenate([raw.reshape(-1).view(np.uint8), np.zeros(256, np.uint8)]); w, xb = cl.buf(pad), cl.buf(x); o = cl.buf(np.zeros((8, n), np.float32))
    if kern == 'planar':
        p = cl.buf(np.zeros_like(pad)); cl.run('decode_q6_k_to_planar', n // 8, w, p, n, k); cl.run('decode_q6_k_planar_gemv', n // 8, p, xb, o, n, k, 8)
    else: cl.run(kern, n // 8, w, xb, o, n, k, 8, 1)
    return cl.read(o, (8, n))

tensors = GGUFReader(sys.argv[1]).tensors
cl = Cl(); rng = np.random.default_rng(5); bad = 0
with tempfile.TemporaryDirectory() as t:
    subprocess.run(['g++', '-std=c++23', '-O2', '-w', '-ffp-contract=off', '-I.', '-I../../kernels', 'qwen4.cpp', '-o', f'{t}/a', '-lpthread'], cwd=here, check=True)
    def case(i):
        part, ty, form, kern = FORMS[i]
        e = next((e for e in tensors if e.tensor_type.name == ty and (e.name == part or f'.{part}.' in e.name)), None)
        if e is None: return None
        k, full = int(e.shape[0]), int(e.shape[1]); n = min(N, full) & ~7
        raw = np.array(e.data[:n]); x = np.random.default_rng(i).standard_normal((8, k)).astype(np.float32); x[:, ::97] *= 20
        raw.tofile(f'{t}/w{i}'); x.tofile(f'{t}/x{i}')
        diff = int(subprocess.run([f'{t}/a', ty, form, str(n), str(k), f'{t}/w{i}', f'{t}/x{i}', f'{t}/o{i}'], check=True, capture_output=True, text=True).stdout)
        w = quants.dequantize(raw, e.tensor_type).astype(np.float64)
        return ty, form, kern, k, n, full, e.name, raw, x, diff, np.fromfile(f'{t}/o{i}', np.float32).reshape(8, n), x.astype(np.float64) @ w.T
    with ThreadPoolExecutor(3) as pool: res = list(pool.map(case, range(len(FORMS))))
    print(f"{'Format':7} {'Eingaben':>8} {'Ausgaben':>8}  {'Matrix':34} {'Zeilen ungleich':>15} {'Fehler neu':>11} {'Fehler heute':>12} {'neu = heute':>12}")
    for f, r in zip(FORMS, res):
        if r is None: print(f[1], f[0], 'nicht im GGUF'); continue
        ty, form, kern, k, n, full, name, raw, x, diff, new, ref = r
        old = heute(cl, kern, raw, x, n, k); norm = np.sqrt((ref ** 2).mean())
        en, eo = (np.sqrt(((y - ref) ** 2).mean()) / norm for y in (new, old))
        bad += diff > 0 or en > 1e-6
        print(f'{ty:7} {k:8} {full:8}  {name:34} {diff:15} {en:11.1e} {eo:12.1e} {(new.view(np.uint32) == old.view(np.uint32)).mean():11.0%}')
print('FEHLER' if bad else 'bestanden'); sys.exit(int(bad > 0))
