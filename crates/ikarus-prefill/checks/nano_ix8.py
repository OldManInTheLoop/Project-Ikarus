#!/usr/bin/env python3
"""Mistral 5 Nano: Indexschlüssel in INT8 (-DIX_I8) auf der CPU-Laufzeit gegen numpy. Keine GPU.
Ablage und Scores von Prefill und Decode, über Kachelgrenzen und Sonderfälle. Aufruf: nano_ix8.py"""
import os, sys, tempfile
from pathlib import Path
C = Path(__file__).resolve().parents[2]; t = tempfile.NamedTemporaryFile('w', suffix='.cl'); t.write('#define IX_I8\n' + (C / 'ikarus-decode/kernels/nano.cl').read_text()); t.flush(); os.environ['NANO_CL'] = t.name
import importlib.util
_s = importlib.util.spec_from_file_location('pre', Path(__file__).with_name('nano_cpu.py')); P = importlib.util.module_from_spec(_s); _s.loader.exec_module(P)
import numpy as np
N, up, H = P.N, P.up, np.float16
def pack(ik):
    'Schlüssel [n][128] im Speicherformat, dazu die Werte, die wieder herauskommen'
    d = (np.abs(ik).max(1) / np.float32(127)).astype(H); d[d == 0] = 1; q = np.clip(np.rint(ik / d.astype(np.float32)[:, None]), -127, 127).astype(np.int8); m = up(len(ik), 16)
    Q, D = np.zeros((m, 128), np.int8), np.zeros(m, H); Q[:len(ik)], D[:len(ik)] = q, d
    return np.concatenate([Q.reshape(-1, 16, 128).transpose(0, 2, 1).reshape(-1, 2048).view(np.uint8), D.reshape(-1, 16).view(np.uint8), np.zeros((m // 16, 32), np.uint8)], 1).ravel(), q * d.astype(np.float32)[:, None]
s = P.Pre('i4', 64, 5120); k = s.c; rng = np.random.default_rng(7)
# Ablage: Prefill und Decode legen dieselben Bytes ab, auch mitten in einer Kachel, und lassen Nachbarn in Ruhe
M, at = 61, 5; pr = rng.normal(size=(M, 4752)).astype(np.float32); w, b = rng.normal(size=128).astype(np.float32), rng.normal(size=128).astype(np.float32); w[0] = 40; k.put(s.pr, pr); size = up(at + M, 16) // 16 * 2112
one, many, u, v = k.buf(np.full(size, 9), np.uint8), k.buf(np.full(size, 9), np.uint8), k.buf(512), k.buf(512); W, B = k.buf(w), k.buf(b)
k('pre_ix_key', (16, M), (16, 1), s.pr, W, B, many, 1e-6, at, 4752, 4096); keys = []
for r in range(M): k.put(u, pr[r, 4608:4736]); k('nano_layernorm', 256, 256, u, W, B, v, 128, 1e-6); keys.append(k.read(v, 128)); k('nano_ix_put', 128, 64, v, one, at + r)
a, c = k.read(one, size, np.uint8).reshape(-1, 2112), k.read(many, size, np.uint8).reshape(-1, 2112); want = pack(np.concatenate([np.zeros((at, 128), np.float32), np.array(keys)]))[0].reshape(-1, 2112)
def rows(x): return np.concatenate([x[:, :2048].reshape(-1, 128, 16).transpose(0, 2, 1).reshape(-1, 128), x[:, 2048:2080].reshape(-1, 2)], 1)
A, D, E = rows(a), rows(c), rows(want); assert (A[at:at + M] == E[at:at + M]).all() and (A[:at] == 9).all() and (A[at + M:] == 9).all() and (D[:at] == 9).all() and (D[at + M:] == 9).all()
diff = np.abs(A.view(np.int8)[at:at + M, :128].astype(int) - D.view(np.int8)[at:at + M, :128]).max(); assert diff <= 1; print(f'Ablage: Decode bitgleich zur Referenz, Prefill höchstens {diff} Stufe daneben (andere Summenfolge der Norm), Nachbarn unberührt')
# Scores beider Wege gegen FP64, mit Nullschlüssel, winzigem und großem Schlüssel
n = 5100; ik = rng.normal(size=(n, 128)).astype(np.float32); ik[3] = 0; ik[4] *= 1e-4; ik[5] *= 300; raw, back = pack(ik); ib = k.buf(raw, np.uint8)
for pos, M in ((0, 40), (2030, 40), (5061, 39)):
    pr = rng.normal(size=(M, 4752)).astype(np.float32); q = rng.normal(size=(M, 512)).astype(np.float32); k.put(s.pr, pr); k.put(s.q, q); s.pack(s.q, s.sa, 4 * M, 128); m = up(pos + M, 16)
    k('pre_ix_score', (m, up(M, 8) // 8), (16, 1), s.sa, ib, s.pr, s.score, M, pos, s.rows); sc = k.read(s.score, M * s.rows).reshape(M, s.rows); hb = k.buf(pr[:, 4736:4740]); qb = k.buf(q); ds = k.buf(4 * 5120 * 4); e = [0, 0]
    for r in range(M):
        z = pos + r + 1; score = lambda v: (np.maximum(np.einsum('hd,ud->hu', v.reshape(4, 128).astype(np.float64), back[:z]), 0) * pr[r, 4736:4740, None]).sum(0); ref, r16 = score(q[r]), score(q[r].astype(H)); assert np.isneginf(sc[r, z:m]).all(); e[0] = max(e[0], abs(sc[r, :z] - r16).max() / abs(r16).max())   # der Prefill rundet die Anfrage auf FP16
        if r < 4:
            if r == 0: k('nano_ix_score', m, 16, qb, ib, hb, ds, 5120, 4, 4); dd = k.read(ds, 4 * 5120).reshape(4, 5120)
            e[1] = max(e[1], abs(dd[r, :z] - ref).max() / abs(ref).max())
    assert e[0] < 5e-6 and e[1] < 1e-6; print(f'Scores ab Position {pos}: Prefill {e[0]:.1e}, Decode {e[1]:.1e}')
