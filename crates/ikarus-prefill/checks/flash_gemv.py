#!/usr/bin/env python3
"""Rechenweg von kernels/esimd_experts.cpp in numpy gegen gguf-py, an echten Experten von Flash-Next.

Je zwei Blöcke in einem Zugriff ab einer durch 4 teilbaren Adresse, Vorzeichen als 32-Bit-Maske je 32 Gewichte (die
Tabelle ksigns ist 7 Bit plus Parität), eine Skala je 16 Gewichte. Aufruf: flash_gemv.py GGUF... (STRATA_GGUF_PY gesetzt)
"""
import os, sys, numpy as np
sys.path.insert(0, os.environ['STRATA_GGUF_PY'])
import gguf
from gguf.quants import dequantize, _type_traits
NB = dict(IQ2_XXS=66, IQ2_XS=74, IQ2_S=82, IQ3_XXS=98, IQ3_S=110)
def grid(name):
    c = _type_traits[getattr(gguf.GGMLQuantizationType, name)]; c.init_grid(); return c.grid.reshape(c.grid_shape)
def par(s): return s | ((np.bitwise_count(s) & 1).astype(np.uint32) << 7)
u32 = lambda b: np.frombuffer(b.tobytes(), '<u4')
def iq(name, b, G):
    b32 = b.astype(np.uint32); d = np.frombuffer(b[:2].tobytes(), np.float16)[0].astype(np.float32); l = np.arange(32) % 4; i = np.arange(32) // 4
    if name in ('IQ2_XXS', 'IQ3_XXS'):
        if name == 'IQ2_XXS': w = u32(b[2:66]); idx = b32[2:66].reshape(8, 8)[:, :4].ravel(); aux = w[1::2]; f = .25
        else: idx = b32[2:66]; aux = u32(b[66:98]); f = .5
        s = par((aux[i] >> (7 * l).astype(np.uint32)) & 127); sc = np.repeat(d * (.5 + (aux >> 28)) * f, 2)
    elif name == 'IQ2_XS':
        q = np.frombuffer(b[2:66].tobytes(), '<u2').astype(np.uint32); idx = q & 511; s = par(q >> 9)
        sc = d * (.5 + np.stack([b32[66:] & 15, b32[66:] >> 4], 1).ravel()) * .25
    elif name == 'IQ2_S':
        idx = b32[2:34] | ((b32[66:74][i] >> (2 * l).astype(np.uint32)) & 3) << 8; s = b32[34:66]
        sc = d * (.5 + np.stack([b32[74:] & 15, b32[74:] >> 4], 1).ravel()) * .25
    else:
        j = np.arange(64); idx = b32[2:66] | ((b32[66:74][j // 8] >> (j % 8).astype(np.uint32)) & 1) << 8; s = b32[74:106]
        sc = np.repeat(d * (1 + 2 * np.stack([b32[106:] & 15, b32[106:] >> 4], 1).ravel()), 2)
    m = u32(s.astype(np.uint8)); v = G[idx].reshape(8, 32)
    bits = (m[:, None] >> np.arange(32, dtype=np.uint32)) & 1
    return (np.where(bits == 1, -v, v) * np.repeat(sc, 16).reshape(8, 32)).astype(np.float32).ravel()
NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
def small(name, b):
    d = np.frombuffer(b[:2].tobytes(), np.float16)[0].astype(np.float32); c = b[2:]
    if name == 'IQ4_NL': return NL[np.concatenate([c & 15, c >> 4])] * d
    v = np.empty(64, np.float32)
    for j in range(4): v[j::4] = (((c >> (2 * j)) & 3).astype(np.int8) - 1)
    return v * d
def reference(raw, t):
    if t.tensor_type.name != 'Q2_0': return dequantize(raw[None], t.tensor_type).ravel()
    # gguf-py kennt Q2_0 nicht: ikarus_decode::reference::dequant_q2_0_block, Wert für Wert.
    return np.array([(((int(b[2 + i // 4]) >> (2 * (i % 4))) & 3) - 1) * float(np.frombuffer(b[:2].tobytes(), np.float16)[0])
                     for b in raw.reshape(-1, 18) for i in range(64)], np.float32)
rng, seen, bad = np.random.default_rng(1), {}, 0
for p in sys.argv[1:]:
    for t in gguf.GGUFReader(p).tensors:
        n = t.tensor_type.name
        if '_exps' not in t.name or seen.get(n, 0) >= 2: continue
        seen[n] = seen.get(n, 0) + 1
        W = np.asarray(t.data); e = W[rng.integers(512)]
        for r in rng.integers(e.shape[0], size=40):
            raw = e[r]; want = reference(raw, t)
            if n in NB:
                # Paarweise wie im Kernel: 256 Bytes ab 2·NB·p, Blöcke an festen Versätzen 0 und NB.
                pad, got = np.concatenate([raw, np.zeros(64, np.uint8)]), []
                for q in range(len(raw) // NB[n] // 2):
                    o = 2 * NB[n] * q; assert o % 4 == 0; c = pad[o:o + 256]
                    for k in (0, NB[n]): got.append(iq(n, c[k:k + NB[n]], grid(n)))
                got = np.concatenate(got)
            else: assert len(raw) % 4 == 0; got = np.concatenate([small(n, b) for b in raw.reshape(-1, 18)])
            bad += int((np.abs(got - want) > 1e-6 * np.abs(want).max()).any())
print('Typen', seen, 'Zeilen mit Abweichung', bad); sys.exit(bool(bad) or len(seen) < 7)
