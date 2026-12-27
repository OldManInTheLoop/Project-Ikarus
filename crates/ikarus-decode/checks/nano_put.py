#!/usr/bin/env python3
"""nano_put über OpenCL auf der CPU: Ergebnisse landen genau an ihren Stellen, alles andere bleibt."""
import sys, importlib.util
from pathlib import Path
import numpy as np
s = importlib.util.spec_from_file_location('nano_decode', Path(__file__).parent / 'nano_cpu.py'); N = importlib.util.module_from_spec(s); s.loader.exec_module(N)
c = N.Cl(False); rng = np.random.default_rng(3); D = 768
for n in (1, 7, 80):
    y = rng.standard_normal((80, D)).astype(np.float32); x = rng.standard_normal((n, D)).astype(np.float32); at = rng.permutation(80)[:n].astype(np.uint32)
    b = c.buf(y); c('nano_put', (D // 16 * 16, n), (16, 1), c.buf(x), c.buf(at, np.uint32), b, D); want = y.copy(); want[at] = x
    assert (c.read(b, 80 * D).reshape(80, D) == want).all(), n
print('nano_put BESTANDEN')
