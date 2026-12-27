#!/usr/bin/env python3
"""ik_put über OpenCL auf der CPU: Ergebnisse landen genau an ihren Stellen, alles andere bleibt. Mit dem ganzen glue.cl von Flash Next."""
import os, sys, importlib.util
from pathlib import Path
import numpy as np
here = Path(__file__).resolve().parent
os.environ['NANO_CL'] = str(here.parent / 'kernels/glue.cl')
s = importlib.util.spec_from_file_location('cl', here.parents[1] / 'ikarus-decode/checks/nano_cpu.py'); N = importlib.util.module_from_spec(s)
want_icd = os.environ.get('OCL_ICD_VENDORS'); s.loader.exec_module(N)
if want_icd: os.environ['OCL_ICD_VENDORS'] = want_icd
c = N.Cl(False, opts=b' -DFLASH_NEXT'); rng = np.random.default_rng(3); D = 2560
for n in (1, 5, 40, 110):
    y = rng.standard_normal((110, D)).astype(np.float32); x = rng.standard_normal((n, D)).astype(np.float32); at = rng.permutation(110)[:n].astype(np.uint32)
    b = c.buf(y); c('ik_put', (D // 16 * 16, n), (16, 1), c.buf(x), c.buf(at, np.uint32), b, D); want = y.copy(); want[at] = x
    assert (c.read(b, 110 * D).reshape(110, D) == want).all(), n
print('ik_put BESTANDEN')
