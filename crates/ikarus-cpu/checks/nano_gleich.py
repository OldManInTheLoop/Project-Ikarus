#!/usr/bin/env python3
"""Liefern CPU-Worker und Kartenkernel von Nano dieselben Bits? Kernel über OpenCL auf der CPU, keine Karte. Aufruf: nano_gleich.py DATEI
DATEI aus `nano_nullen.py`. Vorher `cargo build --release -p ikarus-cpu --example nano_gleich`.
`mad` rechnet auf der Karte mit einer Rundung, die CPU-Laufzeit entscheidet selbst: hier deshalb fma. Summe der Spuren: siehe HALVES in nano.cl.
Der Maschinencode für bmg-g31 muss dazu passen, das prüft diese Datei nicht."""
import os, sys, subprocess, tempfile
from pathlib import Path
here = Path(__file__).resolve().parent; root = here.parents[2]; sys.path.insert(0, str(here.parents[1] / 'ikarus-decode/checks')); sys.dont_write_bytecode = True
import numpy as np, nano_cpu as N
K, F, B = 768, 4096, 4096 * 408
exe = Path(os.environ.get('CARGO_TARGET_DIR', root / 'target')) / 'release/examples/nano_gleich'
def by_columns(w):
    q, ex = w[:K * F // 2].reshape(K, F // 2), w[K * F // 2:].reshape(K, F // 32); v = np.stack([q & 15, q >> 4], 2).reshape(K, F)
    v = v.T.reshape(F, 12, 2, 32); c = (v[:, :, 0] | v[:, :, 1] << 4).reshape(F // 32, 32 * 384); return np.concatenate([ex.T, c], 1).ravel()
raw = np.fromfile(sys.argv[1], np.uint8); at, ex = 0, []
while at < len(raw):
    n = int(raw[at:at + 4].view(np.uint32)[0]); at += 4; ex.append((raw[at:at + B], raw[at + B:at + 2 * B], raw[at + 2 * B:at + 2 * B + n * K * 4].view(np.float32).reshape(n, K))); at += 2 * B + n * K * 4
with tempfile.TemporaryDirectory() as d: subprocess.run([exe, sys.argv[1], f'{d}/o'], check=True); cpu = np.fromfile(f'{d}/o', np.float32)
c = N.Cl(False, opts=b' -Dmad=fma -DHALVES'); none = 0xffffffff; at = 0; same = np.zeros(3, int); size = np.zeros(3, int); far = np.zeros(3)
for u, d, x in ex:
    n = len(x); pu, pd, pc = [c.buf(z, np.uint8) for z in (u, d, by_columns(d))]; bx = c.buf(x); big = c.buf(n * 10 * F * 4); m = c.buf(n * F * 4); y, z = c.buf(n * K * 4), c.buf(n * K * 4)
    for t in range(n): N.mx(c, 'nano_gemv_mx', pu, [0], [[t * 10, none, none, none]], bx, big, F, K, 0); c.put(m, c.read(big, F, at=t * 10 * F * 4), at=t * F * 4)
    for t in range(n): N.mx(c, 'nano_gemv_mx', pd, [0], [[t, none, none, none]], m, y, K, F, 1)
    a, w = np.zeros(16, np.uint64), np.zeros(16, np.uint32); w[:n] = range(n); c('nano_down_columns', n * 6 * 512, 512, pc, a, w, m, z, (32 * 128 * 4,))
    for i, (b, k) in enumerate(((m, n * F), (y, n * K), (z, n * K))):
        g, h = c.read(b, k), cpu[at:at + k]; at += k; same[i] += (g.view(np.uint32) == h.view(np.uint32)).sum(); size[i] += k; far[i] = max(far[i], np.abs(g - h).max() / np.abs(g).max())
    c.free(pu, pd, pc, bx, big, m, y, z)
assert at == len(cpu)
for name, s, k, f in zip(('up mit Aktivierung', 'down zeilenweise', 'down spaltenweise'), same, size, far): print(f'{name:20} {s} von {k} Werten bitgleich, größter Abstand {f:.1e}')
print('BESTANDEN' if (same == size).all() else 'FEHLER'); sys.exit(int((same != size).any()))
