#!/usr/bin/env python3
"""CPU-Kern der Experten von Nano (src/nano.rs) mit echten Gewichten gegen den Kartenkernel nano_gemv_mx, der über OpenCL auf der CPU
läuft, und gegen FP64. Braucht keine Karte. Aufruf: nano.py [Token]. Vorher `cargo build --release -p ikarus-cpu --example nano_file`."""
import os, sys, subprocess, tempfile, importlib.util
from pathlib import Path
here = Path(__file__).resolve().parent; root = here.parents[2]
import numpy as np
s = importlib.util.spec_from_file_location('nano_decode', here.parents[1] / 'ikarus-decode/checks/nano_cpu.py'); N = importlib.util.module_from_spec(s); s.loader.exec_module(N)
exe = Path(os.environ.get('CARGO_TARGET_DIR', root / 'target')) / 'release/examples/nano_file'
T = int(sys.argv[1]) if len(sys.argv) > 1 else 6; K, F = 768, 4096; size = K * F // 32 * 17
g = N.R.Gguf(N.GGUF); moe = [b for b in range(200) if f'blk.{b}.ffn_up_exps.weight' in g.t]
pick = [(b, e) for b, e in zip([moe[0], moe[len(moe) // 3], moe[len(moe) // 2], moe[-1]], (0, 77, 300, 511))]
rng = np.random.default_rng(5); x = rng.standard_normal((T, K)).astype(np.float32); x[rng.random(x.shape) < .002] *= 20
tk, tf = N.turn(np.arange(K)), N.turn(np.arange(F)); xt = np.empty_like(x); xt[:, tk] = x
raw = [[g.roh(f'blk.{b}.ffn_{n}_exps.weight', e * size, size) for n in ('up', 'down')] for b, e in pick]
w = np.concatenate([np.concatenate([N.split_mx(u, F, K), N.split_mx(d, K, F)]) for u, d in raw])
with tempfile.TemporaryDirectory() as d:
    p = [f'{d}/{n}' for n in 'wxo']; w.tofile(p[0]); xt.tofile(p[1]); subprocess.run([exe, *p], check=True); out = np.fromfile(p[2], np.float32).reshape(len(pick), T * (F + K))
V = np.array([0, .5, 1, 1.5, 2, 3, 4, 6]); V = np.concatenate([V, -V])
def full(r, n, k):
    b = np.asarray(r).reshape(-1, 17); q = b[:, 1:]; return (V[np.concatenate([q & 15, q >> 4], 1)] * 2. ** (b[:, :1].astype(int) - 127)).reshape(n, k)
c = N.Cl(False); pool, bx = c.buf(w, np.uint8), c.buf(xt); bad = 0
err = lambda a, b: np.sqrt(((a - b) ** 2).sum() / (b ** 2).sum())
print('Schicht Experte  up bitgleich     up: Karte    CPU     ganzer Experte: Karte    CPU    CPU gegen Karte')
for i, (b, e) in enumerate(pick):
    at = 2 * i * size; card = np.empty((T, F), np.float32); cd = np.empty((T, K), np.float32); y, m, o = c.buf(10 * T * F * 4), c.buf(10 * T * F * 4), c.buf(10 * T * K * 4)
    for t in range(T):   # Platz Zeile * top + Rang; für up ohne Aktivierung rechnet der Kernel mit down = 1, dann ist who der Platz selbst
        N.mx(c, 'nano_gemv_mx', pool, [at], [[t] + [0xffffffff] * 3], bx, y, F, K, 1); card[t] = c.read(y, F, at=t * F * 4)
        who = [[t * 10] + [0xffffffff] * 3]; N.mx(c, 'nano_gemv_mx', pool, [at], who, bx, m, F, K, 0); N.mx(c, 'nano_gemv_mx', pool, [at + size], who, m, o, K, F, 1); cd[t] = c.read(o, K, at=t * 10 * K * 4)
    r = x.astype(np.float64) @ full(raw[i][0], F, K).T; z = (16 * np.tanh(np.maximum(r, 0) / 16)) ** 2 @ full(raw[i][1], K, F).T
    u, v = out[i, :T * F].reshape(T, F), out[i, T * F:].reshape(T, K); same = (u.view(np.uint32) == card.view(np.uint32)).sum(); ok = err(v, z) < 1e-6 and err(u, r) < 1e-6 and err(v, cd) < 1e-6; bad += not ok
    print(f'{b:7} {e:7}  {same:6}/{u.size}    {err(card, r):.1e}  {err(u, r):.1e}                   {err(cd, z):.1e}  {err(v, z):.1e}   {err(v, cd):.1e}', '' if ok else 'FEHLER'); c.free(y, m, o)
print('BESTANDEN' if not bad else 'FEHLER'); sys.exit(int(bad > 0))
