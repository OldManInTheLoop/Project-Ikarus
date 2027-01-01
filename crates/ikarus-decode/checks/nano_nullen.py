#!/usr/bin/env python3
"""nano_down_columns gegen nano_gemv_mx und FP64, über OpenCL auf der CPU, keine Karte. Aufruf: nano_nullen.py DATEI [EXPERTEN [SPALTEN]]
SPALTEN: Ausgabe von `ikarus-cpu/examples/nano_nullen.rs`, damit rechnet der Kernel mit der Ablage aus `by_columns` in Rust.
DATEI aus `ikarus-cpu/checks/nano_nullen.py`: echte Gewichte und Eingaben. Dazu volle, leere und einzeln belegte Zwischenwerte."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.dont_write_bytecode = True
import nano_cpu as N
K, F, B = 768, 4096, 4096 * 408
def by_columns(w):
    q, ex = w[:K * F // 2].reshape(K, F // 2), w[K * F // 2:].reshape(K, F // 32); v = np.stack([q & 15, q >> 4], 2).reshape(K, F)
    v = v.T.reshape(F, 12, 2, 32); c = (v[:, :, 0] | v[:, :, 1] << 4).reshape(F // 32, 32 * 384)
    return np.concatenate([ex.T, c], 1).ravel()
V = np.array([0, .5, 1, 1.5, 2, 3, 4, 6]); V = np.concatenate([V, -V])
def full(w): q = w[:K * F // 2]; return V[np.stack([q & 15, q >> 4], 1)].reshape(K, F) * np.repeat(2. ** (w[K * F // 2:].reshape(K, F // 32).astype(int) - 127), 32, 1)
raw = np.fromfile(sys.argv[1], np.uint8); most = int(sys.argv[2]) if len(sys.argv) > 2 else 24; at, ex = 0, []
while at < len(raw):
    n = int(raw[at:at + 4].view(np.uint32)[0]); at += 4; ex.append((raw[at:at + B], raw[at + B:at + 2 * B], raw[at + 2 * B:at + 2 * B + n * K * 4].view(np.float32).reshape(n, K))); at += 2 * B + n * K * 4
if len(sys.argv) > 3:
    rust = np.fromfile(sys.argv[3], np.uint8).reshape(-1, B); assert len(rust) == len(ex) and all((by_columns(d) == r).all() for (_, d, _), r in zip(ex, rust)); print('Ablage aus Rust gleich:', len(ex), 'Experten')
ex = ex[::max(1, len(ex) // most)][:most]; c = N.Cl(False, opts=b" -DNANO_BENCH"); tf = N.turn(np.arange(F)); rng = np.random.default_rng(3); worst = [0] + [0] * 7; used = []; bits = 0
err = lambda a, b: np.sqrt(((a - b) ** 2).sum() / max((b ** 2).sum(), 1e-300))
kernels = {'nano_down_columns': (1, 32), 'columns_1_32_0': (1, 32), 'columns_1_16_1': (1, 16), 'columns_2_32_1': (2, 32), 'columns_2_16_1': (2, 16), 'columns_2_16_0': (2, 16), 'columns_3_16_1': (3, 16)}
def columns(name, pool, at, who, x, y):
    U, G = kernels[name]
    for i in range(0, len(at), 16):
        a, w = np.zeros(16, np.uint64), np.zeros(16, np.uint32); n = len(at[i:i + 16]); a[:n] = at[i:i + 16]; w[:n] = who[i:i + 16]; c(name, n * (6 // U) * G * 16, G * 16, pool, a, w, x, y, (G * U * 128 * 4,))
for u, d, x in ex:
    n = len(x); W = full(d); pu, pd, pc = [c.buf(z, np.uint8) for z in (u, d, by_columns(d))]; m = c.buf((n + 3) * F * 4); bx = c.buf(x)
    none = 0xffffffff; assert n <= 10
    for t in range(n): N.mx(c, 'nano_gemv_mx', pu, [0], [[t * 10, none, none, none]], bx, big := c.buf(n * 10 * F * 4), F, K, 0); c.put(m, c.read(big, F, at=t * 10 * F * 4), at=t * F * 4); c.free(big)
    c.put(m, (rng.random(F) * 9).astype(np.float32), at=n * F * 4); one = np.zeros(F, np.float32); one[rng.integers(F)] = 3; c.put(m, one, at=(n + 1) * F * 4)
    mid = c.read(m, (n + 3) * F).reshape(-1, F); used += list((mid[:n] != 0).mean(1)); want = mid[:, tf].astype(np.float64) @ W.T; T = n + 3
    a = c.buf(np.full(T * K, 7, np.float32))
    for t in range(T): N.mx(c, 'nano_gemv_mx', pd, [0], [[t, none, none, none]], m, a, K, F, 1)
    a = c.read(a, T * K).reshape(T, K); worst[0] = max(worst[0], *(err(a[t], want[t]) for t in range(T)))
    for i, name in enumerate(kernels, 1):
        b, b1 = [c.buf(np.full(T * K, 7, np.float32)) for _ in range(2)]
        for t in range(T): columns(name, pc, [0], [t], m, b1)
        columns(name, pc, [0] * T, list(range(T))[::-1], m, b); rb, r1 = [c.read(z, T * K).reshape(T, K) for z in (b, b1)]; c.free(b, b1)
        bits += (rb.view(np.uint32) != r1.view(np.uint32)).sum(); worst[i] = max(worst[i], *(err(rb[t], want[t]) for t in range(T))); assert (rb[-1] == 0).all()
    c.free(pu, pd, pc, m, bx)
print(f'{len(ex)} Experten, {len(used)} echte Paare, belegt {100 * np.mean(used):.1f} %. Größter Fehler gegen FP64: zeilenweise {worst[0]:.1e}, spaltenweise', *(f'{n} {w:.1e}' for n, w in zip(kernels, worst[1:])), f'. Allein gegen zusammen: {bits} Werte verschieden')
ok = max(worst[1:]) < 1e-6 and not bits; print('BESTANDEN' if ok else 'FEHLER'); sys.exit(not ok)
