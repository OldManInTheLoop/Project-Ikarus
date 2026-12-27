#!/usr/bin/env python3
"""Mistral 5 Nano: rechnet kernels/nano.cl auf der CPU-Laufzeit von Intel gegen die numpy-Referenz. Keine GPU.
OCL_ICD_VENDORS wird auf die CPU-Laufzeit gesetzt, eine Karte ist für dieses Programm nicht sichtbar.
Aufruf: python3 nano_cpu.py [--half | --i4] [--kunst | --kette | --mtp | --lang DATEI | --schicht N[,M] [--zeilen T]]
  (ohne)     jede Schicht einzeln, Eingang aus der Referenz
  --kette    ganzes Modell nur mit den Kernen, Vergleich mit golden_france.json
  --mtp      MTP-Block
  --lang DATEI  Attention der Schicht 3 über 2048 Zeilen, echter Text
  --kunst    Randfälle ohne Modelldatei
NANO_GGUF und NANO_REF überschreiben die Pfade."""
import os, sys
os.environ['OCL_ICD_VENDORS'] = '/etc/OpenCL/vendors/intel64.icd'
import ctypes as c, json, time, numpy as np
from pathlib import Path
R_DIR = os.environ.get('NANO_REF', '/path/to/nano-ref')
GGUF = os.environ.get('NANO_GGUF', '/path/to/models/mistral-5-nano/Mistral-5-Nano-95B-A7B-MXFP4-Q8_0-00001-of-00002.gguf')
sys.path.insert(0, R_DIR); sys.dont_write_bytecode = True
import nemochonk_ref as R

L = c.CDLL('libOpenCL.so.1'); P, U, SZ, I = c.c_void_p, c.c_uint, c.c_size_t, c.c_int
for n in ('clCreateContext', 'clCreateCommandQueueWithProperties', 'clCreateProgramWithSource', 'clCreateBuffer', 'clCreateKernel'): getattr(L, n).restype = P
def ck(e, w=''):
    if e: raise RuntimeError(f'OpenCL {e} {w}')
class Cl:
    def __init__(s, half, more='', opts=b''):
        p, d, e = P(), P(), I(); n = U(); ck(L.clGetPlatformIDs(1, c.byref(p), c.byref(n))); assert n.value == 1, 'mehr als eine Plattform sichtbar'
        ck(L.clGetDeviceIDs(p, c.c_ulong(2), 1, c.byref(d), None)); t = c.c_ulong(); ck(L.clGetDeviceInfo(d, 0x1000, SZ(8), c.byref(t), None)); assert t.value == 2, 'kein CPU-Gerät'
        s.x = P(L.clCreateContext(None, 1, c.byref(d), None, None, c.byref(e))); ck(e.value); s.q = P(L.clCreateCommandQueueWithProperties(s.x, d, None, c.byref(e))); ck(e.value)
        src = Path(os.environ.get('NANO_CL', Path(__file__).parent.parent / 'kernels/nano.cl')).read_bytes() + more.encode(); a = c.c_char_p(src); g = P(L.clCreateProgramWithSource(s.x, 1, c.byref(a), c.byref(SZ(len(src))), c.byref(e))); ck(e.value)
        if L.clBuildProgram(g, 1, c.byref(d), b'-cl-std=CL3.0 -cl-mad-enable' + {0: b'', 1: b' -DKV_HALF', 'i4': b' -DKV_I4'}[half] + opts, None, None):
            b = c.create_string_buffer(1 << 16); L.clGetProgramBuildInfo(g, d, 0x1183, SZ(1 << 16), b, None); raise SystemExit(b.value.decode())
        s.g = g; s.k = {}
    def buf(s, a, dtype=np.float32):
        """Array oder Größe in Byte (dann genullt)."""
        a = np.zeros((a + 3) // 4, np.uint32) if isinstance(a, int) else np.ascontiguousarray(a, dtype); e = I()
        b = P(L.clCreateBuffer(s.x, c.c_ulong(1 | 32), SZ(a.nbytes), P(a.ctypes.data), c.byref(e))); ck(e.value, 'buffer'); return b
    def read(s, b, n, dtype=np.float32, at=0):
        o = np.empty(n, dtype); ck(L.clEnqueueReadBuffer(s.q, b, 1, SZ(at), SZ(o.nbytes), P(o.ctypes.data), 0, None, None)); return o
    def put(s, b, a, dtype=np.float32, at=0):
        a = np.ascontiguousarray(a, dtype); ck(L.clEnqueueWriteBuffer(s.q, b, 1, SZ(at), SZ(a.nbytes), P(a.ctypes.data), 0, None, None))
    def free(s, *bs):
        for b in bs: L.clReleaseMemObject(b)
    def __call__(s, name, g, l, *args):
        g, l = [z if isinstance(z, tuple) else (z,) for z in (g, l)]; dims = lambda z: (SZ * len(z))(*z)
        if name not in s.k: e = I(); s.k[name] = P(L.clCreateKernel(s.g, name.encode(), c.byref(e))); ck(e.value, name)
        k = s.k[name]
        for i, a in enumerate(args):
            if isinstance(a, P): ck(L.clSetKernelArg(k, i, SZ(8), c.byref(a)), name)
            elif isinstance(a, tuple): ck(L.clSetKernelArg(k, i, SZ(a[0]), None), name)
            elif isinstance(a, np.ndarray): a = np.ascontiguousarray(a); ck(L.clSetKernelArg(k, i, SZ(a.nbytes), P(a.ctypes.data)), f'{name} {i}')
            else: v = c.c_float(a) if isinstance(a, float) else U(a); ck(L.clSetKernelArg(k, i, SZ(4), c.byref(v)), f'{name} {i}')
        ck(L.clEnqueueNDRangeKernel(s.q, k, len(g), None, dims(g), dims(l), 0, None, None), name)

def mx(k, name, pool, at, who, x, y, N, K, down):
    """Experten wie die Engine: höchstens acht je Aufruf, at [E] und who [E][4] als Argument."""
    at, who = np.asarray(at, np.uint64), np.asarray(who, np.uint32)
    for i in range(0, len(at), 8):
        n = len(at[i:i + 8]); a = np.zeros(8, np.uint64); a[:n] = at[i:i + 8]; w = np.full(32, 0xffffffff, np.uint32); w[:n * 4] = who[i:i + 8].ravel()
        k(name, n * N // 4 * 16, 64, pool, a, w[:16], w[16:], x, y, N, K, n, 10, down)
up = lambda n, m: (n + m - 1) // m * m
turn = lambda n: n // 64 * 64 + n % 4 * 16 + n % 64 // 4
def b16(w):
    v = np.ascontiguousarray(w, np.float32).ravel().view(np.uint32); assert not (v & 0xffff).any(); return (v >> 16).astype(np.uint16)
def split_q8(raw, N, K):
    b = np.asarray(raw).reshape(-1, 34); return np.concatenate([b[:, 2:].ravel(), b[:, :2].ravel()])
def split_mx(raw, N, K):
    b = np.asarray(raw).reshape(-1, 17); q = b[:, 1:]; lo, hi = q & 15, q >> 4   # Datei: 16 Werte unten, 16 oben
    v = np.concatenate([lo, hi], 1); return np.concatenate([(v[:, ::2] | v[:, 1::2] << 4).ravel(), b[:, 0]])

def kv_bytes(rows, half): return up(rows, 16) // 16 * 2112 if half == 'i4' else rows * 256 * (2 if half else 4)
def kv_pack(x, half):
    """K oder V [n][256] im Speicherformat, dazu die Werte, die wieder herauskommen. 4 Bit nach IKV4G401, siehe codec.rs."""
    x = np.asarray(x, np.float32)
    if half != 'i4': y = x.astype(np.float16 if half else np.float32); return y, y.astype(np.float32)
    s = np.abs(x).max(1) / np.float32(7); s[s == 0] = 1; q = np.clip(np.rint(x / s[:, None]), -7, 7).astype(np.int8); n = up(len(x), 16); t = np.zeros((n // 16, 2112), np.uint8); u = np.zeros((n, 128), np.uint8); z = np.zeros(n, np.float32)
    u[:len(x)] = (q[:, ::2] & 15) | (q[:, 1::2] & 15) << 4; z[:len(x)] = s; t[:, :2048] = u.reshape(-1, 2048); t[:, 2048:] = z.reshape(-1, 16).view(np.uint8); return t, q * s[:, None]
def kv_get(raw, n, half):
    """Speicher zurück in Zeilen, bitgenau vergleichbar."""
    if half != 'i4': return raw.reshape(-1, 256 * (2 if half else 4))[:n]
    t = raw.reshape(-1, 2112); return np.concatenate([t[:, :2048].reshape(-1, 128), t[:, 2048:].reshape(-1, 4)], 1)[:n]
def kv_val(rows):
    """Zeilen aus kv_get im 4-Bit-Format als Stufen und Skalen."""
    return (((rows[:, :128, None] >> np.array([0, 4], np.uint8) & 15).astype(np.int8) ^ 8) - 8).reshape(len(rows), 256), rows[:, 128:].copy().view(np.float32)
FMT = lambda a: 'i4' if '--i4' in a else '--half' in a

class Net:
    def __init__(s, half=False, rows=64):
        s.c = Cl(half); s.half = half; s.t = {}; s.rows = rows; s.st = {}; s.g = None
        f = lambda n: s.c.buf(4 * n)
        s.x, s.xs, s.xb, s.y, s.z, s.a, s.b, s.pr, s.co, s.ids, s.gw, s.eh, s.eo = f(3072), f(3072), f(3072), f(3072), f(12288), f(4096), f(4096), f(16896), f(16896), f(up(rows, 1024) + 16), f(16), f(40960), f(7680)
        s.one = s.c.buf(np.ones(1)); s.sel = f(2048); s.sc = f(up(rows, 16)); s.score = f(16 * 2056)
    def open(s, path): s.g = R.Gguf(path); s.m = R.Model(s.g, {})
    def w(s, n):
        if n not in s.t:
            d, t, _ = s.g.t[n]; s.t[n] = s.c.buf(split_q8(s.g.roh(n), d[1], d[0]), np.uint8) if t == 8 else s.c.buf(b16(s.g.get(n)), np.uint16) if 'ffn_gate_inp' in n else s.c.buf(s.g.get(n).T.ravel() if n.endswith('mix.weight') else s.g.get(n).ravel())
        return s.t[n]
    def drop(s): s.c.free(*s.t.values()); s.t = {}
    def gemv(s, n, x, y, act=0):
        d, t, _ = s.g.t[n]; a = (s.w(n), x, y, d[1], d[0]); s.c('nano_gemv_q8' if t == 8 else 'nano_gemv_b16', up(d[1] // 2, 4) * 16 if t == 8 else d[1] * 64, 64, *a, *([act, d[1]] if t == 8 else [d[1]]))
    def rms(s, X, coef, w, out, S, D, eps=None): s.c('nano_rms', 256, 256, X, coef, w, out, S, D, float(s.m.eps if eps is None else eps), 0, D)
    def split(s, name, x, parts, y):
        """Drei Projektionen hintereinander in y."""
        at = 0
        for p in parts: s.gemv(f'{name}{p}.weight', x, s.z); n = s.g.t[f'{name}{p}.weight'][0][1]; ck(L.clEnqueueCopyBuffer(s.c.q, s.z, y, SZ(0), SZ(at), SZ(4 * n), 0, None, None)); at += 4 * n
    def state(s, b):
        if b not in s.st:
            f = lambda n, k=4: s.c.buf(n * k); r = up(s.rows, 16)
            s.st[b] = [s.c.buf(kv_bytes(r, s.half)), s.c.buf(kv_bytes(r, s.half)), f(r * 128, 2)] if s.m.kvh[b] else [f(8 * 16896), f(24 * 64 * 128)]
        return s.st[b]
    def dp(s, b, x, y, pos):
        B = f'blk.{b}.'; hist, S = s.state(b); k = s.c
        s.split(B + 'attn_', x, 'qkv', s.pr); s.gemv(B + 'ssm_alpha.weight', x, s.a); s.gemv(B + 'ssm_beta.weight', x, s.b)
        k('nano_dp_conv', 16896, 64, s.pr, s.w(B + 'ssm_conv1d.weight'), hist, s.co, pos); k('nano_dp_unit', 96 * 16, 64, s.co)
        k('nano_dp_step', 384 * 16, 64, S, s.co, s.a, s.w(B + 'ssm_dt.bias'), s.w(B + 'ssm_a.weight'), s.b, s.z, 0, 1, 1, 24, 72)
        s.gemv(B + 'attn_gate.weight', x, s.a); k('nano_dp_out', 24 * 16, 64, s.z, s.a, s.w(B + 'ssm_norm.weight'), s.b, float(s.m.eps), 1536); s.gemv(B + 'attn_output.weight', s.b, y)
    def attn(s, b, x, y, pos, top=2048):
        B = f'blk.{b}.'; ks, vs, ix = s.state(b); k = s.c; I_ = B + 'indexer.'
        s.gemv(B + 'attn_k.weight', x, s.a); s.gemv(B + 'attn_v.weight', x, s.b); k('nano_kv_put', 32, 16, s.a, s.b, ks, vs, pos)
        s.gemv(I_ + 'attn_k.weight', x, s.a); k('nano_layernorm', 256, 256, s.a, s.w(I_ + 'k_norm.weight'), s.w(I_ + 'k_norm.bias'), s.b, 128, float(s.m.leps)); k('nano_ix_put', 128, 64, s.b, ix, pos)
        n = pos + 1
        if n > top:
            k('nano_layernorm', 256, 256, x, s.w(I_ + 'q_norm.weight'), s.w(I_ + 'q_norm.bias'), s.z, 3072, float(s.m.leps)); s.gemv(I_ + 'attn_q_b.weight', s.z, s.a); s.gemv(I_ + 'proj.weight', x, s.b)
            k('nano_ix_score', up(n, 16), 16, s.a, ix, s.b, s.sc, 0, 1, 4)
        k('nano_ix_top', 1024, 1024, s.sc, s.sel, n, top, 0, (4096,)); n = min(n, top)
        s.gemv(B + 'attn_q.weight', x, s.a); k('nano_q_turn', 4096, 64, s.a, s.b, 4096)
        k('nano_attn_score', up(n, 8) // 8 * 16, 16, s.b, ks, s.sel, s.score, n, top); k('nano_attn_out', 16384, 1024, s.score, vs, s.sel, s.a, n, top, (64 * 272 * 4,)); s.gemv(B + 'attn_output.weight', s.a, y)
    def dense(s, b, x, y): s.gemv(f'blk.{b}.ffn_up.weight', x, s.z, 1); s.gemv(f'blk.{b}.ffn_down.weight', s.z, y)
    def moe(s, b, x, xs, y):
        B = f'blk.{b}.'; k = s.c; top = 10
        s.gemv(B + 'ffn_gate_inp.weight', xs, s.a); k('nano_route', 16, 16, s.a, s.w(B + 'exp_probs_b.bias'), s.ids, s.gw, top, float(s.m.sc), 512); s.gemv(B + 'ffn_latent_down.weight', xs, s.b, 2)
        ids = k.read(s.ids, top, np.uint32); s.picked = ids; pool, at = [], []
        # Prüfstand: die gewählten Experten liegen hintereinander im Pool, mit Absicht in umgekehrter Folge.
        size = 768 * 4096 // 32 * 17
        for e in ids[::-1]:
            for n in ('up', 'down'): d = s.g.t[f'{B}ffn_{n}_exps.weight'][0]; pool.append(split_mx(s.g.roh(f'{B}ffn_{n}_exps.weight', int(e) * size, size), d[1], d[0]))
        pool = k.buf(np.concatenate(pool), np.uint8); au = [2 * (top - 1 - i) * size for i in range(top)]; ad = [a + size for a in au]; who = [[i] + [0xffffffff] * 3 for i in range(top)]
        mx(k, 'nano_gemv_mx', pool, au, who, s.b, s.eh, 4096, 768, 0); mx(k, 'nano_gemv_mx', pool, ad, who, s.eh, s.eo, 768, 4096, 1)
        s.rms(s.eo, s.gw, s.w(B + 'ffn_routed_norm.weight'), s.a, top, 768); s.gemv(B + 'ffn_latent_up.weight', s.a, y); s.gemv(B + 'ffn_up_shexp.weight', x, s.z, 1); s.gemv(B + 'ffn_down_shexp.weight', s.z, s.b); k('nano_add', 3072, 64, y, s.b)
        k.free(pool)
    def trunk(s, X, pos, layers=None):
        g = s.g
        for b in layers or range(s.m.n - s.m.mtp):
            B = f'blk.{b}.'
            if B + 'hc_moe_read.weight' in g: s.rms(X, s.w(B + 'hc_moe_read.weight'), s.w(B + 'ffn_pre_exp_norm.weight'), s.xs, 3, 3072)
            for site in ('attn', 'ffn'):
                H = f'{B}hc_{site}_'
                if H + 'read.weight' not in g: continue
                s.rms(X, s.w(H + 'read.weight'), s.w(f'{B}{site}_norm.weight'), s.x, 3, 3072)
                if site == 'attn': (s.attn if s.m.kvh[b] else s.dp)(b, s.x, s.y, pos)
                elif s.m.ef[b]: s.moe(b, s.x, s.xs, s.y)
                else: s.dense(b, s.x, s.y)
                mix = g.get(H + 'mix.weight'); assert (mix == np.diag(np.diag(mix))).all()
                if H + 'd' not in s.t: s.t[H + 'd'] = s.c.buf(np.diag(mix))
                s.c('nano_hc_write', 3072, 64, X, s.t[H + 'd'], s.w(H + 'write.weight'), s.y, 3, 3072)

rel = lambda a, b: float(np.linalg.norm(a.astype(np.float64) - b) / max(np.linalg.norm(b.astype(np.float64)), 1e-30))
IDS = lambda: json.load(open(R_DIR + '/golden_france.json'))['ids']
def layers(n, only, T):
    """Jede Rechnung mit den Eingängen der Referenz, Zeile für Zeile, also mit Zustand über alle Zeilen."""
    s = n; g = s.g; m = s.m; rng = np.random.default_rng(1); ids = (IDS() + list(rng.integers(1000, 262144, 64)))[:T]; worst = {}
    d, t, _ = g.t['token_embd.weight']; rb = d[0] // 32 * 34; X = np.repeat(np.stack([R.deq(g.roh('token_embd.weight', i * rb, rb), t) for i in ids])[None], 3, 0)
    def run(kind, b, want, f, *xs):
        got = []
        for r in range(T):
            for buf, v in zip((s.x, s.xs), xs): s.c.put(buf, v[r])
            f(r); got.append(s.c.read(s.y, 3072))
        e = max(rel(a, w) for a, w in zip(got, want)); worst[kind] = max(worst.get(kind, (0, 0)), (e, b)); assert np.isfinite(got).all(); return e
    for b in range(m.n - m.mtp):
        B = f'blk.{b}.'; go = only is None or b in only; line = [f'{b:2d}']
        rd = lambda k: np.tensordot(g.get(B + k), X, 1)
        sh = R.rms(rd('hc_moe_read.weight'), g.get(B + 'ffn_pre_exp_norm.weight'), m.eps) if B + 'hc_moe_read.weight' in g else None
        for site in ('attn', 'ffn'):
            if B + f'hc_{site}_read.weight' not in g: continue
            x = R.rms(rd(f'hc_{site}_read.weight'), g.get(B + f'{site}_norm.weight'), m.eps); kind = ('Attention' if m.kvh[b] else 'DeltaProduct') if site == 'attn' else 'MoE' if m.ef[b] else 'Dense'
            y = m.attn(b, x) if kind == 'Attention' else m.gdp(b, x) if kind == 'DeltaProduct' else m.moe(b, x, sh) if kind == 'MoE' else m.act(x @ m.w(b, 'ffn_up.weight').T) @ m.w(b, 'ffn_down.weight').T
            if go:
                f = {'Attention': lambda r: s.attn(b, s.x, s.y, r), 'DeltaProduct': lambda r: s.dp(b, s.x, s.y, r), 'MoE': lambda r: s.moe(b, s.x, s.xs, s.y), 'Dense': lambda r: s.dense(b, s.x, s.y)}[kind]
                line.append(f'{kind} {run(kind, b, y, f, x, *([sh] if kind == "MoE" else [])):.1e}')
            X = np.einsum('sd,sth->dth', g.get(B + f'hc_{site}_mix.weight'), X) + g.get(B + f'hc_{site}_write.weight')[:, None, None] * y[None]
        if go: print('  '.join(line), flush=True)
        s.drop()
    print(f'{T} Zeilen, größter relativer Fehler (Schicht):', {k: (f'{e:.2e}', b) for k, (e, b) in worst.items()}); assert max(e for e, _ in worst.values()) < 1e-5
def chain(s):
    g = s.g; gold = json.load(open(R_DIR + '/golden_france.json')); d, t, _ = g.t['token_embd.weight']; rb = d[0] // 32 * 34; X = s.c.buf(4 * 3 * 3072); lo = s.c.buf(4 * 262144); worst = 0; t0 = time.time()
    for pos, i in enumerate(gold['ids']):
        s.c.put(X, np.tile(R.deq(g.roh('token_embd.weight', i * rb, rb), t), 3)); s.trunk(X, pos)
        s.rms(X, s.w('hc_head_read.weight'), s.w('output_norm.weight'), s.x, 3, 3072); s.gemv('output.weight', s.x, lo); v = s.c.read(lo, 262144); o = np.argsort(-v, kind='stable')[:5]; want = gold['top5'][pos]
        e = max(abs(v[j] - x) for j, x in want); worst = max(worst, e); ok = [int(j) for j in o] == [j for j, _ in want]
        print(f'Zeile {pos}: Rangfolge der ersten fünf {"gleich" if ok else "ANDERS " + str(o)}, größter Logit-Unterschied {e:.5f}, Norm rel. {abs(np.linalg.norm(s.c.read(s.x, 3072)) / gold["h_norm"][pos] - 1):.1e}  {time.time() - t0:.0f}s', flush=True); assert ok
    tk = g.kv['tokenizer.ggml.tokens']; print('Fortsetzung:', tk[int(o[0])].decode(), round(float(v[o[0]]), 3)); return worst
def mtp(s):
    """MTP-Block (ein Strom, einfache Residuen) mit denselben Kernen gegen mtp_step der Referenz."""
    g, m, k = s.g, s.m, s.c; ids = IDS(); d, t, _ = g.t['token_embd.weight']; rb = d[0] // 32 * 34; T = len(ids) - 1; b = m.n - 1; B = f'blk.{b}.'
    _, _, hn = m.trunk(ids[:-1]); e = np.stack([R.deq(g.roh('token_embd.weight', i * rb, rb), t) for i in ids[1:]]); want = m.mtp_step(hn, e); worst = same = 0
    f = lambda n: k.buf(4 * n); two, X, u, v, lo = f(6144), f(3072), f(3072), f(3072), f(262144); one = k.buf(np.ones(1))
    for r in range(T):
        for i, (z, n) in enumerate(((e[r], 'enorm'), (hn[r], 'hnorm'))): k.put(u, z); s.rms(u, one, s.w(B + f'nextn.{n}.weight'), v, 1, 3072); k.put(two, k.read(v, 3072), at=i * 12288)
        s.gemv(B + 'nextn.eh_proj.weight', two, X); s.rms(X, one, s.w(B + 'ffn_pre_exp_norm.weight'), s.xs, 1, 3072)
        s.rms(X, one, s.w(B + 'attn_norm.weight'), s.x, 1, 3072); s.attn(b, s.x, s.y, r); k('nano_add', 3072, 64, X, s.y)
        s.rms(X, one, s.w(B + 'ffn_norm.weight'), s.x, 1, 3072); s.moe(b, s.x, s.xs, s.y); k('nano_add', 3072, 64, X, s.y)
        s.rms(X, one, s.w(B + 'nextn.shared_head_norm.weight'), s.x, 1, 3072); s.gemv('output.weight', s.x, lo); q = k.read(lo, 262144); worst = max(worst, rel(q, want[r])); same += q.argmax() == want[r].argmax()
    assert s.half == 'i4' or (same == T and worst < (5e-3 if s.half else 1e-5))   # 4 Bit darf knappe Vorschläge kippen, den Text bestimmt das Hauptmodell
    print(f'MTP: {T} Zeilen, erster Platz {same} von {T} gleich, relativer Fehler {worst:.1e}')
def text_ids(g, path, T):
    """Die ersten T Token einer Textdatei (0: alle), längster Treffer im Vokabular."""
    ix = {t: i for i, t in enumerate(g.kv['tokenizer.ggml.tokens'])}; k = 0; be = {}
    for b in range(256):                                                     # GPT-2-Schreibweise der Bytes
        if 33 <= b < 127 or 161 <= b < 173 or b > 173: be[b] = chr(b)
        else: be[b] = chr(256 + k); k += 1
    t = ''.join(be[b] for b in open(path, 'rb').read(16 * T or -1)); o, i = [1], 0
    ctl = {x.decode(): i for i, x in enumerate(g.kv['tokenizer.ggml.tokens'][:40]) if x[:1] == b'['}
    while i < len(t) and (len(o) < T or not T):                              # Steuerzeichen der Chat-Vorlage zuerst, sie dürfen nicht zerfallen
        c = next((c for c in ctl if t.startswith(c, i)), None)
        if c: o.append(ctl[c]); i += len(c); continue
        n = min([len(t), i + 24] + [q for q in (t.find(c, i) for c in ctl) if q > 0]); j = next(j for j in range(n, i, -1) if t[i:j].encode() in ix); o.append(ix[t[i:j].encode()]); i = j
    assert len(o) == T or not T, 'Text zu kurz'; return o
def text_input(g, m, path, T):
    """Eingang der Attention in Schicht 3: Schichten 0 bis 2 der Referenz über den Text."""
    o = text_ids(g, path, T); d, ty, _ = g.t['token_embd.weight']; rb = d[0] // 32 * 34
    X = np.repeat(np.stack([R.deq(g.roh('token_embd.weight', i * rb, rb), ty) for i in o])[None], 3, 0)
    rd = lambda B, site: R.rms(np.tensordot(g.get(f'{B}hc_{site}_read.weight'), X, 1), g.get(f'{B}{site}_norm.weight'), m.eps)
    for b in range(3):
        for site in ('attn', 'ffn'):
            B = f'blk.{b}.'
            if B + f'hc_{site}_read.weight' not in g: continue
            x = rd(B, site); y = m.gdp(b, x) if site == 'attn' else m.act(x @ m.w(b, 'ffn_up.weight').T) @ m.w(b, 'ffn_down.weight').T
            X = np.einsum('sd,sth->dth', g.get(B + f'hc_{site}_mix.weight'), X) + g.get(B + f'hc_{site}_write.weight')[:, None, None] * y[None]
    return rd('blk.3.', 'attn')
def long(s, path, T=2300):
    """Auswahl des Indexers mit echten Gewichten."""
    m = s.m; x = text_input(s.g, m, path, T); m.v['ix16'] = True; want = m.attn(3, x); m.v['k'] = T; full = m.attn(3, x); e = []
    for r in range(T): s.c.put(s.x, x[r]); s.attn(3, s.x, s.y, r); e.append(rel(s.c.read(s.y, 3072), want[r]))
    f = np.median([rel(a, w) for a, w in zip(full[2048:], want[2048:])]); print(f'bis 2048 Zeilen {max(e[:2048]):.1e}, darüber {max(e[2048:]):.1e}; ohne Auswahl wären es im Median {f:.1e}'); assert max(e[:2048]) < 1e-5 < f and max(e) < 1e-3 and sum(z > 1e-5 for z in e) <= 3   # Referenz ebenfalls mit FP16-Schlüsseln, nur Fast-Gleichstände an Platz 2048 dürfen kippen
def head(k, rng, N=32768, K=256, least=256, most=384):
    """Kopf in zwei Stufen: Vorauswahl gegen numpy, Auswahl über die Schwelle, genaue Werte bitgleich zu nano_gemv_q8."""
    f = lambda n: k.buf(4 * n); blocks = N * K // 32; r8 = rng.integers(0, 256, (blocks, 34), np.uint8); r8[:, :2] = rng.normal(0, .01, blocks).astype('<f2').view(np.uint8).reshape(-1, 2)
    q = r8[:, 2:].view(np.int8).astype(int); w = ((np.minimum(q + 8, 127) >> 4) * 16 * r8[:, :2].copy().view('<f2').astype(np.float64)).reshape(N, K)
    b8, high = k.buf(split_q8(r8, N, K), np.uint8), k.buf(N * K // 2); k('nano_head_pack', (K // 2, N), (64, 1), b8, high, K); parts = N // 16384; picks = np.sort(rng.permutation(N)[:64]); pk = k.buf(picks, np.uint32)
    for T in range(1, 9):
        x = rng.normal(size=(T, K)).astype(np.float32); x[T // 2] *= T != 8; b, lo, full, ids, edge, out = k.buf(x), f(T * N), f(T * N), f(T * parts * most), f(T * parts), f(2 * T * parts * most)
        k('nano_head_high' + (f'_{T}' if T > 1 else ''), N // 2 * 16, 64, b8, high, b, lo, pk, N, K, N); y = k.read(lo, T * N).reshape(T, N); d = np.abs(y - x @ w.T).max() / np.abs(y).max(); assert d < 1e-6, (T, d)
        if T <= 4: k('nano_head_pick' + (f'_{T}' if T > 1 else ''), 512, 64, b8, high, b, full, pk, N, K, 64); assert (k.read(full, T * 64).reshape(T, 64) == y[:, picks]).all(), T
        k('nano_head_cut', (parts * 1024, T), (1024, 1), lo, ids, edge, N, least, most, (4096,)); i = k.read(ids, T * parts * most, np.uint32).reshape(T * parts, most); e = k.read(edge, T * parts)
        k('nano_head_exact', T * parts * most // 4 * 16, 64, b8, b, ids, out, N, K, parts * most); o = k.read(out, 2 * i.size, np.uint32).reshape(*i.shape, 2); assert (o[..., 0] == i).all()
        k('nano_gemv_q8' + (f'_{T}' if T > 1 else ''), N // 2 * 16, 64, b8, b, full, N, K, 0, N); z = k.read(full, T * N, np.uint32).reshape(T, N)
        for g in range(T * parts):
            t, s = divmod(g, parts); v = y[t, s * 16384:][:16384]; got = i[g][i[g] != 0xffffffff]; over = np.flatnonzero(v >= e[g]) + s * 16384
            assert len(got) == min(len(over), most) and len(np.unique(got)) == len(got) and np.isin(got, over).all() and len(got) >= least and (o[g, :len(got), 1] == z[t, got]).all(), (T, g, len(got), len(over))
        k.free(b, lo, full, ids, edge, out)
    k.free(b8, high); print('Kopf in zwei Stufen: Vorauswahl, Auswahl und genaue Werte stimmen, auch bei lauter gleichen Werten')
def art(half):
    """Randfälle, die kurze echte Texte nicht erreichen. Vergleich mit numpy in FP64 oder bitgenau."""
    k = Cl(half); rng = np.random.default_rng(7); f = lambda n: k.buf(4 * n); cases = 0
    for n in (1, 15, 2047, 2048, 2049, 5000, 32768, 262144, 1 << 20):       # Auswahl mit Gleichständen
        for v in (rng.normal(size=n), rng.integers(-3, 3, n), np.zeros(n), np.arange(n), -np.arange(n), np.where(rng.random(n) < .001, 1, 0)):
            v = v.astype(np.float32); a, o = k.buf(v), f(max(n, 2048)); k('nano_ix_top', 1024, 1024, a, o, n, 2048, 0, (4096,)); m = min(n, 2048)
            assert (k.read(o, m, np.uint32) == np.sort(np.argsort(-v, kind='stable')[:2048])).all(), n; k.free(a, o); cases += 1
    print(f'Auswahl der besten 2048: {cases} Fälle exakt')
    # Einheitsvektoren lesen jede Spalte der Matrix einzeln, bitgenau gegen die Dekodierung der Referenz
    N, K = 64, 256; blocks = N * K // 32
    raw = rng.integers(0, 256, (blocks, 17), np.uint8); raw[:, 0] = rng.integers(90, 150, blocks); w = R.deq(raw.ravel(), 39).reshape(N, K); assert len(np.unique(raw[:, 1:])) == 256
    r8 = rng.integers(0, 256, (blocks, 34), np.uint8); r8[:, :2] = rng.normal(0, .01, blocks).astype('<f2').view(np.uint8).reshape(-1, 2); w8 = R.deq(r8.ravel(), 8).reshape(N, K)
    # Eingänge der Expertenkerne liegen verschränkt
    tn = turn(np.arange(K))
    # zwei "Experten" an verschobener Stelle, down=1 liest je Experte eigene Eingänge und rechnet ohne Aktivierung
    pool = k.buf(np.concatenate([np.zeros(64, np.uint8), split_mx(raw, N, K), split_mx(raw[::-1], N, K)]), np.uint8); at = [64, 64 + raw.size]; b8 = k.buf(split_q8(r8, N, K), np.uint8); y = f(2 * N); who = [[0, *[0xffffffff] * 3], [1, *[0xffffffff] * 3]]; w2 = R.deq(raw[::-1].ravel(), 39).reshape(N, K)
    for i in range(K):
        x = np.zeros((2, K)); x[0, i] = 1; x[1, K - 1 - i] = 1; xt = np.zeros_like(x); xt[:, tn] = x; b, bt = k.buf(x), k.buf(xt); mx(k, 'nano_gemv_mx', pool, at, who, bt, y, N, K, 1); g = k.read(y, 2 * N)
        assert (g[:N] == w[:, i]).all() and (g[N:] == w2[:, K - 1 - i]).all()
        k('nano_gemv_q8', N // 2 * 16, 64, b8, b, y, N, K, 0, N); assert (k.read(y, N) == w8[:, i]).all(); k.free(b, bt)
    print('MXFP4 und Q8_0: jede Spalte bitgenau')
    # Mehrere Zeilen auf einmal: bitgleich zu einzelnen, für alle Breiten
    N, K = 128, 1024; blocks = N * K // 32; r8 = rng.integers(0, 256, (blocks, 34), np.uint8); r8[:, :2] = rng.normal(0, .01, blocks).astype('<f2').view(np.uint8).reshape(-1, 2); b8, wf = k.buf(split_q8(r8, N, K), np.uint8), k.buf(b16((rng.normal(size=N * K).astype(np.float32).view(np.uint32) & 0xffff0000).view(np.float32)), np.uint16)
    x = rng.normal(size=(8, K)).astype(np.float32); one = []
    for t in range(8):
        b, y, y2 = k.buf(x[t]), f(N), f(N); k('nano_gemv_q8', N // 2 * 16, 64, b8, b, y, N, K, 0, N); k('nano_gemv_b16', N * 64, 64, wf, b, y2, N, K, N); one.append([k.read(z, N, np.uint32) for z in (y, y2)])
    for T in range(2, 9):
        b, y, y2 = k.buf(x[:T]), f(T * N), f(T * N); k(f'nano_gemv_q8_{T}', up(N // 2, 4) * 16, 64, b8, b, y, N, K, 0, N); k(f'nano_gemv_b16_{T}', N * 64, 64, wf, b, y2, N, K, N); got = [k.read(y, T * N, np.uint32), k.read(y2, T * N, np.uint32)]
        for i, g in enumerate(got): assert (g == np.concatenate([o[i] for o in one[:T]])).all(), (T, i)
    head(k, rng)
    raw = rng.integers(0, 256, (8 * blocks, 17), np.uint8); raw[:, 0] = rng.integers(110, 130, 8 * blocks); size = blocks * 17; pool = k.buf(np.concatenate([split_mx(e, N, K) for e in raw.reshape(8, blocks, 17)]), np.uint8); at = np.arange(8) * size
    for down in (0, 1):
        # Experte e hat e + 1 Verbraucher: Plätze Zeile * 10 + e. Erst alle einzeln, dann zusammen. Mit mehr als vier steht er zweimal in der Tabelle.
        w8 = np.full((8, 8), 0xffffffff, np.uint32); xs = k.buf(rng.normal(size=(80, K))); single = np.zeros(80 * N, np.uint32); y = f(80 * N);
        for e in range(8):
            for z in range(e + 1):
                w8[e, z] = z * 10 + e; w1 = np.full((8, 4), 0xffffffff, np.uint32); w1[e, 0] = z * 10 + e; mx(k, 'nano_gemv_mx', pool, at, w1, xs, y, N, K, down); c0 = (z * 10 + e) * N; single[c0:c0 + N] = k.read(y, N, np.uint32, at=c0 * 4)
        y = f(80 * N); mx(k, 'nano_gemv_mx_4', pool, np.concatenate([at, at[4:]]), np.concatenate([w8[:, :4], w8[4:, 4:]]), xs, y, N, K, down); assert (k.read(y, 80 * N, np.uint32) == single).all() and single.any()
    print('Zwei bis acht Zeilen, ein bis acht Verbraucher je Experte: bitgleich zu einzelnen')
    # Attention und Index über 2048 Zeilen hinaus
    n = 5003; q, ks, vs = rng.normal(size=(16, 256)) * 3, rng.normal(size=(n, 256)), rng.normal(size=(n, 256)); q, ks, vs = [z.astype(np.float32) for z in (q, ks, vs)]
    z = rng.normal(size=(70, 256)).astype(np.float32) * np.float32(10) ** rng.integers(-3, 4, (70, 1)).astype(np.float32); z[5] = 0; z[6] = 0; z[6, 9] = -3; z[7] = np.arange(256) % 15 - 7   # Nullzeile, einzelne Spitze, genau auf den Stufen
    zb, za = k.buf(z), k.buf(-z); r1, r2 = [k.buf(kv_bytes(73, half)) for _ in 'kv']; k('nano_kv_put', (32, 70), (16, 1), zb, za, r1, r2, 3)
    for r, w in ((r1, z), (r2, -z)): g = kv_get(k.read(r, kv_bytes(73, half), np.uint8), 73, half); assert not g[:3].any() and (g[3:].tobytes() == kv_get(kv_pack(w, half)[0].view(np.uint8), 70, half).tobytes())
    print('KV-Ablage: 140 Zeilen bitgleich zur Referenz')
    iq, ik, hw = rng.normal(size=(4, 128)).astype(np.float32), rng.normal(size=(n, 128)).astype(np.float32), rng.normal(size=4).astype(np.float32)
    (pk, ks), (pv, vs) = kv_pack(ks, half), kv_pack(vs, half); ih = ik.astype(np.float16)
    pad = up(n, 16); B = [k.buf(z, z.dtype) for z in (q, pk, pv, iq, hw)]; ix = f(pad * 128); t = f(128)
    for p in range(n): k.put(t, ik[p]); k('nano_ix_put', 128, 64, t, ix, p)
    sc, sel, qt, a, o = f(pad), f(2048), f(4096), f(16 * 2056), f(4096)
    k('nano_ix_score', pad, 16, B[3], ix, B[4], sc, 0, 1, 4); want = np.einsum('hu,h->u', np.maximum(iq.astype(np.float64) @ ih.T, 0), hw); e = np.abs(k.read(sc, n) - want).max() / np.abs(want).max(); assert e < 1e-6; print(f'Indexscore über {n} Zeilen: {e:.1e}')
    rest = []
    for top in (2048, 1, 7, 8, 9, 63, 65):                                   # auch Längen, die kein Vielfaches der Gruppen sind
        k('nano_ix_top', 1024, 1024, sc, sel, n, top, 0, (4096,)); ids = k.read(sel, top, np.uint32); assert (ids == np.sort(np.argsort(-k.read(sc, n), kind='stable')[:top])).all()
        k('nano_q_turn', 4096, 64, B[0], qt, 4096); k('nano_attn_score', up(top, 8) // 8 * 16, 16, qt, B[1], sel, a, top, top); k('nano_attn_out', 16384, 1024, a, B[2], sel, o, top, top, (64 * 272 * 4,))
        s = q.astype(np.float64) @ ks[ids].astype(np.float64).T / 16; s = np.exp(s - s.max(1, keepdims=True)); ref = ((s / s.sum(1, keepdims=True)) @ vs[ids]).ravel(); e = rel(k.read(o, 4096), ref)
        # Maßstab: dieselbe Rechnung in FP32 mit einfacher Summe der Reihe nach; beide runden unabhängig, darum höchstens das Doppelte
        z = np.cumsum(q[:, None] * ks[ids].astype(np.float32)[None], 2, dtype=np.float32)[:, :, -1] / np.float32(16); z = np.exp(z - z.max(1, keepdims=True)); z = np.cumsum(z[:, :, None] * vs[ids].astype(np.float32)[None], 1, dtype=np.float32)[:, -1] / np.cumsum(z, 1, dtype=np.float32)[:, -1:]
        plain = rel(z.ravel(), ref); rest.append((top, e, plain)); assert e <= 2 * max(plain, 5e-7), rest
    print('Attention mit Auswahl, Fehler Kern / einfache FP32-Summe:', ', '.join(f'{t}: {x:.1e}/{y:.1e}' for t, x, y in rest))
    for bias in (rng.normal(size=512) * .1, np.zeros(512)):                  # Router, einmal mit vielen Gleichständen
        lo = (rng.normal(size=512) if bias.any() else rng.integers(0, 3, 512)).astype(np.float32); ids, g = f(16), f(16); k('nano_route', 16, 16, k.buf(lo), k.buf(bias), ids, g, 10, 3.16, 512)
        s = R.sig(lo); w = np.argsort(-(s + bias.astype(np.float32)), kind='stable')[:10]; assert (k.read(ids, 10, np.uint32) == w).all(); assert np.allclose(k.read(g, 10), s[w] / s[w].sum() * 3.16, rtol=1e-6)
    print('Router mit Gleichständen: gleich')
if __name__ == '__main__':
    a = sys.argv; half = FMT(a)
    if '--kunst' in a: art(half); raise SystemExit
    n = Net(half, 2304 if '--lang' in a else 64); n.open(GGUF)
    if '--lang' in a: long(n, a[a.index('--lang') + 1])
    elif '--mtp' in a: mtp(n)
    elif '--kette' in a: print('größter Unterschied', chain(n))
    else: layers(n, [int(x) for x in a[a.index('--schicht') + 1].split(',')] if '--schicht' in a else None, int(a[a.index('--zeilen') + 1]) if '--zeilen' in a else 6)
