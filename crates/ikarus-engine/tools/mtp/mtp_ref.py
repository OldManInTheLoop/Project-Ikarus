# MTP M0b: unabhängige CPU-Rechnung von Block 40 (numpy, gguf-py) auf HC-Zuständen R_i aus der Engine.
# Aufruf: mtp_ref.py <gguf-shard1> <r.bin> <prompt_len> <variante: stream|full|swap|trace>
import sys, numpy as np
sys.path.insert(0, '/path/to/llama.cpp/gguf-py')
import gguf
from gguf import quants
g1, rbin, plen, var = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
H = 2048
T = {}
for p in (g1, g1.replace('00001-of', '00002-of')):
    for t in gguf.GGUFReader(p).tensors: T[t.name] = t
cache = {}
def W(name):
    if name not in cache:
        t = T[name]; cache[name] = quants.dequantize(t.data, t.tensor_type).astype(np.float32)
    return cache[name]
ecache = {}
def EXP(kind, e):
    k = (kind, e)
    if k not in ecache:
        t = T[f'blk.40.ffn_{kind}_exps.weight']; ecache[k] = quants.dequantize(t.data[e], t.tensor_type).astype(np.float32)
    return ecache[k]
def emb(tok):
    t = T['token_embd.weight']; return quants.dequantize(t.data[tok:tok + 1], t.tensor_type).astype(np.float32)[0]
sig = lambda x: 1 / (1 + np.exp(-x))
def rms(x, w): return x / np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-6).astype(np.float32) * w
def grouped(R, w): return np.stack([rms(R[s], w[s * H:(s + 1) * H]) for s in range(4)])
def mix(R, norm, down, up, inject=True):
    xn = grouped(R, W(norm)); lo = W(down) @ xn.reshape(-1)
    inj = lo[256:260] if inject else None
    lo = lo[:256] * 0.25; lo = lo * sig(lo)
    g = (W(up) @ lo).reshape(4, H)
    return (xn * sig(g) * 0.25).sum(0), inj
def scatter(R, y, inj): return R + y[None, :] * (2 * sig(inj * 0.25))[:, None]
def rot(x, pos):
    d = np.arange(32); th = pos * 1e7 ** (-d / 32.0); c, s = np.cos(th), np.sin(th)
    a, b = x[:32].copy(), x[32:64].copy(); x[:32] = a * c - b * s; x[32:64] = a * s + b * c; return x
import os
KV4 = os.environ.get('MTP_KV4') == '1'   # wie codex-kv IKV4G401: je Kopf 256 Werte, Skala peak/7, int4 ±7, rte
def kv4(t):
    out = np.empty_like(t)
    for h in range(t.shape[0]):
        peak = np.abs(t[h]).max(); sc = np.float32(1.0) if peak == 0 else np.float32(peak / np.float32(7.0))
        out[h] = np.clip(np.rint(t[h] / sc), -7, 7).astype(np.float32) * sc
    return out
def qsa(x, pos, kv):
    k = (W('blk.40.attn_k.weight') @ x).reshape(2, 256); v = (W('blk.40.attn_v.weight') @ x).reshape(2, 256)
    q = (W('blk.40.attn_q.weight') @ x).reshape(16, 512)
    kn, qn = W('blk.40.attn_k_norm.weight'), W('blk.40.attn_q_norm.weight')
    k = np.stack([rot(rms(k[h], kn), pos) for h in range(2)])
    if KV4: k, v = kv4(k), kv4(v)
    kv = kv + [(k, v)]
    K = np.stack([a for a, _ in kv]); V = np.stack([b for _, b in kv])  # [n,2,256]
    out = []
    for h in range(16):
        qh = rot(rms(q[h, :256], qn), pos); kh = h // 8
        s = K[:, kh] @ qh / 16.0; p = np.exp(s - s.max()); p /= p.sum()
        out.append((p @ V[:, kh]) * sig(q[h, 256:]))
    return W('blk.40.attn_output.weight') @ np.concatenate(out), kv
def moe(x):
    lg = W('blk.40.ffn_gate_inp.weight') @ x; top = np.argsort(-lg, kind='stable')[:8]
    wts = np.exp(lg[top] - lg[top[0]]); wts /= wts.sum(); y = np.zeros(H, np.float32)
    for e, w in zip(top, wts):
        gt = EXP('gate', e) @ x; up = EXP('up', e) @ x; y += w * (EXP('down', e) @ (gt * sig(gt) * up))
    gt = W('blk.40.ffn_gate_shexp.weight') @ x; up = W('blk.40.ffn_up_shexp.weight') @ x
    y += sig(W('blk.40.ffn_gate_inp_shexp.weight') @ x) * (W('blk.40.ffn_down_shexp.weight') @ (gt * sig(gt) * up))
    return y
def cell(R_in, tok, pos, kv):
    eh = W('blk.40.nextn.eh_proj.weight'); We, Wh = (eh[:, H:], eh[:, :H]) if var == 'swap' else (eh[:, :H], eh[:, H:])
    e = We @ rms(emb(tok), W('blk.40.nextn.enorm.weight')); hn = W('blk.40.nextn.hnorm.weight')
    hx = rms(R_in.reshape(-1), hn).reshape(4, H) if var == 'full' else grouped(R_in, hn)
    R = np.stack([Wh @ hx[s] + e for s in range(4)])
    x, inj = mix(R, 'blk.40.hc_attn_norm.weight', 'blk.40.hc_attn_down_inject.weight', 'blk.40.hc_attn_up.weight')
    y, kv = qsa(x, pos, kv); R = scatter(R, y, inj)
    x, inj = mix(R, 'blk.40.hc_ffn_norm.weight', 'blk.40.hc_ffn_down_inject.weight', 'blk.40.hc_ffn_up.weight')
    R = scatter(R, moe(x), inj)
    out, _ = mix(R, 'blk.40.nextn.hc_head_norm.weight', 'blk.40.nextn.hc_head_down.weight', 'blk.40.nextn.hc_head_up.weight', False)
    return R, kv, out
OUT = None
def logits(h):
    global OUT
    if OUT is None: OUT = W('output.weight')
    return OUT @ h
raw = np.fromfile(rbin, dtype=np.uint8).reshape(-1, 4 + 4 * 4 * H)
toks = raw[:, :4].copy().view(np.uint32)[:, 0]; Rs = raw[:, 4:].copy().view(np.float32).reshape(-1, 4, H)
n = len(toks); kv = []; d1 = d2 = n1 = n2 = 0
if var == 'trace':   # M3-Gegenprobe: je Position Tiefe 1 und 2 (eigener Zustand + eigener Entwurf), Argmax und Logit
    for i in range(n - 1):
        R, kv, out = cell(Rs[i], int(toks[i + 1]), i, kv)
        l1 = logits(out); t1 = int(np.argmax(l1))
        _, _, out2 = cell(R, t1, i + 1, kv); l2 = logits(out2); t2 = int(np.argmax(l2))
        print(i, t1, f'{l1[t1]:.6f}', t2, f'{l2[t2]:.6f}', flush=True)
    sys.exit(0)
for i in range(n - 1):
    R, kv, out = cell(Rs[i], int(toks[i + 1]), i, kv)
    if i + 2 >= n or i + 2 < plen: continue
    t1 = int(np.argmax(logits(out))); n1 += 1; ok = t1 == toks[i + 2]; d1 += ok
    if ok and i + 3 < n:   # Tiefe 2: eigener Zustand + Draft-Token, Zelle i+1 vorläufig
        _, _, out2 = cell(R, t1, i + 1, kv); n2 += 1; d2 += int(np.argmax(logits(out2))) == toks[i + 3]
    if n1 % 20 == 0: print(f'  {n1}: Tiefe1 {d1}/{n1}', flush=True)
print(f'{var}: Tiefe 1 {d1}/{n1} = {d1 / max(n1, 1):.3f} · Tiefe 2 (bedingt) {d2}/{n2} = {d2 / max(n2, 1):.3f}')
