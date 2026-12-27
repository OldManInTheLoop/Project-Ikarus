#!/usr/bin/env python3
"""MTP-Kopf von Flash-Next in numpy (FP32), Vergleich mit der Karte.

Vorher: IKARUS_PROBE_DIR=ORDNER IKARUS_PROBE_TAG=hc IKARUS_MTP=3,KOPF flash_check POOL 512 1 ID...
Aufruf: mtp_head.py ORDNER KOPF GGUF NAECHSTES_TOKEN ID...   (NAECHSTES_TOKEN: das nach dem Prompt, steht in der Ausgabe)
STRATA_GGUF_PY muss auf ein gguf-py zeigen. Der Rechenweg folgt XeStrata src/core/mtp.cpp und unserer CPU-Referenz forward.rs, nicht den Kernels.
"""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, '/path/to/mtp-tools')
from _paths import add_gguf_py
add_gguf_py()
import gguf
from gguf.quants import dequantize
probe, head, path, nxt, ids = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), [int(i) for i in sys.argv[5:]]
H, S = 2560, 10240
raw = np.memmap(head / 'dense.bin', np.uint8)
bf = lambda b: (np.frombuffer(b.tobytes(), np.uint16).astype(np.uint32) << 16).view(np.float32)
def q8(b, r, c):
    b = b.reshape(-1, 34); d = b[:, :2].copy().view(np.float16).astype(np.float32)
    return (b[:, 2:].copy().view(np.int8) * d).reshape(r, c)
W = {}
for l in open(head / 'dense.txt'):
    n, k, r, c, o, z = l.split(); r, c, o, z = int(r), int(c), int(o), int(z); b = raw[o:o + z]
    W[n] = q8(b, r, c) if k == 'q8_0' else (bf(b) if k == 'bf16' else np.frombuffer(b.tobytes(), np.float32)).reshape(r, c)
g = {t.name: t for t in gguf.GGUFReader(path).tensors}
def rows(name, idx):
    t = g[name]; return dequantize(np.asarray(t.data)[idx], t.tensor_type).astype(np.float32)
sig = lambda x: 1 / (1 + np.exp(-x))
rms = lambda x, w: x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * w
def hc(R, p):
    xn = rms(R.reshape(4, H), W[p + '.hc_norm.weight'].reshape(4, H)).ravel()
    lo = W[p + '.input_mix_weight_down.weight'] @ xn / 4
    x = (xn * sig(W[p + '.input_mix_weight_up.weight'] @ (lo * sig(lo)))).reshape(4, H).sum(0) / 4
    n = p + '.block_inject_weight.weight'
    return x, (W[n] @ xn if n in W else None)
scat = lambda R, y, i: (R.reshape(4, H) + y * (2 * sig(i / 4))[:, None]).ravel()
def rot(x, pos):
    a = pos * 1e7 ** (-np.arange(32) / 32); y = x.astype(np.float64).copy()
    y[..., :32], y[..., 32:64] = x[..., :32] * np.cos(a) - x[..., 32:64] * np.sin(a), x[..., :32] * np.sin(a) + x[..., 32:64] * np.cos(a)
    return y.astype(np.float32)
E = np.memmap(head / 'experts.bin', np.uint8).reshape(512, -1)
def q2(codes, scales, r, c):
    v = np.stack([(codes >> s) & 3 for s in (0, 2, 4, 6)], -1).reshape(-1, 64).astype(np.float32) - 1
    return (v * scales.copy().view(np.float16).astype(np.float32).reshape(-1, 1)).reshape(r, c)
def expert(e, x):
    b = E[e]; gu, dn = 1280 * 40, 2560 * 10; c, s = b[:(gu + dn) * 16], b[(gu + dn) * 16:]
    a = q2(c[:gu * 16], s[:gu * 2], 1280, H) @ x; g_, u = a[0::2], a[1::2]
    return q2(c[gu * 16:], s[gu * 2:], H, 640) @ (g_ * sig(g_) * u)
K, V = [], []
def kv4(x):
    # IKV4 wie auf der Karte: je Kopf eine Skala (Spitze/7), Werte -7..7.
    if not KV4: return x
    s = np.abs(x).max(-1, keepdims=True) / 7
    return (np.clip(np.rint(x / s), -7, 7) * s).astype(np.float32)
def cell(R, tok, pos, full):
    e = W['fc_embedding.weight'] @ rms(rows('token_embd.weight', tok).ravel(), W['pre_fc_norm_embedding.weight'][0])
    w = W['pre_fc_norm_hidden.weight'][0]
    h = rms(R.reshape(4, H), w.reshape(4, H)) if STREAM else rms(R, w).reshape(4, H)
    R = (h @ W['fc_hidden.weight'].T + e).ravel()
    x, inj = hc(R, 'attn_hyper_connection')
    K.append(kv4(rot(rms((W['self_attn.k_proj.weight'] @ x).reshape(2, 256), W['self_attn.k_norm.weight'][0]), pos)))
    V.append(kv4((W['self_attn.v_proj.weight'] @ x).reshape(2, 256)))
    if not full: return
    q = (W['self_attn.q_proj.weight'] @ x).reshape(24, 512)
    Q, k, v = rot(rms(q[:, :256], W['self_attn.q_norm.weight'][0]), pos), np.array(K), np.array(V)
    o = np.zeros((24, 256), np.float32)
    for j in range(24):
        s = k[:, j // 12] @ Q[j] / 16; s = np.exp(s - s.max()); o[j] = (s / s.sum()) @ v[:, j // 12]
    y = W['self_attn.o_proj.weight'] @ (o * sig(q[:, 256:])).ravel()
    R = scat(R, y, inj)
    x, inj = hc(R, 'mlp_hyper_connection')
    lg = W['mlp.gate.weight'] @ x; top = np.argsort(-lg, kind='stable')[:10]; p = np.exp(lg[top] - lg[top[0]]); p /= p.sum()
    y = sum(p_ * expert(i, x) for p_, i in zip(p, top))
    a = W['mlp.shared_expert.gate_proj.weight'] @ x
    y = y + sig(W['mlp.shared_expert_gate.weight'][0] @ x) * (W['mlp.shared_expert.down_proj.weight'] @ (a * sig(a) * (W['mlp.shared_expert.up_proj.weight'] @ x)))
    R = scat(R, y, inj)
    return R, hc(R, 'hyper_connection_mixer')[0]
Rs = np.fromfile(probe / 'hc-47.bin', np.float32)[-len(ids) * S:].reshape(-1, S)
vocab = np.fromfile(head / 'draft_vocab.bin', np.uint32)
out = rows('output.weight', vocab)
for STREAM, KV4 in ((False, True), (True, True), (False, False), (True, False)):
    K.clear(); V.clear()
    for i in range(len(ids) - 1): cell(Rs[i], ids[i + 1], i, False)
    R, tok, got = Rs[-1], nxt, []
    for j in range(3):
        R, hid = cell(R, tok, len(ids) - 1 + j, True)
        l = out @ hid; tok = int(vocab[l.argmax()]); p = np.exp(l - l.max()); got.append((tok, round(float(l.max()), 4), round(float(1 / p.sum()), 4)))
        # Zellen der Entwürfe bleiben im Verlauf, wie auf der Karte.
    print('stream' if STREAM else 'gesamt', 'KV4 ' if KV4 else 'FP32', got)
