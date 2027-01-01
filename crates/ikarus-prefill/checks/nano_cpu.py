#!/usr/bin/env python3
"""Mistral 5 Nano, Prefill: rechnet kernels/nano.cl auf der CPU-Laufzeit gegen Referenz und Decode-Kerne. Keine GPU.
Für die ESIMD-Kernel (Experten, Zustand, Attention) steht nano_ref.cl; sie selbst prüft nano_check auf der Karte.
Der XMX-Befehl ist hier nachgebildet (FP16 mal FP16, Summe in FP32), ik_fg_mm durch dasselbe Produkt in numpy über die
dokumentierten Pack-Formate ersetzt. Reihenfolge der Summanden und damit letzte Bits können auf der Karte abweichen.
Aufruf: nano_cpu.py [--half | --i4] [--ohne-subnormale] --schichten N[,M] [--zeilen T] | --kette | --text DATEI [--zeilen T] | --lang DATEI | --uebergabe | --formate | --mtp | --kunst
--ohne-subnormale setzt FP16-Werte unter 2^-14 in allen XMX-Produkten auf null, falls die Karte das tut."""
import sys, os, time, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../ikarus-decode/checks'))
import numpy as np, importlib.util
from pathlib import Path
_s = importlib.util.spec_from_file_location('nano_decode', Path(__file__).resolve().parents[2] / 'ikarus-decode/checks/nano_cpu.py'); N = importlib.util.module_from_spec(_s); _s.loader.exec_module(N)
R, rel, up = N.R, N.rel, N.up
MAD = '''
#ifdef CPU_FLUSH
#define FZ(x) select(x, 0.f, fabs(x) < 6.103515625e-5f)
#define FZ8(x) select(x, (float8)0.f, fabs(x) < 6.103515625e-5f)
#else
#define FZ(x) (x)
#define FZ8(x) (x)
#endif
float8 cpu_mad(ushort8 a, int8 b, float8 c) {
    for (uint i = 0; i < 16; ++i) {
        float w = convert_float(as_half2(b[i / 2])[i % 2]); w = FZ(w);
        ushort8 t; for (uint r = 0; r < 8; ++r) t[r] = intel_sub_group_shuffle(a[r], i);
        float8 x = convert_float8(as_half8(t)); c = mad(FZ8(x), (float8)w, c);
    }
    return c;
}
#define MAD16(a, b, c) cpu_mad(a, b, c)
'''
GEMM = Path(__file__).resolve().parents[1] / 'kernels/xmx.cl'
def real_gemm():
    """prefill_gemm_f16_128 wörtlich aus xmx.cl, laut esimd_gemm.cpp bitgleich zu ik_fg_mm."""
    t = GEMM.read_text(); i = t.index('SG8 kernel void prefill_gemm_f16_128('); j = t.index('\n}\n', i) + 3
    return '\n#define SG8 __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(128,1,1)))\n#define intel_sub_group_f16_f16_matrix_mad_k16(a, b, c) cpu_mad(as_ushort8(a), b, c)\n' + t[i:j]
SRC = '\n' + MAD + Path(os.environ.get('NANO_PRE_CL', Path(__file__).resolve().parents[1] / 'kernels/nano.cl')).read_text() + Path(__file__).with_name('nano_ref.cl').read_text() + real_gemm()
H = np.float16; FLUSH = '--ohne-subnormale' in sys.argv
def fz(v): return np.where(np.abs(v) < 2 ** -14, 0, v).astype(np.float32) if FLUSH else v

class Pre:
    def __init__(s, half=False, M=64, rows=64):
        s.c = N.Cl(half, SRC, b' -DCPU_FLUSH' if FLUSH else b''); s.peak = {}; s.half = half; s.M, s.rows = M, up(rows, 16); f = lambda n: s.c.buf(4 * n); m8 = up(M, 8)
        s.a, s.pr, s.co, s.y, s.y2, s.x, s.o = f(m8 * 6144), f(M * 18528), f(M * 16896), f(M * 4096), f(M * 4096), f(M * 3072), f(M * 1536)
        s.xa, s.sa, s.xs = f(m8 * 1536), f(m8 * 1536), f(m8 * 1536); s.ids, s.g = f(M * 10), f(M * 10); s.sel = f(M * 2048); s.score = f(M * s.rows); s.q = f(M * 512)
        s.t = {}; s.st = {}; s.W = {}
    def open(s, path): s.f = R.Gguf(path); s.m = R.Model(s.f, {})
    def drop(s): s.c.free(*s.t.values()); s.t = {}; s.W = {}
    def w(s, n):
        if n not in s.t: s.t[n] = s.c.buf(np.diag(s.f.get(n)) if n.endswith('mix.weight') else s.f.get(n).ravel())
        return s.t[n]
    def b(s, key, names, K, n):
        """Matrizen nebeneinander ins Format b, danach als [K][N] FP32 für das Produkt."""
        if key not in s.W:
            b = s.c.buf(n * K * 2); col = 0
            for x in names:
                d, t, _ = s.f.t[x]; raw = s.c.buf(N.split_q8(s.f.roh(x), d[1], d[0]), np.uint8) if t == 8 else s.c.buf(N.b16(s.f.get(x)), np.uint16)
                s.c('pre_unpack_q8' if t == 8 else 'pre_unpack_b16', (K // 16, d[1]), (16, 1), raw, b, d[1], K, col); col += d[1]; s.c.free(raw)
            v = s.c.read(b, n * K, H); s.c.free(b); s.W[key] = v.reshape(n // 16, K // 16, 8, 16, 2).transpose(1, 2, 4, 0, 3).reshape(K, n).astype(np.float32); s.W[key] = fz(s.W[key])
        return s.W[key]
    def mm(s, a, w, out, M):
        """Stellvertreter für ik_fg_mm."""
        K, n = w.shape; m8 = up(M, 8); v = s.c.read(a, m8 * K, H).reshape(m8 // 8, K // 16, 8, 16).transpose(0, 2, 1, 3).reshape(m8, K)[:M]; s.see('Eingang von ' + '.'.join(next(x for x, z in s.W.items() if z is w).split('.')[2:]), v); s.c.put(out, fz(v.astype(np.float32)) @ w)
    def see(s, what, v):
        """Größter Betrag jeder Stelle, die nach FP16 geht. Grenze 65504."""
        s.peak[what] = max(s.peak.get(what, 0), float(np.abs(v).max()))
    def norm(s, X, coef, w, a, x32, S, D, M, cs=0, keep=0, at=0, K=None): s.c('pre_norm', (256, M), (256, 1), X, coef, w, a, x32, S, D, float(s.m.eps), cs, keep, at, K or D)
    def pack(s, y, a, M, K, act=0): s.c('pre_pack', (K, up(M, 8) // 8), (16, 1), y, a, M, K, act)
    def state(s, b):
        if b not in s.st:
            f = s.c.buf; s.st[b] = [f(N.kv_bytes(s.rows, s.half)), f(N.kv_bytes(s.rows, s.half)), f(s.rows * 256)] if s.m.kvh[b] else [f(48 * 16896), f(4 * 24 * 64 * 128)]
        return s.st[b]
    def dp(s, b, a, y, pos, M):
        B = f'blk.{b}.'; hist, S = s.state(b); k = s.c
        s.mm(a, s.b(B + 'dp', [B + x for x in ('attn_q.weight', 'attn_k.weight', 'attn_v.weight', 'attn_gate.weight', 'ssm_alpha.weight', 'ssm_beta.weight')], 3072, 18528), s.pr, M)
        k('pre_dp_mix', (132 * 16, M), (16, 1), s.pr, s.w(B + 'ssm_conv1d.weight'), hist, s.co, pos); k('pre_dp_hist', (16896, min(M, 3)), (16, 1), s.pr, hist, pos, M)
        k('pre_dp_step', 768 * 16, 64, S, s.co, s.pr, s.w(B + 'ssm_dt.bias'), s.w(B + 'ssm_a.weight'), s.o, M)
        k('pre_dp_out', (24 * 16, M), (16, 1), s.o, s.pr, s.w(B + 'ssm_norm.weight'), s.sa, float(s.m.eps)); s.mm(s.sa, s.b(B + 'out', [B + 'attn_output.weight'], 1536, 3072), y, M)
    def attn(s, b, a, x32, y, pos, M, top=2048):
        B = f'blk.{b}.'; I = B + 'indexer.'; ks, vs, ix = s.state(b); k = s.c; n = pos + M
        s.mm(a, s.b(B + 'at', [B + 'attn_q.weight', B + 'attn_k.weight', B + 'attn_v.weight', I + 'attn_k.weight', I + 'proj.weight'], 3072, 4752), s.pr, M); z = k.read(s.pr, M * 4752).reshape(M, 4752); s.see('Attention q', z[:, :4096]); s.see('Attention k', z[:, 4096:4352]); s.see('Attention v', z[:, 4352:4608])
        k('pre_kv_put', (32, M), (16, 1), s.pr, ks, vs, pos, 4752, 4096); k('pre_ix_key', (16, M), (16, 1), s.pr, s.w(I + 'k_norm.weight'), s.w(I + 'k_norm.bias'), ix, float(s.m.leps), pos, 4752, 4096)
        if n > top:
            k('pre_layernorm', (256, M), (256, 1), a, s.w(I + 'q_norm.weight'), s.w(I + 'q_norm.bias'), s.sa, 3072, float(s.m.leps)); s.mm(s.sa, s.b(B + 'iq', [I + 'attn_q_b.weight'], 3072, 512), s.q, M)
            s.pack(s.q, s.sa, 4 * M, 128); k('pre_ix_score', (up(n, 16), up(M, 8) // 8), (16, 1), s.sa, ix, s.pr, s.score, M, pos, s.rows)
            k('nano_ix_top', (1024, M), (1024, 1), s.score, s.sel, pos + 1, top, s.rows, (4096,))
        k('pre_attn', (1024, M), (1024, 1), s.pr, ks, vs, s.sel, s.a, pos, top, 0, (65536,), (8192,), (4096,)); s.mm(s.a, s.b(B + 'out', [B + 'attn_output.weight'], 4096, 3072), y, M)
    def dense(s, b, a, y, M):
        B = f'blk.{b}.'; t = s.c.buf(M * 12288 * 4); s.mm(a, s.b(B + 'up', [B + 'ffn_up.weight'], 3072, 12288), t, M); h = s.c.buf(up(M, 8) * 12288 * 2)
        s.pack(t, h, M, 12288, 1); s.mm(h, s.b(B + 'dn', [B + 'ffn_down.weight'], 12288, 3072), y, M); s.c.free(t, h)
    def moe(s, b, a, xs, y, y2, M):
        """y: Experten, y2: geteilter Experte."""
        B = f'blk.{b}.'; k = s.c; s.mm(xs, s.b(B + 'in', [B + 'ffn_latent_down.weight', B + 'ffn_gate_inp.weight'], 3072, 1280), s.pr, M); lo = s.c.read(s.pr, M * 1280).reshape(M, 1280)
        lg = k.buf(lo[:, 768:].ravel()); k('nano_route', (16, M), (16, 1), lg, s.w(B + 'exp_probs_b.bias'), s.ids, s.g, 10, float(s.m.sc), 512); k.free(lg)
        ids = k.read(s.ids, M * 10, np.uint32); s.picked = ids.reshape(M, 10); slot, tiles, pool = [], [], []; size = 768 * 4096 // 32 * 17; off = up(2 * size, 64)
        for i, e in enumerate(np.unique(ids)[::-1]):                         # Plätze absichtlich nicht in Expertenfolge
            who = np.flatnonzero(ids == e)
            for j in range(0, len(who), 256): part = who[j:j + 256]; tiles.append((i * off // 64, len(slot) // 8, len(part), 0)); slot += list(part) + [0xffffffff] * (-len(part) % 8)
            pool += [np.concatenate([N.split_mx(s.f.roh(f'{B}ffn_{n}_exps.weight', int(e) * size, size), *s.f.t[f'{B}ffn_{n}_exps.weight'][0][1::-1]) for n in ('up', 'down')]), np.zeros(off - 2 * size, np.uint8)]
        nb = len(slot) // 8; sl, tl, po = k.buf(slot, np.uint32), k.buf(np.array(tiles, np.uint32)), k.buf(np.concatenate(pool), np.uint8)
        x, mid, out = k.buf(nb * 8 * 768 * 2), k.buf(nb * 8 * 4096 * 2), k.buf(M * 10 * 768 * 4); tl = k.buf(np.array(tiles, np.uint32), np.uint32)
        k('pre_pack_tiles', (768, nb), (16, 1), s.pr, x, sl, 768, 1280)
        k('pre_tiles_mx', (512 * 64, len(tiles)), (512, 1), x, po, tl, sl, mid, out, 4096, 768, 0, 0, (32768,)); s.see('Experten Eingang', k.read(x, nb * 8 * 768, H)); s.see('Experten Mitte', k.read(mid, nb * 8 * 4096, H)); k('pre_tiles_mx', (512 * 12, len(tiles)), (512, 1), mid, po, tl, sl, mid, out, 768, 4096, size, 1, (32768,))
        s.norm(out, s.g, s.w(B + 'ffn_routed_norm.weight'), s.sa, s.x, 10, 768, M, 10); s.mm(s.sa, s.b(B + 'lu', [B + 'ffn_latent_up.weight'], 768, 3072), y, M); k.free(sl, tl, po, x, mid, out)
        s.mm(a, s.b(B + 'us', [B + 'ffn_up_shexp.weight'], 3072, 4096), y2, M); s.pack(y2, s.a, M, 4096, 1); s.mm(s.a, s.b(B + 'ds', [B + 'ffn_down_shexp.weight'], 4096, 3072), y2, M)
    def trunk(s, X, pos, M):
        """Alle Schichten über einen Abschnitt. X [M][3][3072]."""
        g = s.f
        for b in range(s.m.n - s.m.mtp):
            B = f'blk.{b}.'; hc = lambda t: B + f'hc_{t}_'
            if hc('moe') + 'read.weight' in g: s.norm(X, s.w(hc('moe') + 'read.weight'), s.w(B + 'ffn_pre_exp_norm.weight'), s.xs, s.x, 3, 3072, M)
            for site in ('attn', 'ffn'):
                if hc(site) + 'read.weight' not in g: continue
                at = bool(s.m.kvh[b]) and site == 'attn'; s.norm(X, s.w(hc(site) + 'read.weight'), s.w(f'{B}{site}_norm.weight'), s.xa, s.x, 3, 3072, M, 0, int(at)); two = 0
                if at: s.attn(b, s.xa, s.x, s.y, pos, M)
                elif site == 'attn': s.dp(b, s.xa, s.y, pos, M)
                elif s.m.ef[b]: s.moe(b, s.xa, s.xs, s.y, s.y2, M); two = 1
                else: s.dense(b, s.xa, s.y, M)
                r = s.w(hc(site) + 'read.weight'); s.c('pre_hc_write', (256, M), (256, 1), X, s.w(hc(site) + 'mix.weight'), s.w(hc(site) + 'write.weight'), s.y, s.y2, two, r, r, s.xs, r, r, s.xs, 0, float(s.m.eps), 3072)
            s.drop()

def embed(g, ids): d, t, _ = g.t['token_embd.weight']; rb = d[0] // 32 * 34; return np.stack([R.deq(g.roh('token_embd.weight', int(i) * rb, rb), t) for i in ids])
def packed(x): return np.pad(x, ((0, -len(x) % 8), (0, 0))).astype(H).reshape(-1, 8, x.shape[1] // 16, 16).transpose(0, 2, 1, 3).ravel()
def rows_err(got, want): return max(rel(a, w) for a, w in zip(got, want))
def layers(half, which, T):
    """Eingänge aus der Referenz. Der Abschnitt läuft ganz und in drei ungleichen Teilen, der Zustand muss dabei durchgehen."""
    s = Pre(half, T); s.open(N.GGUF); g, m = s.f, s.m; ids = (N.IDS() + list(np.random.default_rng(1).integers(1000, 262144, T)))[:T]; X = np.repeat(embed(g, ids)[None], 3, 0); cuts = [(0, T)], [(0, 2), (2, 2 + T // 2), (2 + T // 2, T)]
    for b in range(max(which) + 1):
        B = f'blk.{b}.'; rd = lambda t: np.tensordot(g.get(f'{B}hc_{t}_read.weight'), X, 1); xs = R.rms(rd('moe'), g.get(B + 'ffn_pre_exp_norm.weight'), m.eps) if B + 'hc_moe_read.weight' in g else None; line = [f'{b:2d}']
        for site in ('attn', 'ffn'):
            if f'{B}hc_{site}_read.weight' not in g: continue
            x = R.rms(rd(site), g.get(f'{B}{site}_norm.weight'), m.eps); kind = ('Attention' if m.kvh[b] else 'DeltaProduct') if site == 'attn' else 'MoE' if m.ef[b] else 'Dense'
            y = m.attn(b, x) if kind == 'Attention' else m.gdp(b, x) if kind == 'DeltaProduct' else m.moe(b, x, xs) if kind == 'MoE' else m.act(x @ m.w(b, 'ffn_up.weight').T) @ m.w(b, 'ffn_down.weight').T
            if b in which:
                e, out = [], []
                for cut in cuts:
                    s.st.pop(b, None); got = []
                    for p, q in cut:
                        M = q - p; s.c.put(s.xa, packed(x[p:q]), H); s.c.put(s.x, x[p:q])
                        if kind == 'Attention': s.attn(b, s.xa, s.x, s.y, p, M)
                        elif kind == 'DeltaProduct': s.dp(b, s.xa, s.y, p, M)
                        elif kind == 'Dense': s.dense(b, s.xa, s.y, M)
                        else: s.c.put(s.xs, packed(xs[p:q]), H); s.moe(b, s.xa, s.xs, s.y, s.y2, M)
                        got.append(s.c.read(s.y, M * 3072).reshape(M, 3072) + (s.c.read(s.y2, M * 3072).reshape(M, 3072) if kind == 'MoE' else 0))
                    out.append(np.concatenate(got)); yy = y
                    if kind == 'Attention' and half == 'i4':                         # 4 Bit: gegen die abgelegten K und V rechnen, und diese gegen den Quantisierer in numpy
                        st = [N.kv_val(N.kv_get(s.c.read(s.st[b][j], N.kv_bytes(s.rows, half), np.uint8), T, half)) for j in (0, 1)]; m.v['kvs'] = [q * z for q, z in st]; yy = m.attn(b, x); del m.v['kvs']
                        d = [np.abs(q - N.kv_val(N.kv_get(N.kv_pack(x @ m.w(b, n).T, half)[0], T, half))[0]) for (q, _), n in zip(st, ('attn_k.weight', 'attn_v.weight'))]; assert max(z.max() for z in d) <= 1 and sum(z.sum() for z in d) < 0.005 * T * 512, 'KV-Stufen'
                    e.append(rows_err(out[-1], yy))
                line.append(f'{kind} {e[0]:.1e}, geteilt {e[1]:.1e}, ganz gegen geteilt {rows_err(out[0], out[1]):.1e}'); assert max(e) < 5e-3, line
            X = np.einsum('sd,sth->dth', g.get(B + f'hc_{site}_mix.weight'), X) + g.get(B + f'hc_{site}_write.weight')[:, None, None] * y[None]
        if b in which: print(' | '.join(line), flush=True)
        s.drop()
def peaks(s):
    print('Größte Beträge vor FP16:', ', '.join(f'{k} {v:.0f}' for k, v in sorted(s.peak.items(), key=lambda z: -z[1])[:8])); assert max(s.peak.values()) < 65504 / 8
def chain(half):
    s = Pre(half, 6); s.open(N.GGUF); gold = json.load(open(N.R_DIR + '/golden_france.json')); g = s.f; e = embed(g, gold['ids']); M = len(e); X = s.c.buf(np.repeat(e[:, None], 3, 1).ravel()); t0 = time.time()
    s.trunk(X, 0, M); s.norm(X, s.w('hc_head_read.weight'), s.w('output_norm.weight'), s.xa, s.x, 3, 3072, M, 0, 1); h = s.c.read(s.x, M * 3072).reshape(M, 3072); lo = s.m.head(h); worst = 0
    for r in range(M):
        o = np.argsort(-lo[r], kind='stable')[:5]; want = gold['top5'][r]; e = max(abs(lo[r][j] - x) for j, x in want); worst = max(worst, e); print(f'Zeile {r}: ersten fünf {"gleich" if [int(j) for j in o] == [j for j, _ in want] else "anders " + str([(int(j), round(float(lo[r][j]), 3)) for j in o]) + " soll " + str(want)}, Logits bis {e:.4f}'); assert o[0] == want[0][0]
    print('Fortsetzung', g.kv['tokenizer.ggml.tokens'][int(lo[-1].argmax())].decode(), round(float(lo[-1].max()), 3), f'{time.time() - t0:.0f}s')
def handover(half):
    """Fünf Token über den Prefill, das sechste mit den Decode-Kernen auf dem übergebenen Zustand."""
    s = Pre(half, 5); s.open(N.GGUF); gold = json.load(open(N.R_DIR + '/golden_france.json')); g = s.f; e = embed(g, gold['ids']); X = s.c.buf(np.repeat(e[:5, None], 3, 1).ravel()); s.trunk(X, 0, 5)
    n = N.Net(half, s.rows); n.open(N.GGUF); kv = N.kv_bytes(s.rows, half) // 4; size = lambda b: (kv, kv, s.rows * 64) if s.m.kvh[b] else (12 * 16896, 24 * 64 * 128)
    for b in s.st:
        for src, dst, k in zip(s.st[b], n.state(b), size(b)): n.c.put(dst, s.c.read(src, k, np.uint32), np.uint32)
    x = n.c.buf(np.tile(e[5], 3)); n.trunk(x, 5); n.rms(x, n.w('hc_head_read.weight'), n.w('output_norm.weight'), n.x, 3, 3072); lo = s.m.head(n.c.read(n.x, 3072)[None])[0]; want = gold['top5'][5]; o = np.argsort(-lo, kind='stable')[:5]
    print('Prefill 5 Token, dann ein Decode-Schritt:', g.kv['tokenizer.ggml.tokens'][int(o[0])].decode(), round(float(lo[o[0]]), 3), 'Rangfolge gleich', [int(j) for j in o] == [j for j, _ in want], f'Logits bis {max(abs(lo[j] - v) for j, v in want):.4f}'); assert o[0] == want[0][0]
def mtp(half):
    """Prompt für den MTP-Block: eh_proj, dann nur K, V und Indexschlüssel. Vergleich mit dem Weg des Decodes bei gleichem Eingang."""
    import nano_mtp; ids = N.IDS() + [1032, 5000, 77, 9, 88]; M = len(ids) - 1; s = Pre(half, M, 32); s.open(N.GGUF); g, k = s.f, s.c; b = s.m.n - 1; B = f'blk.{b}.'; I = B + 'indexer.'; _, _, h = s.m.trunk(ids[:-1]); h = h.astype(np.float32); one = k.buf(np.ones(1)); hb, eb = k.buf(h), k.buf(embed(g, ids[1:]))
    for src, n, at in ((eb, 'enorm', 0), (hb, 'hnorm', 3072)): s.norm(src, one, s.w(B + f'nextn.{n}.weight'), s.a, s.x, 1, 3072, M, at=at, K=6144)
    s.mm(s.a, s.b(B + 'eh', [B + 'nextn.eh_proj.weight'], 6144, 3072), s.y, M); s.norm(s.y, one, s.w(B + 'attn_norm.weight'), s.xa, s.x, 1, 3072, M); s.mm(s.xa, s.b(B + 'kvi', [B + 'attn_k.weight', B + 'attn_v.weight', I + 'attn_k.weight'], 3072, 640), s.pr, M)
    ks, vs, ix = s.state(b); k('pre_kv_put', (32, M), (16, 1), s.pr, ks, vs, 0, 640, 0); k('pre_ix_key', (16, M), (16, 1), s.pr, s.w(I + 'k_norm.weight'), s.w(I + 'k_norm.bias'), ix, float(s.m.leps), 0, 640, 0)
    d = nano_mtp.Spec(half, 32); d.open(N.GGUF); f = d.c.buf(4 * 12288)
    for i in range(0, M, 4): t = ids[i + 1:i + 5][:M - i]; d.c.put(f, h[i:i + len(t)]); d.commit(f, t, i)
    val = lambda r: np.multiply(*N.kv_val(r)) if half == 'i4' else r.copy().view(H if half else np.float32).astype(np.float32)
    cut = lambda c, z, j: val(N.kv_get(c.read(z[j], N.kv_bytes(32, half), np.uint8), M, half)) if j < 2 else c.read(z[2], 32 * 128, H).reshape(2, 128, 16).transpose(0, 2, 1).reshape(32, 128)[:M]
    e = [rows_err(cut(k, s.st[b], j), cut(d.c, d.st[b], j).astype(np.float64)) for j in range(3)]; print(f'MTP-Block, {M} Zeilen Prompt gegen Decode-Weg: K {e[0]:.1e}, V {e[1]:.1e}, Indexschlüssel {e[2]:.1e}'); assert max(e) < (5e-2 if half == 'i4' else 5e-3)   # bei 4 Bit kippen einzelne Werte an der Rundungsgrenze
def text(half, path, T):
    """Güte am echten Text: Vortext über die Prefill-Kerne, dieselben Token über die Referenz. NLL, KL, Top-1."""
    s = Pre(half, T, T); s.open(N.GGUF); g, m = s.f, s.m; ids = N.text_ids(g, path, T); e = embed(g, ids); X = s.c.buf(np.repeat(e[:, None], 3, 1).ravel()); t0 = time.time(); s.trunk(X, 0, T)
    s.norm(X, s.w('hc_head_read.weight'), s.w('output_norm.weight'), s.xa, s.x, 3, 3072, T, 0, 1); a = s.m.head(s.c.read(s.x, T * 3072).reshape(T, 3072)); t1 = time.time(); _, _, h = m.trunk(ids); b = m.head(h)
    ls = lambda v: v - v.max(1, keepdims=True) - np.log(np.exp(v - v.max(1, keepdims=True)).sum(1, keepdims=True)); a, b = ls(a.astype(np.float64)), ls(b.astype(np.float64)); y = np.array(ids[1:]); i = np.arange(T - 1); d = b[i, y] - a[i, y]
    print(f'{os.path.basename(path)}: {T} Token, NLL Referenz {-b[i, y].mean():.4f}, Prefill {-a[i, y].mean():.4f}, Differenz {d.mean():+.4f} ± {d.std() / len(d) ** .5:.4f}, KL {(np.exp(b) * (b - a)).sum(1).mean():.1e}, Top-1 gleich {(a.argmax(1) == b.argmax(1)).sum()} von {T}  ({t1 - t0:.0f}s, Referenz {time.time() - t1:.0f}s)')
    peaks(s)
def formats(half):
    """Packformate gegen das echte Produkt aus xmx.cl, Router im Zeilenabstand der Engine, Indexschlüssel gegen den Decode."""
    rng = np.random.default_rng(5); s = Pre(half, 200, 64); k = s.c; worst = 0; s.m = type('m', (), {'eps': 1e-5})
    for M, K, parts in ((1, 256, (4096, 4)), (13, 768, (3072,)), (37, 512, (3072, 9216, 4608, 1536, 24, 72)), (39, 256, (4096, 256, 256, 128, 4)), (200, 256, (768, 512))):
        n = up(sum(parts), 16); b = k.buf(n * K * 2); W = []; col = 0
        for N_ in parts:
            z = np.zeros((N_ * K // 32, 34), np.uint8); z[:, :2] = rng.uniform(1e-4, 1e-2, len(z)).astype(H).view(np.uint8).reshape(-1, 2); z[:, 2:] = rng.integers(-127, 128, (len(z), 32)).astype(np.int8).view(np.uint8)
            raw = k.buf(N.split_q8(z.ravel(), N_, K), np.uint8); k('pre_unpack_q8', (K // 16, N_), (16, 1), raw, b, N_, K, col); col += N_; k.free(raw); W.append(R.deq(z.ravel(), 8).reshape(N_, K))
        W = np.concatenate(W + [np.zeros((n - col, K))]).astype(H).astype(np.float64); x = rng.normal(size=(M, K)).astype(np.float32); xb, a, out = k.buf(x), k.buf(up(M, 8) * K * 2), k.buf(np.full(M * n + 16, 7.)); s.pack(xb, a, M, K)
        g = (up(M, 128), up(n, 64) // 64) if n > M else (up(n, 64) * 2, up(M, 128) // 128); k('prefill_gemm_f16_128', g, (128, 1), a, b, out, M, K, n); got = k.read(out, M * n + 16); assert (got[-16:] == 7).all()
        got = got[:-16].reshape(M, n); e = rows_err(got, x.astype(H).astype(np.float64) @ W.T); worst = max(worst, e); assert e < 1e-5 and (got[:, col:] == 0).all(), (M, K, parts, e); k.free(b, xb, a, out)
    print(f'Packformate gegen prefill_gemm_f16_128: fünf Formen, Fehler {worst:.1e}')
    M = 39; pr = rng.normal(size=(M, 1280)).astype(np.float32); bias = k.buf(rng.normal(size=512) * .1); ids, g = k.buf(M * 40), k.buf(M * 40); lg = k.buf(np.concatenate([pr.ravel()[768:], np.zeros(768)])); k('nano_route', (16, M), (16, 1), lg, bias, ids, g, 10, 3.16, 1280); got = k.read(ids, M * 10, np.uint32).reshape(M, 10), k.read(g, M * 10).reshape(M, 10)
    for r in range(M): i1, g1 = k.buf(40), k.buf(40); k('nano_route', 16, 16, k.buf(pr[r, 768:]), bias, i1, g1, 10, 3.16, 512); assert (k.read(i1, 10, np.uint32) == got[0][r]).all() and (k.read(g1, 10) == got[1][r]).all()
    pr = rng.normal(size=(M, 4752)).astype(np.float32); w, b = k.buf(rng.normal(size=128)), k.buf(rng.normal(size=128)); one, many, t, u = k.buf(64 * 256), k.buf(64 * 256), k.buf(512), k.buf(512); k.put(s.pr, pr); k('pre_ix_key', (16, M), (16, 1), s.pr, w, b, many, 1e-6, 5, 4752, 4096)
    for r in range(M): k.put(t, pr[r, 4608:4736]); k('nano_layernorm', 256, 256, t, w, b, u, 128, 1e-6); k('nano_ix_put', 128, 64, u, one, 5 + r)
    x, y = k.read(many, 64 * 128, H).astype(np.float32), k.read(one, 64 * 128, H).astype(np.float32); assert ((x != 0) == (y != 0)).all() and abs(x - y).max() < 2e-3; print(f'Router im Abstand 1280 bitgleich zum Decode, Indexschlüssel ab Position 5 höchstens {abs(x - y).max():.1e} daneben')
def art(half):
    """Bitgleichheit der FP32-Teile mit dem Decode, Pack-Formate, Kacheln über 256 Zeilen, Attention über 2048 Positionen."""
    rng = np.random.default_rng(3); T = 40; s = Pre(half, T, 5200); k = s.c; f = lambda n: k.buf(4 * n)
    # DeltaProduct: 40 Zeilen am Stück und geteilt gegen 40 Decode-Schritte
    pr = rng.normal(size=(T, 18528)).astype(np.float32); cw = k.buf(rng.normal(size=(16896, 4)) * .5); dt, a, w = k.buf(rng.normal(size=24)), k.buf(-np.abs(rng.normal(size=24)) * .1), k.buf(rng.normal(size=1536)); hist, S, co, o, y = f(12 * 16896), f(24 * 8192), f(16896), f(1536), f(1536); want = []; dec = []
    for t in range(T):
        p = k.buf(pr[t, :16896]); al, be, ga = k.buf(pr[t, 18432:18456]), k.buf(pr[t, 18456:]), k.buf(pr[t, 16896:18432])
        k('nano_dp_conv', 16896, 64, p, cw, hist, co, t); k('nano_dp_unit', 96 * 16, 64, co); k('nano_dp_step', 384 * 16, 64, S, co, al, dt, a, be, o, 0, 0, 1, 24, 72); dec.append(k.read(o, 1536)); k('nano_dp_out', 24 * 16, 64, o, ga, w, y, 1e-5, 1536); want.append(k.read(y, 1536)); k.free(p, al, be, ga)
    ring = lambda b: k.read(b, 12 * 16896).reshape(12, -1)[[(T - j) % 12 for j in (1, 2, 3)]]   # nur diese drei Zeilen liest noch jemand
    for cut in ([(0, T)], [(0, 1), (1, 3), (3, 20), (20, T)]):
        h2, S2 = f(12 * 16896), f(24 * 8192); got = []; go = []
        for p, q in cut:
            M = q - p; k.put(s.pr, pr[p:q]); k('pre_dp_mix', (132 * 16, M), (16, 1), s.pr, cw, h2, s.co, p); k('pre_dp_hist', (16896, min(M, 3)), (16, 1), s.pr, h2, p, M); k('pre_dp_step', 768 * 16, 64, S2, s.co, s.pr, dt, a, s.o, M); go.append(k.read(s.o, M * 1536).reshape(M, 1536))
            k('pre_dp_out', (24 * 16, M), (16, 1), s.o, s.pr, w, s.sa, 1e-5); m8 = up(M, 8); got.append(k.read(s.sa, m8 * 1536, H).reshape(m8 // 8, 96, 8, 16).transpose(0, 2, 1, 3).reshape(m8, 1536)[:M])
        assert (np.concatenate(go) == np.stack(dec)).all() and (k.read(S, 24 * 8192) == k.read(S2, 24 * 8192)).all() and (ring(hist) == ring(h2)).all(); assert (np.concatenate(got) == np.stack(want).astype(H)).all()
    print('DeltaProduct: Ausgabe, Zustand und Faltungsring bitgleich zum Decode, auch geteilt')
    # Schreiben der Ströme mit den nächsten Normen gegen Schreiben und danach einzeln pre_norm
    M = 21; s.m = type('m', (), {'eps': 1e-5}); r = lambda *z: rng.normal(size=z); X0 = r(M, 3, 3072); mix, wr, c1, c2, w1, w2 = (k.buf(v) for v in (r(3), r(3), r(3), r(3), r(3072), r(3072))); y1, y2 = k.buf(r(M, 3072)), k.buf(r(M, 3072)); size = up(M, 8) * 3072
    for two in (0, 1):
        res = []
        for outs in (0, 2):
            X = k.buf(X0); a1, a2 = k.buf(np.zeros(size), H), k.buf(np.zeros(size), H); k('pre_hc_write', (256, M), (256, 1), X, mix, wr, y1, y2, two, c1, w1, a1, c2, w2, a2, outs, 1e-5, 3072)
            if not outs: s.norm(X, c1, w1, a1, s.x, 3, 3072, M); s.norm(X, c2, w2, a2, s.x, 3, 3072, M)
            res.append([k.read(X, M * 9216), k.read(a1, size, H), k.read(a2, size, H)])
        assert all((p == q).all() for p, q in zip(*res)) and res[0][1].any()
        want = np.einsum('s,rsd->rsd', k.read(mix, 3), X0) + np.einsum('s,rd->rsd', k.read(wr, 3), k.read(y1, M * 3072).reshape(M, -1) + two * k.read(y2, M * 3072).reshape(M, -1)); assert rows_err(res[0][0].reshape(M, -1), want.reshape(M, -1)) < 1e-5
    print('Ströme schreiben: nächste Normen gleich dabei bitgleich zu einzeln')
    # Kacheln: 600 Zeilen für einen Experten, 1 für den anderen, gegen die Dekodierung der Referenz
    raw = {}; W = {}
    for n, (a_, b_) in {'up': (4096, 768), 'dn': (768, 4096)}.items():
        for e in range(2): z = rng.integers(0, 256, (a_ * b_ // 32, 17), np.uint8); z[:, 0] = rng.integers(112, 121, len(z)); raw[n, e] = N.split_mx(z, a_, b_); W[n, e] = R.deq(z.ravel(), 39).reshape(a_, b_)
    size = 768 * 4096 // 32 * 17; off = up(2 * size, 64); pool = np.zeros(2 * off, np.uint8)
    for e in range(2): pool[e * off:e * off + size] = raw['up', e]; pool[e * off + size:e * off + 2 * size] = raw['dn', e]
    x = rng.normal(size=(61, 768)).astype(np.float32); own = np.full(610, 1); own[[7]] = 0; slot = []; tiles = []
    for e in (1, 0):
        who = np.flatnonzero(own == e)
        for j in range(0, len(who), 256): p = who[j:j + 256]; tiles.append((e * off // 64, len(slot) // 8, len(p), 0)); slot += list(p) + [0xffffffff] * (-len(p) % 8)
    nb = len(slot) // 8; sl, tl, po, xb = k.buf(slot, np.uint32), k.buf(np.array(tiles), np.uint32), k.buf(pool, np.uint8), k.buf(x); a_, mid, out = k.buf(nb * 8 * 1536), k.buf(nb * 8 * 8192), k.buf(np.full(611 * 768, 7.)); k('pre_pack_tiles', (768, nb), (16, 1), xb, a_, sl, 768, 768)
    k('pre_tiles_mx', (512 * 64, len(tiles)), (512, 1), a_, po, tl, sl, mid, out, 4096, 768, 0, 0, (32768,)); k('pre_tiles_mx', (512 * 12, len(tiles)), (512, 1), mid, po, tl, sl, mid, out, 768, 4096, size, 1, (32768,)); got = k.read(out, 611 * 768).reshape(611, 768); e = 0
    act = lambda v: np.square(16 * np.tanh(np.maximum(v, 0) / 16))
    for i in (1, 0): r = np.flatnonzero(own == i); xh = x[r // 10].astype(H).astype(np.float64); y_ = act(xh @ W['up', i].T).astype(H).astype(np.float64) @ W['dn', i].T; e = max(e, rows_err(got[r], y_))
    assert e < 1e-3 and (got[610] == 7).all(); print(f'Experten: Kacheln {[t[2] for t in tiles]} Zeilen, Fehler {e:.1e}, nichts daneben geschrieben')
    # Attention und Index: zufällige Schlüssel, Zeilen um die Grenze 2048 und weit dahinter
    n = 5100; (pk, ks), (pv, vs) = [N.kv_pack(rng.normal(size=(n, 256)), half) for _ in 'kv']; ik = rng.normal(size=(up(n, 16), 128)).astype(np.float32); ik = ik.astype(H).astype(np.float32); kb, vb = k.buf(pk, pk.dtype), k.buf(pv, pv.dtype); ib = k.buf(ik.reshape(-1, 16, 128).transpose(0, 2, 1), H)
    for pos, M in ((0, 40), (2030, 40), (5061, 39)):
        pr = rng.normal(size=(M, 4752)).astype(np.float32); pr[:, :4096] *= 3; q = rng.normal(size=(M, 512)).astype(np.float32); k.put(s.pr, pr); k.put(s.q, q); s.pack(s.q, s.sa, 4 * M, 128); np_ = up(pos + M, 16)
        k('pre_ix_score', (np_, up(M, 8) // 8), (16, 1), s.sa, ib, s.pr, s.score, M, pos, s.rows); k('nano_ix_top', (1024, M), (1024, 1), s.score, s.sel, pos + 1, 2048, s.rows, (4096,)); k('pre_attn', (1024, M), (1024, 1), s.pr, kb, vb, s.sel, s.a, pos, 2048, 0, (65536,), (8192,), (4096,))
        sc = k.read(s.score, M * s.rows).reshape(M, s.rows); ids = k.read(s.sel, M * 2048, np.uint32).reshape(M, 2048); m8 = up(M, 8); got = k.read(s.a, m8 * 4096, H).reshape(m8 // 8, 256, 8, 16).transpose(0, 2, 1, 3).reshape(m8, 4096); e = e2 = 0; diff = 0
        for r in range(M):
            c = pos + r + 1; ref = (np.maximum(np.einsum('hd,ud->hu', q[r].reshape(4, 128).astype(np.float64), ik[:c]), 0) * pr[r, 4736:4740, None]).sum(0); assert np.isneginf(sc[r, c:np_]).all(); e2 = max(e2, abs(sc[r, :c] - ref).max() / abs(ref).max())
            use = np.arange(c) if c <= 2048 else ids[r]; assert (use == np.sort(np.argsort(-sc[r, :c], kind='stable')[:2048])).all(); diff = max(diff, len(np.setdiff1d(use, np.argsort(-ref, kind='stable')[:2048])))
            p = pr[r, :4096].reshape(16, 256).astype(np.float64) @ ks[use].astype(np.float64).T / 16; p = np.exp(p - p.max(1, keepdims=True)); e = max(e, rel(got[r], (p / p.sum(1, keepdims=True) @ vs[use]).ravel()))
        assert e < 5e-3 and e2 < 5e-3; print(f'Attention ab Position {pos}, {M} Zeilen: Fehler {e:.1e}, Index {e2:.1e}, höchstens {diff} von 2048 Zeilen anders gewählt als in FP64')
def long(half, path, T=2300, part=512):
    """Schicht 3 über 2048 Positionen mit echtem Text: Prefill gegen Referenz, Eingang aus Schicht 0 bis 2 der Referenz."""
    s = Pre(half, part, T); s.open(N.GGUF); x = N.text_input(s.f, s.m, path, T); want = s.m.attn(3, x); got = []
    for p in range(0, T, part): q = min(T, p + part); s.c.put(s.xa, packed(x[p:q]), H); s.c.put(s.x, x[p:q]); s.attn(3, s.xa, s.x, s.y, p, q - p); got.append(s.c.read(s.y, (q - p) * 3072).reshape(-1, 3072))
    e = np.array([rel(a, w) for a, w in zip(np.concatenate(got), want)]); print(f'Schicht 3, {T} Token in Abschnitten zu {part}: bis 2048 höchstens {e[:2048].max():.1e}, darüber {e[2048:].max():.1e}, Median {np.median(e):.1e}'); assert e.max() < 5e-3
if __name__ == '__main__':
    a = sys.argv; half = N.FMT(a); v = lambda n, d=None: a[a.index(n) + 1] if n in a else d
    if '--kunst' in a: art(half)
    elif '--uebergabe' in a: handover(half)
    elif '--formate' in a: formats(half)
    elif '--mtp' in a: mtp(half)
    elif '--kette' in a: chain(half)
    elif '--lang' in a: long(half, v('--lang'))
    elif '--text' in a: text(half, v('--text'), int(v('--zeilen', '96')))
    else: layers(half, [int(i) for i in v('--schichten', '0,2,3').split(',')], int(v('--zeilen', '12')))
