#!/usr/bin/env python3
"""Mistral 5 Nano, MTP: Vorschlagen, Prüfen und Zurücknehmen mit kernels/nano.cl auf der CPU-Laufzeit. Keine GPU.
Aufruf: nano_mtp.py [--half | --i4] --gleich | --lauf DATEI [--prompt N, sonst ganz] [--neu N] [--tiefe D]
  --gleich   Prüfen von zwei bis vier Zeilen bitgleich zu Einzelschritten, Zurücknehmen, danach weiterrechnen
  --lauf     Text fortsetzen, mit und ohne Vorschläge, Trefferquote je Tiefe"""
import sys, os, json, time, ctypes as c
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, nano_cpu as N
from nano_cpu import R, up, SZ, P, U, I, L, ck
SLOTS = 5; NONE = 0xffffffff; V = 262144

class Spec(N.Net):
    def __init__(s, half, rows):
        super().__init__(half, rows); f = lambda n: s.c.buf(4 * n); T = 4
        s.X, s.H, s.x, s.xs, s.xb, s.y, s.z = f(T * 9216), f(T * 3072), f(T * 3072), f(T * 3072), f(T * 3072), f(T * 3072), f(T * 12288); s.a, s.b, s.pr, s.co = f(T * 4096), f(T * 4096), f(T * 16896), f(T * 16896)
        s.ids, s.gw, s.eh, s.eo = f(T * 10), f(T * 10), f(T * 40960), f(T * 7680); s.sel, s.sc, s.score = f(T * 2048), f(T * s.rows), f(T * 16 * 2056); s.lo, s.best, s.two = f(T * V), f(T * 4), f(T * 6144); s.cur = 0; s.pos = 0; s.hit = []
    def at(s, b, off):
        """Teilpuffer ab off Byte, steht für den Zeiger mit Versatz in der Engine."""
        n = SZ(); ck(L.clGetMemObjectInfo(b, 0x1102, SZ(8), c.byref(n), None)); r = (SZ * 2)(off, n.value - off); e = I(); v = P(L.clCreateSubBuffer(b, c.c_ulong(1), 0x1220, r, c.byref(e))); ck(e.value, 'Teilpuffer'); return v
    def gemv(s, n, x, y, act=0, T=1, ys=None, off=0):
        d, t, _ = s.g.t[n]; o = s.at(y, off * 4) if off else y; a = (s.w(n), x, o, d[1], d[0])
        if t == 8: s.c('nano_gemv_q8' + ('' if T == 1 else f'_{T}'), up(d[1] // 2, 4) * 16, 64, *a, act, ys or d[1])
        else: s.c('nano_gemv_b16' + ('' if T == 1 else f'_{T}'), d[1] * 64, 64, *a, ys or d[1])
        if off: s.c.free(o)
    def rms(s, X, coef, w, out, S, D, T=1, cs=0, os_=None, off=0):
        o = s.at(out, off * 4) if off else out; s.c('nano_rms', (256, T), (256, 1), X, coef, w, o, S, D, float(s.m.eps), cs, os_ or D)
        if off: s.c.free(o)
    def state(s, b):
        if b not in s.st:
            r = s.rows; s.st[b] = [s.c.buf(N.kv_bytes(r, s.half)), s.c.buf(N.kv_bytes(r, s.half)), s.c.buf(r * 256)] if s.m.kvh[b] else [s.c.buf(4 * 12 * 16896), s.c.buf(4 * SLOTS * 24 * 8192)]
        return s.st[b]
    def dp(s, b, T):
        B = f'blk.{b}.'; hist, S = s.state(b); k = s.c; at = 0
        for q, n in (('q', 3072), ('k', 9216), ('v', 4608)): s.gemv(f'{B}attn_{q}.weight', s.x, s.pr, 0, T, 16896, at); at += n
        s.gemv(B + 'ssm_alpha.weight', s.x, s.a, 0, T); s.gemv(B + 'ssm_beta.weight', s.x, s.b, 0, T)
        k('nano_dp_conv', (16896, T), (64, 1), s.pr, s.w(B + 'ssm_conv1d.weight'), hist, s.co, s.pos); k('nano_dp_unit', (96 * 16, T), (64, 1), s.co)
        targets = sum(((s.cur + 1 + j) % SLOTS) << (4 * j) for j in range(T))
        k('nano_dp_step', 384 * 16, 64, S, s.co, s.a, s.w(B + 'ssm_dt.bias'), s.w(B + 'ssm_a.weight'), s.b, s.z, s.cur, targets, T, 24, 72)
        s.gemv(B + 'attn_gate.weight', s.x, s.a, 0, T); k('nano_dp_out', (24 * 16, T), (16, 1), s.z, s.a, s.w(B + 'ssm_norm.weight'), s.b, float(s.m.eps), 1536); s.gemv(B + 'attn_output.weight', s.b, s.y, 0, T)
    def keys(s, b, pos, T):
        """K, V und Indexschlüssel ablegen. Mehr braucht der MTP-Block für bestätigte Token nicht."""
        B = f'blk.{b}.'; ks, vs, ix = s.state(b); k = s.c; I_ = B + 'indexer.'
        s.gemv(B + 'attn_k.weight', s.x, s.a, 0, T); s.gemv(B + 'attn_v.weight', s.x, s.b, 0, T); k('nano_kv_put', (32, T), (16, 1), s.a, s.b, ks, vs, pos)
        s.gemv(I_ + 'attn_k.weight', s.x, s.a, 0, T); k('nano_layernorm', (256, T), (256, 1), s.a, s.w(I_ + 'k_norm.weight'), s.w(I_ + 'k_norm.bias'), s.b, 128, float(s.m.leps)); k('nano_ix_put', (128, T), (64, 1), s.b, ix, pos)
    def attn(s, b, pos, T, top=2048):
        s.keys(b, pos, T); B = f'blk.{b}.'; ks, vs, ix = s.state(b); k = s.c; I_ = B + 'indexer.'; n = pos + T
        if n > top:
            k('nano_layernorm', (256, T), (256, 1), s.x, s.w(I_ + 'q_norm.weight'), s.w(I_ + 'q_norm.bias'), s.z, 3072, float(s.m.leps)); s.gemv(I_ + 'attn_q_b.weight', s.z, s.a, 0, T); s.gemv(I_ + 'proj.weight', s.x, s.b, 0, T); k('nano_ix_score', up(n, 16), 16, s.a, ix, s.b, s.sc, s.rows, T, 4)
        k('nano_ix_top', (1024, T), (1024, 1), s.sc, s.sel, pos + 1, top, s.rows, (4096,)); s.gemv(B + 'attn_q.weight', s.x, s.a, 0, T); k('nano_q_turn', (4096, T), (64, 1), s.a, s.b, 4096)
        k('nano_attn_score', (up(min(n, top), 8) * 2, T), (16, 1), s.b, ks, s.sel, s.score, pos + 1, top); k('nano_attn_out', (16384, T), (1024, 1), s.score, vs, s.sel, s.a, pos + 1, top, (64 * 272 * 4,)); s.gemv(B + 'attn_output.weight', s.a, s.y, 0, T)
    def moe(s, b, T):
        B = f'blk.{b}.'; k = s.c; size = 768 * 4096 // 32 * 17
        s.gemv(B + 'ffn_gate_inp.weight', s.xs, s.a, 0, T); k('nano_route', (16, T), (16, 1), s.a, s.w(B + 'exp_probs_b.bias'), s.ids, s.gw, 10, float(s.m.sc), 512); s.gemv(B + 'ffn_latent_down.weight', s.xs, s.b, 2, T)
        ids = k.read(s.ids, 10 * T, np.uint32); uq = np.unique(ids)[::-1]; n = len(uq); s.hit.append((T, n)); who = np.full((n, 4), NONE, np.uint32)
        for i, e in enumerate(uq): w = np.flatnonzero(ids == e); who[i, :len(w)] = w
        pool = np.concatenate([N.split_mx(s.g.roh(f'{B}ffn_{d}_exps.weight', int(e) * size, size), *((4096, 768) if d == 'up' else (768, 4096))) for e in uq for d in ('up', 'down')]); pool = k.buf(pool, np.uint8); au, ad = [2 * size * np.arange(n) + z for z in (0, size)]; name = 'nano_gemv_mx' + ('' if T == 1 else '_4')
        N.mx(k, name, pool, au, who, s.b, s.eh, 4096, 768, 0); N.mx(k, name, pool, ad, who, s.eh, s.eo, 768, 4096, 1); k.free(pool)
        s.rms(s.eo, s.gw, s.w(B + 'ffn_routed_norm.weight'), s.a, 10, 768, T, 10); s.gemv(B + 'ffn_latent_up.weight', s.a, s.y, 0, T); s.gemv(B + 'ffn_up_shexp.weight', s.x, s.z, 1, T); s.gemv(B + 'ffn_down_shexp.weight', s.z, s.b, 0, T); k('nano_add', (3072, T), (64, 1), s.y, s.b)
    def emb(s, toks): d, t, _ = s.g.t['token_embd.weight']; rb = d[0] // 32 * 34; return np.stack([R.deq(s.g.roh('token_embd.weight', int(i) * rb, rb), t) for i in toks])
    def verify(s, toks):
        """Rechnet die Token ab der bestätigten Position. Gibt je Zeile (Token, Logit, Wahrscheinlichkeit). Danach keep(n)."""
        g, T = s.g, len(toks); s.c.put(s.X, np.repeat(s.emb(toks)[:, None], 3, 1))
        for b in range(s.m.n - s.m.mtp):
            B = f'blk.{b}.'
            if B + 'hc_moe_read.weight' in g: s.rms(s.X, s.w(B + 'hc_moe_read.weight'), s.w(B + 'ffn_pre_exp_norm.weight'), s.xs, 3, 3072, T)
            for site in ('attn', 'ffn'):
                H = f'{B}hc_{site}_'
                if H + 'read.weight' not in g: continue
                s.rms(s.X, s.w(H + 'read.weight'), s.w(f'{B}{site}_norm.weight'), s.x, 3, 3072, T)
                if site == 'attn': s.attn(b, s.pos, T) if s.m.kvh[b] else s.dp(b, T)
                elif s.m.ef[b]: s.moe(b, T)
                else: s.gemv(B + 'ffn_up.weight', s.x, s.z, 1, T); s.gemv(B + 'ffn_down.weight', s.z, s.y, 0, T)
                if H + 'd' not in s.t: s.t[H + 'd'] = s.c.buf(np.diag(g.get(H + 'mix.weight')))
                s.c('nano_hc_write', (3072, T), (64, 1), s.X, s.t[H + 'd'], s.w(H + 'write.weight'), s.y, 3, 3072)
        s.rms(s.X, s.w('hc_head_read.weight'), s.w('output_norm.weight'), s.H, 3, 3072, T); s.gemv('output.weight', s.H, s.lo, 0, T); return s.top(T)
    def top(s, T): s.c('nano_top1', (1024, T), (1024, 1), s.lo, s.best, V); v = s.c.read(s.best, 4 * T).reshape(T, 4); return [(int(i), float(l), float(p)) for i, l, p in zip(v[:, 0].copy().view(np.uint32), v[:, 1], v[:, 2])]
    def keep(s, n): s.pos += n; s.cur = (s.cur + n) % SLOTS
    # MTP-Block. Zeile p gehört zu Zustand h[p] und Token p + 1.
    def mtp_in(s, h, toks):
        T = len(toks); b = s.m.n - 1; B = f'blk.{b}.nextn.'; s.c.put(s.xb, s.emb(toks)); s.rms(s.xb, s.one, s.w(B + 'enorm.weight'), s.two, 1, 3072, T, 0, 6144); s.rms(h, s.one, s.w(B + 'hnorm.weight'), s.two, 1, 3072, T, 0, 6144, 3072)
        s.gemv(B + 'eh_proj.weight', s.two, s.X, 0, T); s.rms(s.X, s.one, s.w(f'blk.{b}.attn_norm.weight'), s.x, 1, 3072, T)
    def commit(s, h, toks, pos): s.mtp_in(h, toks); s.keys(s.m.n - 1, pos, len(toks))
    def draft(s, h, tok, pos):
        b = s.m.n - 1; B = f'blk.{b}.'; k = s.c; s.mtp_in(h, [tok]); s.rms(s.X, s.one, s.w(B + 'ffn_pre_exp_norm.weight'), s.xs, 1, 3072); s.attn(b, pos, 1); k('nano_add', 3072, 64, s.X, s.y)
        s.rms(s.X, s.one, s.w(B + 'ffn_norm.weight'), s.x, 1, 3072); s.moe(b, 1); k('nano_add', 3072, 64, s.X, s.y); s.rms(s.X, s.one, s.w(B + 'nextn.shared_head_norm.weight'), s.h, 1, 3072); s.gemv('output.weight', s.h, s.lo); return s.top(1)[0]
    def round(s, last, depth):
        """Eine Runde: last ist bestätigt, aber noch nicht gerechnet. Gibt die neuen Token, die Vorschläge und die Zahl der Treffer."""
        p = s.pos - 1; d = []; h = s.h0; s.h = s.h1; t = last
        for i in range(depth): t, _, q = s.draft(h, t, p + i); d.append((t, q)); h = s.h
        v = s.verify([last] + [t for t, _ in d]); n = 0
        while n < depth and v[n][0] == d[n][0]: n += 1
        if n: s.commit(s.H, [t for t, _ in d[:n]], p + 1)
        s.c.put(s.h0, s.c.read(s.H, 3072, at=n * 12288)); s.keep(n + 1); return [x[0] for x in v[:n + 1]], d, n
    def start(s, ids):
        """Prompt in Stücken zu vier Zeilen, dazu K und V des MTP-Blocks."""
        s.h0, s.h1 = s.c.buf(12288), s.c.buf(12288); all_h = []
        for i in range(0, len(ids), 4): t = ids[i:i + 4]; v = s.verify(t); all_h.append(s.c.read(s.H, len(t) * 3072)); s.keep(len(t))
        hs = np.concatenate(all_h).reshape(-1, 3072); f = s.c.buf(4 * 12288)
        for i in range(0, len(ids) - 1, 4): t = ids[i + 1:i + 5]; s.c.put(f, hs[i:i + len(t)]); s.commit(f, t, i)
        s.c.put(s.h0, hs[-1]); return v[-1][0]
    def snap(s):
        """Alles, was für weitere Zeilen zählt, in Reihenfolge der Positionen."""
        out = []
        for b, z in sorted(s.st.items()):
            if s.m.kvh[b]: ix = s.c.read(z[2], s.rows * 128, np.uint16).reshape(-1, 128, 16).transpose(0, 2, 1).reshape(-1, 128)[:s.pos]; out += [*(N.kv_get(s.c.read(z[j], N.kv_bytes(s.rows, s.half), np.uint8), s.pos, s.half) for j in (0, 1)), ix]
            else: h = s.c.read(z[0], 12 * 16896, np.uint32).reshape(12, 16896); out += [h[[(s.pos - j) % 12 for j in (1, 2, 3) if j <= s.pos]], s.c.read(z[1], 24 * 8192, np.uint32, at=s.cur * 4 * 24 * 8192)]
        return out
same = lambda a, b: len(a) == len(b) and all((x == y).all() for x, y in zip(a, b))

def equal(half):
    ids = N.IDS() + [1032, 5000, 77]; one = Spec(half, 64); one.open(N.GGUF); t0 = time.time(); logits, snaps = [], []
    for t in ids: one.verify([t]); logits.append(one.c.read(one.lo, V)); one.keep(1); snaps.append(one.snap())
    print(f'{len(ids)} Einzelschritte, {time.time() - t0:.0f}s, Fortsetzung {one.g.kv['tokenizer.ggml.tokens'][logits[5].argmax()].decode()} {logits[5].max():.3f}', flush=True)
    m = one; s = Spec(half, 64); s.g, s.m, s.t = m.g, m.m, {}
    # Fenster 2, 4 mit nur zwei behaltenen, 3 mit einer, 4 ganz: jede Größe und jedes Zurücknehmen auf falsche Token
    for good, bad, n in ((2, 0, 2), (2, 2, 2), (1, 2, 1), (4, 0, 4)):
        t = ids[s.pos:s.pos + good] + [31337, 4242][:bad]; s.verify(t); lo = s.c.read(s.lo, len(t) * V).reshape(-1, V)
        eq = [(lo[r] == logits[s.pos + r]).all() for r in range(good)]; p = s.pos; s.keep(n); st = same(s.snap(), snaps[s.pos - 1]); print(f'  ab Position {p}: {len(t)} Zeilen, {n} behalten, Logits bitgleich {all(eq)}, Zustand, Ring, KV und Index bitgleich {st}', flush=True); assert all(eq) and st
def run(half, path, prompt, new, depth):
    ids = N.text_ids(R.Gguf(N.GGUF), path, prompt); prompt = len(ids); s = Spec(half, up(prompt + new + 8, 16)); s.open(N.GGUF); last = s.start(ids); out = [last]; hits = []; P_ = []; t0 = time.time(); s.hit = []
    while len(out) < new: got, d, n = s.round(out[-1], depth); out += got; hits.append(n); P_ += [(i, q, i < n) for i, (_, q) in enumerate(d) if i <= n]
    trunk = [n for T, n in s.hit if T == depth + 1]; t1 = time.time(); p = s; p.pos = p.cur = 0; s.c.free(*[z for q in s.st.values() for z in q]); p.st = {}
    for i in range(0, prompt, 4): v = p.verify(ids[i:i + 4]); p.keep(len(ids[i:i + 4]))
    plain = [v[-1][0]]
    while len(plain) < new: plain.append(p.verify([plain[-1]])[0][0]); p.keep(1)
    h = np.array(hits); tk = s.g.kv['tokenizer.ggml.tokens']; ok = plain[:new] == out[:new]
    print(json.dumps({'text': os.path.basename(path), 'prompt': prompt, 'gleich': ok, 'runden': len(h), 'je_runde': round(float((h + 1).mean()), 2), 'treffer': [f'{int((h > i).sum())}/{int((h >= i).sum())}' for i in range(depth)], 'experten_je_schicht': round(float(np.mean(trunk)), 1), 's': [round(t1 - t0), round(time.time() - t1)], 'p': [(i, round(q, 3), int(o)) for i, q, o in P_], 'ausgabe': ''.join(tk[i].decode('utf8', 'replace') for i in out)}, ensure_ascii=False)); assert ok
if __name__ == '__main__':
    a = sys.argv; half = N.FMT(a); v = lambda n, d: a[a.index(n) + 1] if n in a else d
    if '--lauf' in a: run(half, v('--lauf', ''), int(v('--prompt', 0)), int(v('--neu', 24)), int(v('--tiefe', 3)))
    else: equal(half)
