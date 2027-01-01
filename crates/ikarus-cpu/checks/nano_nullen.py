#!/usr/bin/env python3
"""Echte Expertengewichte und Eingaben von Nano für `examples/nano_nullen.rs`. Rechnet die CPU-Referenz, braucht keine Karte.
Aufruf: nano_nullen.py TEXT TOKEN ZIEL. Datei je Experte: u32 Tokenzahl, up, down (je `nano::BYTES`), Eingaben [Token][768] verschränkt."""
import sys, struct, importlib.util
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.dont_write_bytecode = True
here = Path(__file__).resolve().parent
import numpy as np
s = importlib.util.spec_from_file_location('nano_decode', here.parents[1] / 'ikarus-decode/checks/nano_cpu.py'); N = importlib.util.module_from_spec(s); s.loader.exec_module(N)
R = N.R; K, F = 768, 4096; size = K * F // 32 * 17
g = R.Gguf(N.GGUF); tk = N.turn(np.arange(K)); out = open(sys.argv[3], 'wb'); moe = [b for b in range(200) if f'blk.{b}.ffn_up_exps.weight' in g.t]
keep = moe[::4]
class Model(R.Model):
    def moe(s, b, x, xs):
        if b in keep:
            w = lambda n: s.w(b, n); r = xs if s.v.get('short') != 'off' else x
            lo = r @ w('ffn_gate_inp.weight').T; sc = R.sig(lo); rank = (sc if s.space == 'score' else lo) + w('exp_probs_b.bias')
            ids = np.argsort(-rank, 1, kind='stable')[:, :s.top]; z = (r @ w('ffn_latent_down.weight').T).astype(np.float32)
            t = np.empty_like(z); t[:, tk] = z
            for e in np.unique(ids)[::12]:
                rows = np.nonzero((ids == e).any(1))[0][:4]
                out.write(struct.pack('<I', len(rows)))
                for n, a, c in (('up', F, K), ('down', K, F)): out.write(N.split_mx(g.roh(f'blk.{b}.ffn_{n}_exps.weight', int(e) * size, size), a, c).tobytes())
                out.write(t[rows].tobytes())
        return super().moe(b, x, xs)
def encode(text, most):   # gierig der längste Treffer, kein BPE: reicht zum Messen
    ix = {t: i for i, t in enumerate(g.kv['tokenizer.ggml.tokens'])}; keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in keep]; sign = {b: chr(b) for b in keep} | {b: chr(256 + i) for i, b in enumerate(rest)}
    t = ''.join(sign[b] for b in text.encode()); ids, i = [1], 0
    while i < len(t) and len(ids) <= most:
        j = next((j for j in range(min(len(t), i + 24), i, -1) if t[i:j].encode() in ix), None)
        if j: ids.append(ix[t[i:j].encode()])
        i = j or i + 1
    return ids
R.POOL = ThreadPoolExecutor(6)
m = Model(g, {}); m.pool = ThreadPoolExecutor(6); m.trunk(encode(Path(sys.argv[1]).read_text(), int(sys.argv[2])))
