"""Draft-Vokabular für den MTP-Kopf: Abdeckung messen und um häufige Token eines Textkorpus erweitern.

Aufruf:
  draft_vocab.py cover <tokenizer-dir> <vocab.bin>[,<vocab.bin>...] <text|ids.txt>...
      Anteil der Token je Text, die in der Teilmenge liegen (ids.txt: kommagetrennte IDs, sonst Text).
  draft_vocab.py build <tokenizer-dir> <basis.bin> <aus.bin> <min-anteil> <korpus-liste.txt>
      Basis ∪ Token des Korpus (Dateiliste, eine Datei je Zeile; *.ids = Token-IDs je Zeile), die mindestens <min-anteil> aller Korpus-Token
      ausmachen; sortiert, int32 little endian wie XeStratas draft_vocab.bin.
Tokenisierung: Byte-BPE nach tokenizer.json/vocab.json/merges.txt (Qwen4-Pretokenizer), wie die Prüf-Prompts.
"""
import collections, functools, json, multiprocessing as mp, os, sys
import numpy as np, regex

T = sys.argv[2]
tj = json.load(open(T + '/tokenizer.json')); vocab = json.load(open(T + '/vocab.json'))
ranks = {tuple(l.rstrip('\n').split(' ')): i for i, l in enumerate(open(T + '/merges.txt', encoding='utf8'))
         if l.strip() and not l.startswith('#')}
bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
for b in range(256):
    if b not in bs: bs.append(b); cs.append(256 + n); n += 1
b2u = {b: chr(c) for b, c in zip(bs, cs)}
pat = regex.compile(tj['pre_pattern'])

@functools.lru_cache(maxsize=1 << 20)
def bpe(w):
    if w in vocab: return (vocab[w],)
    parts = list(w)
    while len(parts) > 1:
        best = min(((ranks.get((parts[i], parts[i + 1]), 1 << 30), i) for i in range(len(parts) - 1)))
        if best[0] == 1 << 30: break
        i = best[1]; parts = parts[:i] + [parts[i] + parts[i + 1]] + parts[i + 2:]
    return tuple(vocab[p] for p in parts)

def encode(text):
    out = []
    for piece in pat.findall(text):
        out += bpe(''.join(b2u[b] for b in piece.encode('utf8')))
    return out

def count_file(path):
    # *.ids: je Zeile kommagetrennte Token-IDs (etwa Modellausgaben aus examples/gen_ids), sonst Text.
    try: text = open(path, encoding='utf8', errors='ignore').read()
    except OSError: return collections.Counter()
    if path.endswith('.ids'): return collections.Counter(int(x) for x in text.replace('\n', ',').split(',') if x.strip())
    return collections.Counter(encode(text))

def load_ids(p):
    s = open(p).read().strip()
    if s and all(c.isdigit() or c in ', \n' for c in s): return [int(x) for x in s.replace('\n', ',').split(',') if x.strip()]
    return encode(s)

def main():
    cmd = sys.argv[1]
    if cmd == 'cover':
        sets = [(os.path.basename(p), set(np.fromfile(p, dtype='<i4').tolist())) for p in sys.argv[3].split(',')]
        print('Text'.ljust(28), 'Token', *[n.ljust(22) for n, _ in sets])
        for p in sys.argv[4:]:
            ids = load_ids(p)
            row = [f'{sum(i in s for i in ids) / len(ids) * 100:6.2f} % ({len(s)})'.ljust(22) for _, s in sets]
            print(os.path.basename(p)[:28].ljust(28), str(len(ids)).rjust(5), *row)
    elif cmd == 'build':
        base, out, frac, lst = sys.argv[3], sys.argv[4], float(sys.argv[5]), sys.argv[6]
        files = [l.strip() for l in open(lst) if l.strip()]
        total = collections.Counter()
        with mp.Pool(min(16, os.cpu_count())) as pool:
            for c in pool.imap_unordered(count_file, files, chunksize=16): total.update(c)
        n = sum(total.values())
        b = set(np.fromfile(base, dtype='<i4').tolist())
        add = sorted(t for t, c in total.items() if t not in b and c / n >= frac)
        cov0 = sum(c for t, c in total.items() if t in b) / n
        cov1 = cov0 + sum(total[t] for t in add) / n
        v = np.array(sorted(b | set(add)), dtype='<i4'); v.tofile(out)
        print(f'Korpus {len(files)} Dateien, {n} Token, {len(total)} verschiedene; Basis {len(b)} deckt {cov0 * 100:.2f} %, '
              f'+{len(add)} Token (Anteil ≥ {frac:g}) → {len(v)} decken {cov1 * 100:.2f} %')

if __name__ == '__main__': main()
