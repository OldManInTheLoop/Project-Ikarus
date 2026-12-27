# Minimaler Byte-BPE (Qwen4-Pretokenizer aus tokenizer.json) nur für Prüf-Prompts.
import json, sys, regex
T = sys.argv[1]
tj = json.load(open(T + '/tokenizer.json')); vocab = json.load(open(T + '/vocab.json'))
ranks = {tuple(l.rstrip('\n').split(' ')): i for i, l in enumerate(open(T + '/merges.txt', encoding='utf8')) if l.strip() and not l.startswith('#')}
bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
for b in range(256):
    if b not in bs: bs.append(b); cs.append(256 + n); n += 1
b2u = {b: chr(c) for b, c in zip(bs, cs)}
pat = regex.compile(tj['pre_pattern'])
def bpe(w):
    if w in vocab: return [vocab[w]]
    parts = list(w)
    while len(parts) > 1:
        best = min(((ranks.get((parts[i], parts[i + 1]), 1 << 30), i) for i in range(len(parts) - 1)))
        if best[0] == 1 << 30: break
        i = best[1]; parts = parts[:i] + [parts[i] + parts[i + 1]] + parts[i + 2:]
    return [vocab[p] for p in parts]
def encode(text):
    out = []
    for seg in regex.split(r'(<\|[a-z_]+\|>|</?think>)', text):
        if not seg: continue
        if seg in vocab and (seg.startswith('<|') or seg in ('<think>', '</think>')): out.append(vocab[seg]); continue
        for piece in pat.findall(seg):
            out += bpe(''.join(b2u[b] for b in piece.encode('utf8')))
    return out
text = sys.stdin.read()
print(','.join(map(str, encode(text))))
