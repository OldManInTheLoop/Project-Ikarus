#!/usr/bin/env python3
"""Rechnet silu(gate) aus dem Maschinencode von esimd_experts.bin nach und vergleicht mit der Folge in ikarus-cpu (`swiglu`).
Aufruf: silu_asm.py esimd_experts.bin   (braucht ocloc). Ohne Karte."""
import math, random, re, struct, subprocess, sys, tempfile
from fractions import Fraction
from pathlib import Path

def f32(x):
    """Exakter Wert, einmal auf FP32 gerundet (nächster, bei Gleichstand gerade)."""
    if x == 0: return 0.0
    x, s = abs(x), -1.0 if x < 0 else 1.0
    e = x.numerator.bit_length() - x.denominator.bit_length()
    if x < Fraction(2) ** e: e -= 1
    u = Fraction(2) ** (max(e, -126) - 23)
    return s * float(round(x / u) * u)
F = Fraction
fma = lambda a, b, c: f32(F(a) * F(b) + F(c))
bits = lambda v: struct.unpack('<i', struct.pack('<f', v))[0]
real = lambda b: struct.unpack('<f', struct.pack('<I', b & 0xffffffff))[0]
c32 = lambda v: struct.unpack('<f', struct.pack('<f', v))[0]
# Der Zerleger druckt Festwerte nur mit sieben Stellen. Gemeint ist dann der Wert aus dem Quelltext.
KNOWN = [c32(v) for v in (1.44269504, 2.12194440e-4, 0.693359375, 1 / 5040, 1 / 720, 1 / 120, 1 / 24, 1 / 6)]
snap = lambda v: next((math.copysign(k, v) for k in KNOWN if abs(abs(v) - k) < 1e-6 * k), v)
wrap = lambda v: (v + 2**31) % 2**32 - 2**31

def cpu(g):
    x = max(min(-g, 80.0), -87.0)
    n = float(round(F(f32(F(x) * F(c32(1.44269504))))))
    r = fma(n, c32(2.12194440e-4), fma(n, -0.693359375, x)); p = c32(1 / 5040)
    for c in (1 / 720, 1 / 120, 1 / 24, 1 / 6, .5, 1., 1.): p = fma(p, r, c32(c))
    d = f32(F(f32(F(p) * F(2) ** int(n))) + 1)
    i = real(0x7EF311C7 - bits(d))
    for _ in range(3): i = fma(i, fma(-d, i, 1.), i)
    q = f32(F(g) * F(i))
    return fma(fma(-d, q, g), i, q)

OP = re.compile(r'^\s*(?:\(W\)\s*)?(\w+(?:\.\w+)?) \((\d+)\|M\d+\)\s+(?:\((\w+)\)f\d\.\d\s+)?(.*)')
def operand(t):
    m = re.match(r'(-?)r(\d+)\.(\d+)<([^>]*)>:(\w+)', t)
    if m:
        step = 0 if re.match(r'0', m[4]) else 1
        return ('r', m[1] == '-', int(m[2]) * 16 + int(m[3]), step, m[5])
    m = re.match(r'(-?[\d.][\w.+-]*):(\w+)$', t)
    if not m or m[2] not in ('f', 'd', 'ud', 'w', 'uw'): return None
    v = m[1]
    return ('i', real(int(v, 16)) if m[2] == 'f' and v.startswith('0x') else snap(c32(float(v))) if m[2] == 'f' else int(v, 0))

def parse(line):
    m = OP.match(line)
    if not m: return None
    o = [operand(t) for t in m[4].split() if re.match(r'-?r\d+\.\d+<|-?[\w.+-]+:\w+$', t)]
    # Nur 32-Bit-Register: Bei anderen Breiten zählt die Nummer hinter dem Punkt anders.
    return (m[1], int(m[2]), m[3], o) if o and all(o) and all(x[0] == 'i' or x[4] in ('f', 'd', 'ud') for x in o) else None

def run(code, regs):
    def get(o, k):
        if o[0] == 'i': return o[1]
        v = regs[o[2] + k * o[3]]
        v = wrap(v) if o[4] in ('d', 'ud') else real(v)
        return -v if o[1] else v
    for op, n, cond, (dst, *src) in code:
        out = []
        for k in range(n):
            a = [get(s, k) for s in src]
            if op == 'mad': v = fma(a[1], a[2], a[0])
            elif op == 'mul': v = f32(F(a[0]) * F(a[1]))
            elif op == 'add': v = wrap(a[0] + a[1]) if dst[4] == 'd' else f32(F(a[0]) + F(a[1]))
            elif op == 'rnde': v = float(round(F(a[0])))
            elif op == 'shl': v = wrap(a[0] << a[1])
            elif op == 'sel': v = min(a) if cond == 'lt' else max(a)
            elif op == 'mov': v = int(a[0]) if dst[4] == 'd' and src[0][-1] == 'f' else a[0]
            else: raise ValueError(op)
            out.append(bits(v) if isinstance(v, float) else v)
        for k, v in enumerate(out): regs[dst[2] + k] = v & 0xffffffff

def check(path, values):
    lines = path.read_text().splitlines()
    starts = [i for i, l in enumerate(lines) if re.search(r'\bsel \(\d+\|M0\)\s+\(lt\).*\s80\.0:f', l)]
    total, same = 0, []
    for at in starts:
        head = parse(lines[at]); n = head[1]; src = head[3][1]
        # Konstanten: die nächste Belegung mit einem festen Wert davor. Eine falsche Zuordnung fiele als Abweichung auf.
        regs = {}
        for l in lines[:at]:
            p = parse(l)
            if p and p[0] == 'mov' and len(p[3]) == 2 and p[3][1][0] == 'i': run([p], regs)
        # Dazwischen stehen Summen von `up`. Das erste Produkt mit einem fremden Wert ist silu(gate) · up, dort ist Schluss.
        code, live, out = [], {head[3][0][2] + k for k in range(n)} | {src[2] + k for k in range(n)}, None
        for l in lines[at:at + 90]:
            p = parse(l)
            if not p or p[0] not in ('mad', 'mul', 'add', 'rnde', 'shl', 'sel', 'mov'): continue
            span = lambda o: {o[2] + k * o[3] for k in range(p[1])} if o[0] == 'r' else set()
            reads = [span(o) for o in p[3][1:]]; d = {p[3][0][2] + k for k in range(p[1])}
            if not any(r & live for r in reads): live -= d; continue
            if p[0] == 'mul' and any(r and not r & live for r in reads):
                out = next(o for o, r in zip(p[3][1:], reads) if r & live); lanes = p[1]; break
            code.append(p); live |= d
        if out is None: raise SystemExit(f'{path.name}: Ende der Aktivierung nicht gefunden')
        same.append(0)
        for j in range(0, len(values) - n + 1, n):
            r = dict(regs)
            for k in range(n): r[src[2] + k] = bits(-values[j + k] if not src[1] else values[j + k]) & 0xffffffff
            run(code, r)
            # Ein Start mit 1 Spur schreibt nur Spur 0 des Ergebnisses.
            for k in range(lanes): total += 1; same[-1] += real(r[out[2] + k]) == cpu(values[j + k])
    return len(starts), same, total

if __name__ == '__main__':
    random.seed(7); values = [c32(random.gauss(0, 1) * random.choice((.1, 1, 5, 30))) for _ in range(400)]
    bad = False
    with tempfile.TemporaryDirectory() as t:
        subprocess.run(['ocloc', 'disasm', '-file', sys.argv[1], '-dump', t, '-device', 'bmg-g31'], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for f in sorted(Path(t).glob('*ik_fn_gu*.asm')):
            n, same, total = check(f, values); bad |= n == 0 or sum(same) != total
            print(f'{f.stem[-7:]:>8}: {n} Stellen, {sum(same)}/{total} Werte bitgleich {same if sum(same) != total else ""}')
    print('FEHLER' if bad else 'BESTANDEN'); sys.exit(bad)
