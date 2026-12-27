"""Read host audit logs without conflating logical weight uses with DRAM reads."""
from pathlib import Path
import gzip
import sys

root = Path(__file__).resolve().parents[1]
source = Path(sys.argv[1])
text = (gzip.open(source, 'rt').read() if source.suffix == '.gz' else source.read_text())


def result(raw):
    line, = (s for s in raw.splitlines() if s.startswith('case=') and ' n=4096 ' in s)
    return dict(field.split('=') for field in line.split())


run = result(text)
baseline = result((root / 'evidence/b1-warm.txt').read_text())
for key in ('token', 'kernels', 'copies', 'bytes'):
    assert run[key] == baseline[key], key
times = {}
weights = {}
for line in text.splitlines():
    if line.startswith('time '):
        _, key, value = line.split()
        times[key] = int(value)
    if line.startswith('weight '):
        _, name, part, *counts = line.split()
        assert (name, part) not in weights
        weights[name, part] = tuple(map(int, counts))

assert times.pop('transfer_bytes') == int(run['bytes'])
api = times.pop('L0')
assert api == sum(int(run[k + '_ns']) for k in ('kernel_append', 'copy_append', 'kernel_wait', 'copy_wait'))
other = float(run['other_s'])
assert min(times.values()) >= 0
rest = other - sum(times.values()) / 1e9
assert 0 <= rest < other
print('TTFT', run['ttft_s'], 'L0', api/1e9, 'outside L0', other)
for name, ns in sorted(times.items(), key=lambda x: -x[1]):
    print(f'{name:12} {ns/1e9:10.6f} s')
print(f'unassigned   {rest:10.6f} s (includes sampler)')
matrix = {key: row for key, row in weights.items() if row[1]}
expert = {key: row for key, row in matrix.items() if key[1] != '-'}
dense = {key: row for key, row in matrix.items() if key[1] == '-'}
small = {key: row for key, row in weights.items() if not row[1] and key[1] == '-'}
lookup = {key: row for key, row in weights.items() if not row[1] and key[1] != '-'}
assert sum(row[0] for row in lookup.values()) == 4096
assert sum(row[0] for row in expert.values()) == 701025
assert sum(row[1] for row in expert.values()) == 3 * 8 * (39 * 4096 + 1)
print('kind unique calls rows tiles unique_bytes requested_bytes projection_ops')
for name, subset in [('dense', dense), ('experts', expert), ('all_matrix', matrix),
                     ('cpu_vectors', small), ('embedding', lookup)]:
    vals = list(subset.values())
    print(name, len(vals), *(sum(row[i] for row in vals) for i in range(3)),
          sum(row[3] for row in vals), sum((tiles or calls) * size for calls, _, tiles, size, _ in vals),
          sum(2 * m * el for _, m, _, _, el in vals))
ops = sum(2 * m * el for _, m, _, _, el in matrix.values())
print('projection TOp', ops/1e12, 'average active coefficients', ops/8192)
print('once per active matrix at 608 GB/s', sum(row[3] for row in matrix.values())/608e9)
for peak in [367, 127, 100.4]:
    print('hypothetical projection seconds at', peak, 'TOp/s:', ops / (peak*1e12))
for key in ['blk.0.hc_attn_down_inject.weight','blk.1.ple_conv1d.weight',
            'blk.3.attn_q_norm.weight','blk.3.indexer.q_proj.weight','output.weight']:
    print(key, weights.get((key,'-')))
print('expert matrix row mean', sum(v[1] for v in expert.values())/701025)
print('expert calls range',min(v[0] for v in expert.values()),max(v[0] for v in expert.values()))
