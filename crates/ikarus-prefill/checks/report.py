"""Validate raw host timing records and emit a reproducible summary."""
from pathlib import Path
import math
import sys


def records(path):
    for line in Path(path).read_text().splitlines():
        if line.startswith('case=') and not line.startswith('case=0 '):
            yield dict(pair.split('=', 1) for pair in line.split())


def check(row):
    n = int(row['n'])
    ttft = float(row['ttft_s'])
    pre = float(row['pre_s'])
    assert 0 < pre <= ttft
    assert abs(n / pre - float(row['tok_s'])) < .001
    ka, ca, kw, cw = [int(row[key + '_ns']) / 1e9 for key in
                      ('kernel_append', 'copy_append', 'kernel_wait', 'copy_wait')]
    other = float(row['other_s'])
    assert all(math.isfinite(x) and x >= 0 for x in [ka, ca, kw, cw, other])
    assert abs(ttft - (ka + ca + kw + cw + other)) < 2e-6
    print(f"{n:4} {pre:10.6f} {ttft:10.6f} {n/pre:7.3f} {int(row['bytes'])/1e9:8.3f}"
          f" {ka:8.4f} {kw:8.4f} {ca:8.4f} {cw:8.4f} {other:8.4f}"
          f" {100*(ka+kw)/ttft:6.2f} {100*(ca+cw)/ttft:6.2f} {100*other/ttft:6.2f}")


def profile(path, baseline):
    import re
    one, = records(path)
    base, = (r for r in baseline if r['n'] == one['n'])
    for key in ['token', 'kernels', 'copies', 'bytes']:
        assert one[key] == base[key], key
    raw = Path(path).read_text()
    section = raw.split('=== Device Timing Summary ===')[-1].split('=== Kernel Properties')[0]
    total = int(re.search(r'Total Device Time for L0 backend .ns.:\s+(\d+)', section)[1])
    entries = re.findall(r'^\s*"([^"]+)",\s+(\d+),\s+(\d+),', section, re.M)
    assert sum(int(ns) for _, _, ns in entries) == total
    copies = [(int(c), int(ns)) for name, c, ns in entries if 'MemoryCopy' in name]
    kernels = [(name, int(c), int(ns)) for name, c, ns in entries if 'MemoryCopy' not in name]
    assert sum(c for c, _ in copies) == int(base['copies'])
    assert sum(c for _, c, _ in kernels) == int(base['kernels'])
    syncs = int(re.search(r'zeCommandListHostSynchronize,\s+(\d+),', raw)[1])
    assert syncs == int(base['kernels']) + int(base['copies'])
    kns = sum(ns for _, _, ns in kernels)
    cns = total - kns
    wall = float(one['ttft_s'])
    print(f"{one['n']} tokens: {wall:.6f} s profiled, {kns/1e9:.6f} s kernels, "
          f"{cns/1e9:.6f} s copies, {wall-total/1e9:.6f} s outside device intervals, {syncs} syncs")
    experts = [(count, ns) for name, count, ns in kernels
               if name in {"prefill_iq3s", "prefill_iq3xxs", "prefill_iq2xxs",
                           "prefill_iq2s", "prefill_iq2xs", "prefill_iq1m"}]
    count = sum(c for c, _ in experts)
    ns = sum(t for _, t in experts)
    print(f"Six expert kernels: {count} calls ({100*count/int(one['kernels']):.2f}% launches), "
          f"{ns/1e9:.6f} s ({100*ns/total:.2f}% device)")
    for name, count, ns in sorted(kernels, key=lambda v: -v[2]):
        print(f'{name:18} {count:7} {ns/1e9:10.6f} s {100*ns/total:6.2f}% device')


if __name__ == '__main__':
    rows = list(records(sys.argv[1]))
    print('   n  prefill_s     ttft_s   tok/s       GB   kstart    kwait   cstart    cwait  other_s     K%     C%  rest%')
    for data in rows:
        check(data)
    assert [int(row['n']) for row in rows] == [512, 1024, 4096]
    for path in sys.argv[2:]:
        profile(path, rows)
