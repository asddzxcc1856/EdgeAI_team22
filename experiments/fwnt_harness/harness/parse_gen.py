"""Generation-scored Perf from qa_eval --gen logs: 100 * sum(s) / sum(base) per codec (official formula).
usage: python parse_gen.py log1 [log2 ...]   (items keyed by (N, idx); codecs may come from different logs)"""
import re, sys, collections

item_re = re.compile(r"^\[(\d+)/(\d+)\]\s+(\S+)\s+S=\s*(\d+)\s+base=([\d.]+)")
cod_re = re.compile(r"(\S+)=([\d.]+)x d=(-?[\d.]+)/(\d+) s=([\d.]+)")
data = collections.defaultdict(dict)
base = {}
for fn in sys.argv[1:]:
    for line in open(fn, errors="ignore"):
        m = item_re.match(line)
        if not m:
            continue
        key = (int(m[2]), int(m[1]))
        base[key] = (m[3], float(m[5]))
        for c in cod_re.finditer(line[m.end():]):
            data[c[1]][key] = (float(c[2]), float(c[5]))
keys = sorted(base)
print(f"{'codec':10s} {'n':>3s} {'CR':>6s} {'Perf':>6s}  lost (task: base->s)")
for name, d in data.items():
    ks = [k for k in keys if k in d]
    sb = sum(base[k][1] for k in ks)
    ss = sum(d[k][1] for k in ks)
    cr = sum(d[k][0] for k in ks) / len(ks)
    lost = [f"{base[k][0][:10]}:{base[k][1]:.2f}->{d[k][1]:.2f}" for k in ks if abs(d[k][1] - base[k][1]) > 1e-9]
    print(f"{name:10s} {len(ks):3d} {cr:6.2f} {100 * ss / sb:6.2f}  {' '.join(lost)}")
