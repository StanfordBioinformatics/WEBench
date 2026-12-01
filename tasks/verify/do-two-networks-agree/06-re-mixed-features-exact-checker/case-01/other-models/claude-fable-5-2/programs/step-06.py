# WHY: Print detailed structure of layer-2 expressions: sign pattern of coefficients, constants, interval bounds for shared vs unshared groups, plus kind-0/kind-1 units, to understand what the unmatched "twin" units are.
import sys, pickle
sys.path.insert(0, '/work')
import lib
from fractions import Fraction as F
import numpy as np
res = pickle.load(open('/work/res0.pkl', 'rb'))
g = res['gexpr']; U = res['U']
mem = res['members'][2]
onlyA = set(res['onlyA'][2]); onlyB = set(res['onlyB'][2])
def summarize(e):
    cs = [v for k, v in e.items() if k != 'c' and k[0] == 'g']
    xs = [v for k, v in e.items() if k != 'c' and k[0] == 'x']
    return dict(n_g=len(cs), n_gpos=sum(1 for v in cs if v > 0), n_gneg=sum(1 for v in cs if v < 0), n_x=len(xs),
                c=float(e.get('c', 0)), gmin=float(min(cs)) if cs else None, gmax=float(max(cs)) if cs else None,
                xabs=float(sum(abs(v) for v in xs)))
print("== shared groups (first 8) ==")
cnt = 0
for gid in sorted(mem):
    if gid in onlyA or gid in onlyB: continue
    e = g[(2, gid)]; lo, up = lib.bounds(e, U)
    print(gid, mem[gid], summarize(e), "lo", float(lo), "up", float(up))
    cnt += 1
    if cnt >= 8: break
print("== A-only groups (first 12) ==")
for gid in sorted(onlyA)[:12]:
    e = g[(2, gid)]; lo, up = lib.bounds(e, U)
    print(gid, mem[gid], summarize(e), "lo", float(lo), "up", float(up))
print("== B-only groups (first 12) ==")
for gid in sorted(onlyB)[:12]:
    e = g[(2, gid)]; lo, up = lib.bounds(e, U)
    print(gid, mem[gid], summarize(e), "lo", float(lo), "up", float(up))
# stats over all only groups
import collections
st = collections.Counter()
for gid in sorted(onlyA | onlyB):
    s = summarize(g[(2, gid)])
    st[(s['n_gpos'] == 0, s['n_x'], s['c'] > 0)] += 1
print("only-groups pattern (allneg, n_x, c>0):", st)
st = collections.Counter()
for gid in sorted(mem):
    if gid in onlyA or gid in onlyB: continue
    s = summarize(g[(2, gid)])
    st[(s['n_gpos'] == 0, s['n_x'], s['c'] > 0)] += 1
print("shared-groups pattern (allneg, n_x, c>0):", st)
for N in 'AB':
    for kd in (0, 1):
        ids = [i for i in range(256) if res['kind'][(N, 2, i)] == kd]
        print(N, "layer2 kind", kd, ids)
        for i in ids:
            e = res['expr'][(N, 2, i)]
            print("    ", i, summarize(e), "lo", float(res['lo'][(N, 2, i)]), "up", float(res['up'][(N, 2, i)]))
print("U layer1: min", float(min(v for k, v in U.items() if k[1] == 1)), "max", float(max(v for k, v in U.items() if k[1] == 1)))
