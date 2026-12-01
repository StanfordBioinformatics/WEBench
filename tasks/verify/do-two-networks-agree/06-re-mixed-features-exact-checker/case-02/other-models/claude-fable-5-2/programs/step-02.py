# WHY: Layer-1 weight analysis: interval bounds over the box for each unit of A and B, classify (dead / always active / unstable), and group unstable units by proportional (w,b) rows across both networks. Weight-only + interval analysis.
import numpy as np
from fractions import Fraction as F
from collections import defaultdict

def frac_arr(a):
    a = np.asarray(a)
    out = np.empty(a.shape, dtype=object)
    for idx in np.ndindex(a.shape):
        out[idx] = F(float(a[idx]))
    return out

res = {}
for N in "AB":
    W1 = frac_arr(W[f"{N}_W1"]); b1 = frac_arr(W[f"{N}_b1"])
    kinds = []; keys = []
    for i in range(256):
        s = sum(abs(v) for v in W1[i])
        lb = b1[i] - s; ub = b1[i] + s
        if ub <= 0: k = 0
        elif lb >= 0: k = 1
        else: k = 2
        kinds.append(k)
        # canonical key: divide by sum|w| (positive since unstable => s>0)
        if k == 2:
            key = tuple([v / s for v in W1[i]] + [b1[i] / s])
        else:
            key = None
        keys.append((key, s, lb, ub))
    res[N] = (kinds, keys)
    print(N, "kinds count:", [kinds.count(k) for k in (0, 1, 2)])
    # margins of stable units
    dead = [(i, float(keys[i][3])) for i in range(256) if kinds[i] == 0]
    act = [(i, float(keys[i][2])) for i in range(256) if kinds[i] == 1]
    print("  dead ub (max 10 closest to 0):", sorted(dead, key=lambda t: -t[1])[:10])
    print("  active lb (min 10):", sorted(act, key=lambda t: t[1])[:10])
    uns = [(i, float(keys[i][2]), float(keys[i][3])) for i in range(256) if kinds[i] == 2]
    print("  unstable with smallest ub:", sorted(uns, key=lambda t: t[2])[:8])
    print("  unstable with largest lb:", sorted(uns, key=lambda t: -t[1])[:8])

groups = defaultdict(lambda: {"A": [], "B": []})
for N in "AB":
    kinds, keys = res[N]
    for i in range(256):
        if kinds[i] == 2:
            groups[keys[i][0]][N].append(i)
print("number of distinct unstable directions:", len(groups))
pat = defaultdict(int)
for key, d in groups.items():
    pat[(len(d["A"]), len(d["B"]))] += 1
print("pattern (nA, nB) -> count:", dict(sorted(pat.items())))
# list the groups that are only in one network
for key, d in groups.items():
    if len(d["A"]) == 0 or len(d["B"]) == 0:
        print("unmatched group:", d, "b/s=%.5f" % float(key[-1]))
