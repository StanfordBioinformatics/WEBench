# WHY: Characterize the layer-2 coefficient differences between paired A-only and B-only units: which layer-1 groups are involved, signs/sizes, and properties (bounds) of those layer-1 groups and of the layer-2 units. Weight-only algebra + interval bounds.
import numpy as np, pickle
from fractions import Fraction as F
from collections import defaultdict, Counter
S = pickle.load(open("/work/state.pkl", "rb"))
cert, U, info, exprs = S["cert"], S["U"], S["info"], S["exprs"]
l = 2
mem = info[l]
Aonly = [g for g, m in mem.items() if all(t[0] == 'A' for t in m)]
Bonly = [g for g, m in mem.items() if all(t[0] == 'B' for t in m)]
gv = [('g', 1, k) for k in range(181)]
def gvecF(N, i):
    e = exprs[N][l-1][i]
    return [e.get(v, F(0)) for v in gv], e.get('c', F(0))
RA = [(mem[g][0][1],) + gvecF('A', mem[g][0][1]) for g in Aonly]
RB = [(mem[g][0][1],) + gvecF('B', mem[g][0][1]) for g in Bonly]
FA = np.array([[float(c) for c in r[1]] + [float(r[2])] for r in RA]); FB = np.array([[float(c) for c in r[1]] + [float(r[2])] for r in RB])
C = (FA / np.linalg.norm(FA, axis=1, keepdims=True)) @ (FB / np.linalg.norm(FB, axis=1, keepdims=True)).T
pairs = []
usedB = Counter()
colcount = Counter(); signs = Counter(); ndiff = Counter()
rows = []
for a in range(len(RA)):
    b = int(np.argmax(C[a]))
    usedB[b] += 1
    va, ca = RA[a][1], RA[a][2]; vb, cb = RB[b][1], RB[b][2]
    # exact ratio by majority vote over coordinates
    rat = Counter()
    for k in range(181):
        if va[k] != 0: rat[vb[k] / va[k]] += 1
    r, cnt = rat.most_common(1)[0]
    d = {k: vb[k] - r * va[k] for k in range(181) if vb[k] != r * va[k]}
    dc = cb - r * ca
    pairs.append((RA[a][0], RB[b][0], r, d, dc))
    ndiff[len(d)] += 1
    for k, v in d.items():
        colcount[k] += 1
        signs[(v > 0)] += 1
    rows.append((RA[a][0], RB[b][0], float(r), cnt, float(dc), {k: (float(v), float(va[k] * r)) for k, v in d.items()}))
print("B groups used more than once:", [b for b, c in usedB.items() if c > 1], " distinct B used:", len(usedB))
print("number of differing g-coefs per pair:", dict(sorted(ndiff.items())))
print("sign of diff (True=positive):", dict(signs))
print("const diffs nonzero:", sum(1 for p in pairs if p[4] != 0))
print("layer-1 groups involved:", len(colcount), " most common:", colcount.most_common(15))
for r in rows[:25]:
    print(r)
# relative size of diffs d/(r*va)
rel = [float(v) / float(x[1]) if False else None for x in []]
allrel = []
for (ia, ib, r, d, dc) in pairs:
    va = dict(zip(range(181), RA[[t[0] for t in RA].index(ia)][1]))
    for k, v in d.items():
        allrel.append(float(v / (r * va[k])) if va[k] != 0 else np.inf)
print("relative diff d/(r*va): min %.4g max %.4g; sorted sample:" % (min(allrel), max(allrel)), np.round(np.sort(allrel)[::max(1, len(allrel)//30)], 4))
pickle.dump(pairs, open("/work/pairs_l2.pkl", "wb"))
