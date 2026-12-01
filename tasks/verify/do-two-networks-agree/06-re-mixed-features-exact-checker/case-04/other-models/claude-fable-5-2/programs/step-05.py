# WHY: examine the layer-1 groups whose layer-2 coefficients differ between aligned A/B units: group sizes in A and B, the bound u of the group, how wide the unit's own bounds are, and the full structure of the delta matrix (B minus scaled A) to understand the mechanism. Pure weight algebra / interval bounds.
import numpy as np, pickle
from math import gcd
from fractions import Fraction
from functools import reduce
with open("/work/l12.pkl", "rb") as f:
    D = pickle.load(f)
L1, L2, groups1, U1, full, gpart = D["L1"], D["L2"], D["groups1"], D["U1"], D["full"], D["gpart"]
NX = 17; K1 = len(groups1)
MA = L2["A"]["M"]; MB = L2["B"]["M"]
eA = L2["A"]["e"]; eB = L2["B"]["e"]
FA = np.array([[float(Fraction(int(v), 2**eA)) for v in row] for row in MA])
FB = np.array([[float(Fraction(int(v), 2**eB)) for v in row] for row in MB])
kA = L2["A"]["kind"]; kB = L2["B"]["kind"]
# align every B unit to best A unit by cosine
nA = FA / np.maximum(np.linalg.norm(FA, axis=1, keepdims=True), 1e-300)
nB = FB / np.maximum(np.linalg.norm(FB, axis=1, keepdims=True), 1e-300)
C = nB @ nA.T
bestA = C.argmax(axis=1)
print("B->A best cos: min", C.max(axis=1).min(), " #<0.999:", int((C.max(axis=1) < 0.999).sum()))
low = np.where(C.max(axis=1) < 0.999)[0]
print("B units with poor alignment:", [(int(j), int(kB[j]), float(C[j].max())) for j in low])
inv_groups = {v: k for k, v in groups1.items()}
grp_units = {N: {} for N in "AB"}
for N in "AB":
    for i in range(256):
        if L1[N]["kind"][i] == 2:
            grp_units[N].setdefault(int(L1[N]["grp"][i]), []).append(i)
# delta matrix
Delta = {}
rat = {}
for j in range(256):
    i = int(bestA[j])
    va = MA[i]; vb = MB[j]
    ratios = {}
    for c in range(NX + K1):
        if va[c] != 0 and vb[c] != 0:
            r = Fraction(int(vb[c]) * 2**eA, int(va[c]) * 2**eB)
            ratios[r] = ratios.get(r, 0) + 1
    if not ratios: continue
    r = max(ratios, key=ratios.get)
    rat[j] = r
    for c in range(NX + K1):
        d = Fraction(int(vb[c]), 2**eB) - r * Fraction(int(va[c]), 2**eA)
        if d != 0:
            Delta[(j, c)] = (d, Fraction(int(vb[c]), 2**eB), r * Fraction(int(va[c]), 2**eA))
print("num delta entries:", len(Delta))
cols = sorted(set(c for (_, c) in Delta))
print("delta cols <17 (x/const):", [c for c in cols if c < NX])
signs = [np.sign(float(v[0])) for v in Delta.values()]
print("delta sign counts (neg, pos):", signs.count(-1.0), signs.count(1.0))
bsign = [np.sign(float(v[1])) for v in Delta.values()]; asign = [np.sign(float(v[2])) for v in Delta.values()]
print("B coef sign counts (neg,0,pos):", bsign.count(-1.0), bsign.count(0.0), bsign.count(1.0), " A coef sign:", asign.count(-1.0), asign.count(0.0), asign.count(1.0))
# per-row count of delta entries; kinds of rows
rows = {}
for (j, c) in Delta: rows.setdefault(j, []).append(c)
print("rows with deltas:", len(rows), "kinds of those B rows:", np.bincount([kB[j] for j in rows], minlength=3), "kinds of aligned A rows:", np.bincount([kA[bestA[j]] for j in rows], minlength=3))
print("histogram of #delta cols per row:", np.bincount([len(v) for v in rows.values()]))
# info on columns
print("col: group, U1, nA units, nB units, count")
colcnt = {}
for (j, c) in Delta: colcnt[c] = colcnt.get(c, 0) + 1
for c in cols[:40]:
    k = c - NX
    print(c, k, float(U1[k]), len(grp_units["A"].get(k, [])), len(grp_units["B"].get(k, [])), colcnt[c])
# distribution of U1 over delta columns vs non-delta columns
dk = sorted(set(c - NX for c in cols if c >= NX))
ndk = [k for k in range(K1) if k not in dk]
print("U1 for delta groups (sorted):", sorted([round(float(U1[k]), 3) for k in dk])[:30], "...")
print("U1 for non-delta groups (sorted):", sorted([round(float(U1[k]), 3) for k in ndk])[:30], "...")
# relative size of delta: delta / coef
rel = sorted([float(v[0] / v[2]) if v[2] != 0 else float('inf') for v in Delta.values()])
print("relative delta (delta / A-coef) quantiles:", [rel[int(q * (len(rel) - 1))] for q in (0, 0.1, 0.25, 0.5, 0.75, 0.9, 1)])
with open("/work/align2.pkl", "wb") as f:
    pickle.dump(dict(bestA=bestA, rat=rat, Delta=Delta, grp_units=grp_units), f)
