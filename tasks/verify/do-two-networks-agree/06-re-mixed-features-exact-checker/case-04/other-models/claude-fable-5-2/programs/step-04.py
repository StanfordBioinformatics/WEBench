# WHY: for unmatched layer-2 units, align A and B expression vectors (weight-derived) by cosine similarity and list the columns (layer-1 groups / x / const) where the best-aligned pairs differ, to identify the structural reason for the mismatch. Pure weight algebra.
import numpy as np, pickle
from math import gcd
from fractions import Fraction
from functools import reduce
with open("/work/l12.pkl", "rb") as f:
    D = pickle.load(f)
L1, L2, groups1, U1, full, gpart = D["L1"], D["L2"], D["groups1"], D["U1"], D["full"], D["gpart"]
NX = 17; K1 = len(groups1)
MA = L2["A"]["M"]; MB = L2["B"]["M"]
FA = np.array([[float(Fraction(int(v), 2**L2["A"]["e"])) for v in row] for row in MA])
FB = np.array([[float(Fraction(int(v), 2**L2["B"]["e"])) for v in row] for row in MB])
setB = set(full["B"][i] for i in range(256) if L2["B"]["kind"][i] == 2)
setA = set(full["A"][i] for i in range(256) if L2["A"]["kind"][i] == 2)
unmA = [i for i in range(256) if L2["A"]["kind"][i] == 2 and full["A"][i] not in setB]
unmB = [i for i in range(256) if L2["B"]["kind"][i] == 2 and full["B"][i] not in setA]
print(len(unmA), len(unmB))
def nrm(F):
    return F / np.linalg.norm(F, axis=1, keepdims=True)
nA = nrm(FA[unmA]); nB = nrm(FB[unmB])
C = nA @ nB.T
best = C.argmax(axis=1)
print("best cosine stats:", np.sort(C.max(axis=1))[:10], np.median(C.max(axis=1)))
colcount = np.zeros(NX + K1, int)
shown = 0
for a_idx, i in enumerate(unmA):
    j = unmB[best[a_idx]]
    va = MA[i]; vb = MB[j]
    # find scale ratio r = vb/va by majority over columns
    ratios = {}
    for c in range(NX + K1):
        if va[c] != 0 and vb[c] != 0:
            r = Fraction(int(vb[c]), int(va[c]))
            ratios[r] = ratios.get(r, 0) + 1
    if not ratios: continue
    r = max(ratios, key=ratios.get)
    diffcols = [c for c in range(NX + K1) if Fraction(int(vb[c])) != r * int(va[c])]
    for c in diffcols: colcount[c] += 1
    if shown < 12:
        shown += 1
        print(f"A{i} ~ B{j} cos={C[a_idx, best[a_idx]]:.6f} ratio={float(r)} agree={ratios[r]} diffcols={diffcols[:20]}")
        for c in diffcols[:8]:
            print("     col", c, "A*r:", float(r * int(va[c])) / 2**L2['A']['e'], "B:", float(Fraction(int(vb[c]), 2**L2['B']['e'])) , " (note exps)", L2['A']['e'], L2['B']['e'])
print("columns that differ and counts:", [(c, int(n)) for c, n in enumerate(colcount) if n > 0])
