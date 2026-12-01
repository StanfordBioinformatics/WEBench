# WHY: Exact comparison of the unmatched special "twin" groups of layer 2 between A and B: for each A-only group find the B-only group with most equal coefficients (modal ratio), then list which layer-1 groups differ and by how much; also gather which layer-1 groups are involved in differences overall.
import sys, pickle, collections
sys.path.insert(0, '/work')
import lib
from fractions import Fraction as F
import numpy as np
res = pickle.load(open('/work/res0.pkl', 'rb'))
g = res['gexpr']; U = res['U']
onlyA = sorted(res['onlyA'][2]); onlyB = sorted(res['onlyB'][2])
vars_ = sorted({k for (l, gid), e in g.items() if l == 2 for k in e}, key=str)
vi = {v: i for i, v in enumerate(vars_)}
def vec(e):
    v = np.zeros(len(vars_))
    for k, c in e.items(): v[vi[k]] = float(c)
    return v
VA = np.array([vec(g[(2, k)]) for k in onlyA]); VB = np.array([vec(g[(2, k)]) for k in onlyB])
nA = VA / np.linalg.norm(VA, axis=1, keepdims=True); nB = VB / np.linalg.norm(VB, axis=1, keepdims=True)
C = nA @ nB.T
best = C.argmax(1)
print("is best match a bijection?", len(set(best)) == len(best))
involved = collections.Counter()
ndiffs = []
pairs = []
for a in range(len(onlyA)):
    b = best[a]
    ea = g[(2, onlyA[a])]; eb = g[(2, onlyB[b])]
    ratios = collections.Counter()
    for k in ea:
        if k in eb: ratios[ea[k] / eb[k]] += 1
    r, cnt = ratios.most_common(1)[0]
    diffs = {}
    for k in set(ea) | set(eb):
        d = ea.get(k, 0) - r * eb.get(k, 0)
        if d != 0: diffs[k] = (ea.get(k, 0), r * eb.get(k, 0))
    ndiffs.append(len(diffs))
    for k in diffs: involved[k] += 1
    pairs.append((onlyA[a], onlyB[b], r, diffs))
print("n_diff distribution:", collections.Counter(ndiffs))
print("layer-1 groups involved in differences:", len(involved), involved.most_common(60))
for p in pairs[:15]:
    print("A-grp", p[0], "B-grp", p[1], "modal ratio", p[2], "diffs:", {str(k): (float(v[0]), float(v[1])) for k, v in p[3].items()})
pickle.dump(pairs, open('/work/pairs2.pkl', 'wb'))
