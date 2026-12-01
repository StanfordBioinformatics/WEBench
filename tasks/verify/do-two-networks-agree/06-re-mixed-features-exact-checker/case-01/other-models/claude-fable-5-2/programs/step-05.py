# WHY: Inspect the unmatched layer-2 groups: for each A-only group expression find the closest B-only group (after best positive rescaling) and print in which variables they differ, to understand why 112 groups fail to match formally.
import sys, pickle
sys.path.insert(0, '/work')
import lib
from fractions import Fraction as F
import numpy as np
res = pickle.load(open('/work/res0.pkl', 'rb'))
g = res['gexpr']
onlyA = res['onlyA'][2]; onlyB = res['onlyB'][2]
# variable index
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
print("cosine of best matches (sorted):", np.round(np.sort(C.max(1)), 6)[:20], "...", np.round(np.sort(C.max(1)), 6)[-10:])
# detail for a few
for a in range(6):
    b = best[a]
    ea = g[(2, onlyA[a])]; eb = g[(2, onlyB[b])]
    va = VA[a]; vb = VB[b]
    # best scale
    sc = (va @ vb) / (vb @ vb)
    d = va - sc * vb
    idx = np.nonzero(np.abs(d) > 1e-9 * np.abs(va).max())[0]
    print(f"A-group {onlyA[a]} vs B-group {onlyB[b]} cos={C[a, b]:.8f} scale={sc:.6f} n_diff={len(idx)} nnzA={np.count_nonzero(va)} nnzB={np.count_nonzero(vb)}")
    for t in idx[:12]:
        print("    ", vars_[t], va[t], sc * vb[t], "ratio", (va[t] / vb[t] if vb[t] != 0 else None))
