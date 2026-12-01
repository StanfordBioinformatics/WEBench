# WHY: Diagnose the layer-2 mismatch: for unmatched layer-2 groups (only in A or only in B) compare their exact pre-activation expressions (support sizes, cosine of g-coefficient vectors, differences) to find what transformation relates A and B. Weight-only algebra.
import numpy as np, pickle
from fractions import Fraction as F
from collections import defaultdict
S = pickle.load(open("/work/state.pkl", "rb"))
cert, U, info, exprs = S["cert"], S["U"], S["info"], S["exprs"]

l = 2
mem = info[l]
Aonly = [g for g, m in mem.items() if all(t[0] == 'A' for t in m)]
Bonly = [g for g, m in mem.items() if all(t[0] == 'B' for t in m)]
both = [g for g, m in mem.items() if any(t[0] == 'A' for t in m) and any(t[0] == 'B' for t in m)]
print(len(Aonly), len(Bonly), len(both))

# variable index
vars_ = ['c'] + [('x', i) for i in range(16)] + [('g', 1, k) for k in range(181)]
vidx = {v: i for i, v in enumerate(vars_)}
def vec(e):
    v = np.zeros(len(vars_))
    for k, c in e.items():
        v[vidx[k]] = float(c)
    return v
def rep(g):
    N, i = mem[g][0][0], mem[g][0][1]
    return N, i, vec(exprs[N][l-1][i])

RA = [rep(g) for g in Aonly]; RB = [rep(g) for g in Bonly]; RC = [rep(g) for g in both]
def stats(R, name):
    nx = [int(np.count_nonzero(r[2][1:17])) for r in R]
    ng = [int(np.count_nonzero(r[2][17:])) for r in R]
    print(name, "x-nnz: min %d max %d mean %.1f | g-nnz: min %d max %d mean %.1f" % (min(nx), max(nx), np.mean(nx), min(ng), max(ng), np.mean(ng)))
stats(RA, "A-only"); stats(RB, "B-only"); stats(RC, "both")

# cosine between g-parts (cols 17:) of A-only and B-only
GA = np.array([r[2][17:] for r in RA]); GB = np.array([r[2][17:] for r in RB])
GAn = GA / np.linalg.norm(GA, axis=1, keepdims=True); GBn = GB / np.linalg.norm(GB, axis=1, keepdims=True)
C = GAn @ GBn.T
best = np.abs(C).argmax(axis=1)
print("best |cos| of g-parts per A-only group: ", np.round(np.sort(np.abs(C).max(axis=1)), 4))
# full-vector cosine
FA = np.array([r[2] for r in RA]); FB = np.array([r[2] for r in RB])
FAn = FA / np.linalg.norm(FA, axis=1, keepdims=True); FBn = FB / np.linalg.norm(FB, axis=1, keepdims=True)
CF = FAn @ FBn.T
print("best |cos| full per A-only group: ", np.round(np.sort(np.abs(CF).max(axis=1)), 4))
# details for several
for a in range(6):
    b = best[a]
    va = RA[a][2]; vb = RB[b][2]
    # ratio using largest g coef
    j = np.argmax(np.abs(va[17:])) + 17
    r = vb[j] / va[j]
    d = vb - r * va
    print("A unit", RA[a][:2], "B unit", RB[b][:2], "cos_g=%.5f ratio=%.5f" % (C[a, b], r), "diff nnz: const %d x %d g %d" % (int(d[0] != 0), int(np.count_nonzero(d[1:17])), int(np.count_nonzero(d[17:]))))
    nzg = np.nonzero(d[17:])[0]
    print("    diff const %.6g; x-diff: %s" % (d[0], np.round(d[1:17], 4)))
    print("    g-diff idx:", nzg[:20], "vals:", np.round(d[17:][nzg][:20], 5), " (va at those:", np.round(va[17:][nzg][:20], 5), ")")
