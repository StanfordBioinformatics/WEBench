# WHY: Extract the canonical (shared) network matrices from the symbolic analysis and compute, from weights only, the sensitivity structure of the output to each perturbed needle unit: exact always-active (direct) part dd_m and the unstable-layer-3 part sum_n d_n*C[n,m]; these will define weights-only objectives for multi-needle LP candidates.
import sys, pickle
sys.path.insert(0, '/work')
import numpy as np
res2 = pickle.load(open('/work/res_alias.pkl', 'rb'))
res0 = pickle.load(open('/work/res0.pkl', 'rb'))
pairs = pickle.load(open('/work/pairs2.pkl', 'rb'))
g = res2['gexpr']
n1 = 1 + max(k[1] for k in g if k[0] == 1); n2 = 1 + max(k[1] for k in g if k[0] == 2); n3 = 1 + max(k[1] for k in g if k[0] == 3)
print(n1, n2, n3)
def tomat(exprs, n):
    Mx = np.zeros((n, 16)); M1 = np.zeros((n, n1)); M2 = np.zeros((n, n2)); M3 = np.zeros((n, n3)); c = np.zeros(n)
    for i, e in enumerate(exprs):
        for var, v in e.items():
            v = float(v)
            if var == 'c': c[i] = v
            elif var[0] == 'x': Mx[i, var[1]] = v
            elif var[1] == 1: M1[i, var[2]] = v
            elif var[1] == 2: M2[i, var[2]] = v
            else: M3[i, var[2]] = v
    return Mx, M1, M2, M3, c
P, _, _, _, Q = tomat([g[(1, k)] for k in range(n1)], n1)
M2x, M2g, _, _, c2 = tomat([g[(2, k)] for k in range(n2)], n2)
M3x, M3g1, M3g2, _, c3 = tomat([g[(3, k)] for k in range(n3)], n3)
ox, o1, o2, o3, oc = tomat([res2['out']['A']], 1)
# consistency: A's twin groups in res2 equal those in res0?
same = all(res0['gexpr'][(2, p[0])] == g[(2, p[0])] for p in pairs)
print("twin group ids consistent between analyses:", same)
# B variant of M2g
M2gB = M2g.copy()
twin = np.zeros(n2, bool)
for (ga, gb, r, diffs) in pairs:
    twin[ga] = True
    for var, (va, vb) in diffs.items():
        M2gB[ga, var[2]] = float(vb)
print("twins:", twin.sum(), " max |M2g-M2gB|:", np.abs(M2g - M2gB).max(), " nnz diff:", np.count_nonzero(M2g - M2gB))
special = (M2g < 0).sum(1) == n1
print("special units:", special.sum(), " normal:", (~special).sum())
np.savez('/work/canon.npz', P=P, Q=Q, M2x=M2x, M2g=M2g, M2gB=M2gB, c2=c2, M3x=M3x, M3g1=M3g1, M3g2=M3g2, c3=c3, ox=ox[0], o1=o1[0], o2=o2[0], o3=o3[0], oc=oc[0], twin=twin, special=special)
d3 = o3[0]; dd = o2[0]
print("output coefs on g3: abs mean", np.abs(d3).mean(), "max", np.abs(d3).max(), " nnz", np.count_nonzero(d3))
print("output direct coefs on g2 (via always-active layer-3 units): nnz", np.count_nonzero(dd), " abs mean over twins", np.abs(dd[twin]).mean(), " max", np.abs(dd[twin]).max())
print("output direct coefs on g1: nnz", np.count_nonzero(o1[0]), " on x:", np.count_nonzero(ox[0]))
C = M3g2[:, twin]
print("C (layer3 <- twin needles): nnz frac", np.count_nonzero(C) / C.size, " abs mean", np.abs(C).mean(), " max", np.abs(C).max())
Cn = M3g2[:, ~special]
print("layer3 <- normal g2: abs mean", np.abs(Cn).mean(), "max", np.abs(Cn).max(), "; layer3 <- g1 direct abs mean", np.abs(M3g1).mean(), "; x:", np.abs(M3x).mean(), "; const abs mean", np.abs(c3).mean())
sall = d3 @ C
print("kind-2 part sum_n d_n C[n,m]: abs mean", np.abs(sall).mean(), " ; direct dd_m abs mean", np.abs(dd[twin]).mean())
sbar = dd[twin] + 0.5 * sall
print("sbar (dd + 0.5*sum) : mean", sbar.mean(), "abs mean", np.abs(sbar).mean(), " #pos", (sbar > 0).sum(), "#neg", (sbar < 0).sum())
l2 = np.sqrt(((d3[:, None] * C) ** 2).sum(0))
print("ratio |sbar| / (0.5*l2) quantiles:", np.quantile(np.abs(sbar) / (0.5 * l2), [0, .25, .5, .75, 1]).round(3))
# structure of C columns: distinct absolute patterns?
print("example column (first twin) nonzeros sorted abs (top 10):", np.sort(np.abs(C[:, 0]))[-10:], " d3*C top:", np.sort(np.abs(d3 * C[:, 0]))[-10:])
# layer-3 units: are there layer-3 'special' units? look at sign structure of rows of M3g2
rowpos = (M3g2 > 0).sum(1); rowneg = (M3g2 < 0).sum(1)
print("layer-3 rows: #pos coefs min/median/max", rowpos.min(), np.median(rowpos), rowpos.max(), " #neg", rowneg.min(), np.median(rowneg), rowneg.max())
print("c3 quantiles:", np.quantile(c3, [0, .1, .25, .5, .75, .9, 1]).round(1))
