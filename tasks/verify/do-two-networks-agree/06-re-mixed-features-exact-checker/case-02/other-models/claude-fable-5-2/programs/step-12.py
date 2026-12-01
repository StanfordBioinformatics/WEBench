# WHY: Export the canonical model (shared expressions for layer-1 groups, layer-2 groups incl. B's perturbed variants, layer-3 groups, output coefficients) as float arrays for LP/MILP analysis of y_A - y_B over the domain. Verify B's perturbed expressions differ from A's only in g1 coefficients. Weight-only algebra.
import numpy as np, pickle
from fractions import Fraction as F
S = pickle.load(open("/work/state_whatif.pkl", "rb"))
cert, U, exprs, members3 = S["cert"], S["U"], S["exprs"], S["members3"]
pairs = pickle.load(open("/work/pairs_l2.pkl", "rb"))
L1 = np.load("/work/layer1_canon.npz"); E1w, E1b = L1["E1w"], L1["E1b"]
K1 = 181
# layer-2 groups
kA2 = cert['A']['kind'][1]; gA2 = cert['A']['group'][1]; sA2 = cert['A']['scale'][1]
kB2 = cert['B']['kind'][1]; gB2 = cert['B']['group'][1]; sB2 = cert['B']['scale'][1]
groups2 = sorted(set(gA2[i] for i in range(256) if kA2[i] == 2) | set(gB2[i] for i in range(256) if kB2[i] == 2))
idx2 = {g: t for t, g in enumerate(groups2)}
M2 = len(groups2)
c2A = np.zeros(M2); X2A = np.zeros((M2, 16)); G2A = np.zeros((M2, K1))
c2B = np.zeros(M2); X2B = np.zeros((M2, 16)); G2B = np.zeros((M2, K1))
def fill(e, s, c, X, G, t):
    for v, cf in e.items():
        val = float(cf / s)
        if v == 'c': c[t] = val
        elif v[0] == 'x': X[t, v[1]] = val
        else:
            assert v[1] == 1; G[t, v[2]] = val
seenA = set(); seenB = set()
for N, kk, gg, ss, c, X, G, seen in (('A', kA2, gA2, sA2, c2A, X2A, G2A, seenA), ('B', kB2, gB2, sB2, c2B, X2B, G2B, seenB)):
    for i in range(256):
        if kk[i] == 2:
            t = idx2[gg[i]]
            if t in seen:
                # check consistency with first member (same network)
                c_ = np.zeros(M2); X_ = np.zeros((M2, 16)); G_ = np.zeros((M2, K1))
                fill(exprs[N][1][i], ss[i], c_, X_, G_, t)
                assert abs(c_[t] - c[t]) < 1e-9 * (1 + abs(c[t])) and np.allclose(X_[t], X[t], rtol=1e-12, atol=1e-12) and np.allclose(G_[t], G[t], rtol=1e-12, atol=1e-12), (N, i)
            else:
                seen.add(t); fill(exprs[N][1][i], ss[i], c, X, G, t)
print("layer-2 groups:", M2, "in A:", len(seenA), "in B:", len(seenB))
assert seenA == seenB == set(range(M2))
dG = G2B - G2A
pert = np.where(np.abs(dG).sum(axis=1) > 0)[0]
print("perturbed groups:", len(pert), " const diff max:", np.abs(c2B - c2A).max(), " x diff max:", np.abs(X2B - X2A).max(), " dG min %.4g max %.4g nnz %d" % (dG.min(), dG.max(), np.count_nonzero(dG)))
bumpmask = (np.abs(X2A).sum(axis=1) == 0) & (G2A.max(axis=1) <= 0)
print("bump groups:", int(bumpmask.sum()), " perturbed subset of bump:", bool(np.all(bumpmask[pert])))
U2 = np.array([float(U[(2, g)]) for g in groups2])
# layer-3 groups
groups3 = sorted(members3.keys()); idx3 = {g: t for t, g in enumerate(groups3)}; M3 = len(groups3)
c3 = np.zeros(M3); X3 = np.zeros((M3, 16)); G31 = np.zeros((M3, K1)); G32 = np.zeros((M3, M2))
for g in groups3:
    N0, i0 = members3[g][0][0], members3[g][0][1]
    s0 = cert[N0]['scale'][2][i0]; t = idx3[g]
    for v, cf in exprs[N0][2][i0].items():
        val = float(cf / s0)
        if v == 'c': c3[t] = val
        elif v[0] == 'x': X3[t, v[1]] = val
        elif v[1] == 1: G31[t, v[2]] = val
        else: G32[t, idx2[v[2]]] = val
U3 = np.array([float(U[(3, g)]) for g in groups3])
# output expression (A, what-if)
W4 = [F(float(v)) for v in np.asarray(W["A_W4"]).ravel()]; b4 = F(float(np.asarray(W["A_b4"]).ravel()[0]))
ye = {'c': b4}
for j in range(256):
    k = cert['A']['kind'][2][j]
    if W4[j] == 0: continue
    if k == 2:
        v = ('g', 3, cert['A']['group'][2][j]); ye[v] = ye.get(v, 0) + W4[j] * cert['A']['scale'][2][j]
    elif k == 1:
        for v, cf in exprs['A'][2][j].items(): ye[v] = ye.get(v, 0) + W4[j] * cf
yc = float(ye.get('c', 0)); yX = np.zeros(16); yG1 = np.zeros(K1); eta = np.zeros(M2); theta = np.zeros(M3)
for v, cf in ye.items():
    if v == 'c': continue
    if v[0] == 'x': yX[v[1]] = float(cf)
    elif v[1] == 1: yG1[v[2]] = float(cf)
    elif v[1] == 2: eta[idx2[v[2]]] = float(cf)
    else: theta[idx3[v[2]]] = float(cf)
U1 = np.array([float(U[(1, k)]) for k in range(K1)])
L1lb = E1b - np.abs(E1w).sum(axis=1)
np.savez("/work/canon.npz", E1w=E1w, E1b=E1b, U1=U1, L1lb=L1lb, c2=c2A, X2=X2A, G2A=G2A, G2B=G2B, U2=U2, bump=bumpmask, pert=pert,
         c3=c3, X3=X3, G31=G31, G32=G32, U3=U3, yc=yc, yX=yX, yG1=yG1, eta=eta, theta=theta, groups2=np.array(groups2), groups3=np.array(groups3))
print("layer-3 groups:", M3, " theta nnz:", np.count_nonzero(theta), " eta nnz:", np.count_nonzero(eta), "eta on pert:", np.count_nonzero(eta[pert]))
# magnitudes: sensitivity of output to each perturbed bump group in canonical units
sens = np.abs(theta) @ np.abs(G32[:, pert]) + np.abs(eta[pert])
print("canonical sum_n |theta_n omega_nm| for perturbed groups: min %.4g median %.4g max %.4g" % (sens.min(), np.median(sens), sens.max()))
print("canonical bump const c2 (pert): min %.4g max %.4g ; U2: %.4g..%.4g" % (c2A[pert].min(), c2A[pert].max(), U2[pert].min(), U2[pert].max()))
# map from pairs to group index for reference
gmap = {(ia): idx2[gA2[ia]] for (ia, ib, r, d, dc) in pairs}
pickle.dump(gmap, open("/work/gmap.pkl", "wb"))
print("A124 -> group idx", gmap[124], " A49 ->", gmap[49])
