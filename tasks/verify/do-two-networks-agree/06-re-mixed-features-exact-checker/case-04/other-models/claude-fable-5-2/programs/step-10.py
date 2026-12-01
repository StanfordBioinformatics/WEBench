# WHY: classify layer-2 groups (bump-type vs ordinary, perturbed or not) and inspect how bump groups enter the layer-3 expressions and the output expression (weights only), to see the downstream path of the discrepancy.
import numpy as np, pickle
from fractions import Fraction
with open("/work/l12.pkl", "rb") as f:
    D = pickle.load(f)
with open("/work/pairs_lp.pkl", "rb") as f:
    PL = pickle.load(f)
with open("/work/ident3.pkl", "rb") as f:
    I3 = pickle.load(f)
L1, L2, groups1, U1 = D["L1"], D["L2"], D["groups1"], D["U1"]
pairs, P, FA = PL["pairs"], PL["P"], PL["FA"]
NX = 17; K1 = len(groups1); K2 = I3["K2"]
grpA = I3["grpA"]; kA = L2["A"]["kind"]
np.set_printoptions(linewidth=220, precision=4, suppress=True)
# layer-2 group representatives (first A unit of each group)
rep = {}
for i in range(256):
    if kA[i] == 2 and grpA[i] not in rep: rep[int(grpA[i])] = i
is_bump = np.zeros(K2, bool); is_pert = np.zeros(K2, bool)
pert_units = set(i for (i, k) in pairs)
for s, i in rep.items():
    row = FA[i]
    is_bump[s] = (row[0] > 0) and np.all(row[1:NX] == 0) and np.all(row[NX:] <= 0) and np.any(row[NX:] < 0)
for i in pert_units: is_pert[grpA[i]] = True
print("layer-2 groups:", K2, "bump:", is_bump.sum(), "perturbed:", is_pert.sum(), "perturbed&bump:", (is_bump & is_pert).sum(), "bump unperturbed:", (is_bump & ~is_pert).sum())
# layer-3 expressions of A under identification
M3A, e3A = I3["M3"]["A"]
k3 = I3["k3"]["A"]; g3 = I3["g3"]["A"]
F3 = np.array([[float(Fraction(int(v), 2**e3A)) for v in row] for row in M3A])
nc1 = NX + K1
G2 = F3[:, nc1:]            # coefficients on layer-2 groups
print("layer-3 A kinds:", np.bincount(k3, minlength=3))
bump_cols = np.where(is_bump)[0]; pert_cols = np.where(is_pert)[0]; ord_cols = np.where(~is_bump)[0]
nb = (G2[:, bump_cols] != 0).sum(1); no = (G2[:, ord_cols] != 0).sum(1)
print("layer-3 units: #nonzero bump coefs quantiles", np.quantile(nb, [0, .25, .5, .75, 1]), " #nonzero ordinary coefs quantiles", np.quantile(no, [0, .25, .5, .75, 1]))
# classify layer-3 units by structure
types = {}
for t in range(256):
    row = F3[t]
    key = (int(k3[t]), "x" if np.any(row[1:NX] != 0) else "-", "g1" if np.any(row[NX:nc1] != 0) else "-",
           "ord" if np.any(G2[t, ord_cols] != 0) else "-",
           ("bump+" if np.all(G2[t, bump_cols] >= 0) else ("bump-" if np.all(G2[t, bump_cols] <= 0) else "bump±")) if np.any(G2[t, bump_cols] != 0) else "-",
           "c>0" if row[0] > 0 else ("c<0" if row[0] < 0 else "c=0"))
    types.setdefault(key, []).append(t)
for key, v in sorted(types.items(), key=lambda kv: -len(kv[1])):
    print(key, len(v), v[:10])
# output expression of A
yA, eyA = I3["ys"]["A"]
Fy = np.array([float(Fraction(int(v), 2**eyA)) for v in yA])
K3 = len(I3["groups3"])
print("output expr: const", Fy[0], "x-part L1", np.abs(Fy[1:NX]).sum(), "g1 nonzeros", (Fy[NX:nc1] != 0).sum(), "g2 nonzeros", (Fy[nc1:nc1 + K2] != 0).sum(), "g3 nonzeros", (Fy[nc1 + K2:] != 0).sum(), "of", K3)
yg2 = Fy[nc1:nc1 + K2]
print("output direct coefs on bump groups: nonzero", (yg2[bump_cols] != 0).sum(), " on perturbed:", (yg2[pert_cols] != 0).sum(), " values (perturbed, first 10):", yg2[pert_cols][:10])
with open("/work/struct3.pkl", "wb") as f:
    pickle.dump(dict(is_bump=is_bump, is_pert=is_pert, rep=rep, F3=F3, Fy=Fy), f)
