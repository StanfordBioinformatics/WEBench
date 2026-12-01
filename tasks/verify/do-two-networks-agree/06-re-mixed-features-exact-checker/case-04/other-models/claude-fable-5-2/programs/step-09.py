# WHY: inspect the coefficient structure of perturbed layer-2 expressions (weights only): constant, x-part, distribution of g-coefficients and their max contributions c*u, and where the perturbed columns rank; also compare perturbed vs unperturbed rows. Helps choose the right exact analysis for co-activity.
import numpy as np, pickle
from fractions import Fraction
with open("/work/l12.pkl", "rb") as f:
    D = pickle.load(f)
with open("/work/pairs_lp.pkl", "rb") as f:
    PL = pickle.load(f)
L1, L2, groups1, U1 = D["L1"], D["L2"], D["groups1"], D["U1"]
pairs, P, FA = PL["pairs"], PL["P"], PL["FA"]
NX = 17; K1 = len(groups1)
c0 = P[:, 0]; C = P[:, 1:]
u = c0 + np.abs(C).sum(1); l = c0 - np.abs(C).sum(1)
kA = L2["A"]["kind"]
np.set_printoptions(linewidth=200, precision=4, suppress=True)
print("layer-1 groups: const c0 quantiles:", np.quantile(c0, [0, .1, .25, .5, .75, .9, 1]))
print("layer-1 groups: L1 norm of coefs quantiles:", np.quantile(np.abs(C).sum(1), [0, .1, .25, .5, .75, .9, 1]))
print("layer-1 groups: c0 / L1norm quantiles:", np.quantile(c0 / np.abs(C).sum(1), [0, .1, .25, .5, .75, .9, 1]))
pert_units = sorted(set(i for (i, k) in pairs))
pert_groups = sorted(set(k for (i, k) in pairs))
unpert_units = [i for i in range(256) if kA[i] == 2 and i not in pert_units]
print("num perturbed units", len(pert_units), "unperturbed kind-2 units", len(unpert_units), "perturbed groups", len(pert_groups))
# c0 of perturbed groups vs others
pg = np.zeros(K1, bool); pg[pert_groups] = True
print("c0/L1 for perturbed groups: quantiles", np.quantile((c0 / np.abs(C).sum(1))[pg], [0, .1, .25, .5, .75, .9, 1]))
print("c0/L1 for non-perturbed groups: quantiles", np.quantile((c0 / np.abs(C).sum(1))[~pg], [0, .1, .25, .5, .75, .9, 1]))
def rowstats(i):
    row = FA[i]
    g = row[NX:]
    return dict(const=row[0], xl1=np.abs(row[1:NX]).sum(), gpos=(g > 0).sum(), gneg=(g < 0).sum(), gzero=(g == 0).sum(),
                sum_pos_cu=(np.maximum(g, 0) * u).sum(), sum_neg_cu=(np.minimum(g, 0) * u).sum(), gabsmax=np.abs(g).max(), gabsmed=np.median(np.abs(g[g != 0])))
print("--- perturbed units (first 12)")
for i in pert_units[:12]:
    s = rowstats(i)
    ks = [k for (ii, k) in pairs if ii == i]
    g = FA[i, NX:]
    ranks = [int((np.abs(g) > abs(g[k])).sum()) for k in ks]
    print(i, {a: (round(float(b), 4)) for a, b in s.items()}, "pert groups", ks, "coefs", [round(float(g[k]), 5) for k in ks], "deltas", [pairs[(i, k)][0][1] for k in ks], "rank by |coef|", ranks)
print("--- unperturbed units (first 8)")
for i in unpert_units[:8]:
    s = rowstats(i)
    print(i, {a: (round(float(b), 4)) for a, b in s.items()})
# normalised const: const / (sum of |coef| * u) to compare
def normconst(i):
    row = FA[i]; g = row[NX:]
    return row[0] / (np.abs(g) * u).sum()
print("normalised const perturbed: quantiles", np.quantile([normconst(i) for i in pert_units], [0, .1, .25, .5, .75, .9, 1]))
print("normalised const unperturbed: quantiles", np.quantile([normconst(i) for i in unpert_units], [0, .1, .25, .5, .75, .9, 1]))
# number of nonzero g coefs per row
print("nonzero g-coefs per row: perturbed", np.quantile([(FA[i, NX:] != 0).sum() for i in pert_units], [0, .5, 1]), "unperturbed", np.quantile([(FA[i, NX:] != 0).sum() for i in unpert_units], [0, .5, 1]))
# sign of perturbed coefs in A
sg = [np.sign(FA[i, NX + k]) for (i, k) in pairs]
print("sign of A coef on perturbed columns: neg", sg.count(-1.0), "zero", sg.count(0.0), "pos", sg.count(1.0))
# ratio delta/|coef|
rr = [pairs[(i, k)][0][1] / abs(FA[i, NX + k]) if FA[i, NX + k] != 0 else np.inf for (i, k) in pairs]
print("delta/|A coef| quantiles:", np.quantile(rr, [0, .1, .25, .5, .75, .9, 1]))
# A weight-level view: how many layer-1 kind-1 units etc feed; print x-part of a perturbed row and a group's expression
i = pert_units[0]
print("row", i, "const", FA[i, 0], "x-part", FA[i, 1:NX])
k = [k for (ii, k) in pairs if ii == i][0]
print("group", k, "expr const", c0[k], "coefs", C[k], "l,u", l[k], u[k])
