# WHY: exact LP analysis over the whole box: for each perturbed bump s, max over x of the layer-2 discrepancy d_s = min(z_s, sum_{k in K'} delta_k e_k(x)) (max over subsets K' gives the exact max of min(relu(z_s), sum_k delta_k relu(e_k))). Also tabulate downstream coefficient magnitudes (layer-3 coefficients on that bump group and output weights) to see how big an output gap one bump could cause. Domain optimisation only; no point evaluation.
import numpy as np, pickle, time, itertools
from fractions import Fraction
from scipy.optimize import linprog
t0 = time.time()
with open("/work/l12.pkl", "rb") as f:
    D = pickle.load(f)
with open("/work/pairs_lp.pkl", "rb") as f:
    PL = pickle.load(f)
with open("/work/ident3.pkl", "rb") as f:
    I3 = pickle.load(f)
with open("/work/struct3.pkl", "rb") as f:
    S3 = pickle.load(f)
pairs, P, FA = PL["pairs"], PL["P"], PL["FA"]
is_bump, is_pert, rep, F3, Fy = S3["is_bump"], S3["is_pert"], S3["rep"], S3["F3"], S3["Fy"]
grpA, sclA = I3["grpA"], I3["sclA"]; K2 = I3["K2"]
NX = 17; K1 = P.shape[0]; c0 = P[:, 0]; C = P[:, 1:]; nc1 = NX + K1
k3 = I3["k3"]["A"]; g3 = I3["g3"]["A"]; s3 = I3["s3"]["A"]; e3A = I3["M3"]["A"][1]
# per perturbed group s: representative A unit i, deltas in real units of unit i
pert = {}
for (i, k), lst in pairs.items():
    s = int(grpA[i])
    if rep[s] == i:
        pert.setdefault(s, {})[k] = lst[0][1]
# units not being rep: check that their groups are covered through rep
for (i, k), lst in pairs.items():
    s = int(grpA[i])
    assert s in pert, "group without rep deltas"
print("perturbed groups with rep deltas:", len(pert))
# consistency of deltas between rep and non-rep A units of same group (in group units)
mism = 0
for (i, k), lst in pairs.items():
    s = int(grpA[i]); r = rep[s]
    a = lst[0][1] / float(sclA[i]); b = pert[s].get(k, None)
    if b is None or abs(a - b / float(sclA[r])) > 1e-12 * abs(a): mism += 1
print("delta mismatches between duplicate A units:", mism)
nv = 16 + K1 + 1   # x, g, t
res = {}
bnds = [(-1, 1)] * 16 + [(0, None)] * K1 + [(None, None)]
A_base = np.zeros((K1, nv)); A_base[:, :16] = C; A_base[:, 16:16 + K1] = -np.eye(K1)
for s, dk in sorted(pert.items()):
    i = rep[s]; sc = float(sclA[i])
    w = -FA[i, NX:]; cst = FA[i, 0]
    best = (-np.inf, None, None)
    ks = sorted(dk)
    for rsz in range(1, len(ks) + 1):
        for sub in itertools.combinations(ks, rsz):
            # t <= cst - w.g ;  t <= sum delta_k (c0_k + C_k x)
            r1 = np.zeros(nv); r1[16:16 + K1] = w; r1[-1] = 1.0
            r2 = np.zeros(nv); r2[-1] = 1.0; rhs2 = 0.0
            for k in sub:
                r2[:16] -= dk[k] * C[k]; rhs2 += dk[k] * c0[k]
            A = np.vstack([A_base, r1, r2]); b = np.concatenate([-c0, [cst, rhs2]])
            obj = np.zeros(nv); obj[-1] = -1.0
            r = linprog(obj, A_ub=A, b_ub=b, bounds=bnds, method="highs")
            if r.status == 0 and -r.fun > best[0]:
                best = (-r.fun, r.x[:16].copy(), sub)
    res[s] = dict(dmax_real=best[0], dmax_grp=best[0] / sc, x=best[1], sub=best[2], unit=i, scale=sc, zmax_hint=None)
print("LPs done", time.time() - t0)
# downstream: layer-3 coefficient on g2 group s (F3[:, nc1+s]) and output weights of layer-3 units
Wi4 = np.asarray(W["A_W4"])[0]
G2 = F3[:, nc1:]
# output coefficient per layer-3 unit t if active: o_t = A_W4[t]; (kind-1 units pass linearly, kind-2 via relu, kind-0 none)
rows = []
for s, r in res.items():
    col = G2[:, s]
    direct = sum(Wi4[t] * col[t] for t in range(256) if k3[t] == 1)
    contrib = np.array([Wi4[t] * col[t] if k3[t] == 2 else 0.0 for t in range(256)])
    rows.append((s, r["unit"], r["dmax_grp"], direct, contrib[contrib > 0].sum(), contrib[contrib < 0].sum(), r["dmax_grp"] * direct, r["dmax_grp"] * (direct + contrib[contrib > 0].sum()), r["dmax_grp"] * (direct + contrib[contrib < 0].sum()), r["sub"]))
rows.sort(key=lambda z: -max(abs(z[7]), abs(z[8])))
print("grp unit   dmax(grp units)   direct gain   +gain   -gain   | dmax*direct   dmax*(max gain)  dmax*(min gain)   subset")
for z in rows[:40]:
    print(f"{z[0]:4d} {z[1]:4d} {z[2]:12.5g} {z[3]:12.5g} {z[4]:10.5g} {z[5]:10.5g} | {z[6]:10.4g} {z[7]:10.4g} {z[8]:10.4g}  {z[9]}")
dm = np.array([z[2] for z in rows])
print("dmax (group units) quantiles:", np.quantile(dm, [0, .25, .5, .75, 1]))
print("sum over bumps of dmax*direct:", sum(z[6] for z in rows), " sum |dmax*direct|:", sum(abs(z[6]) for z in rows))
with open("/work/dmax.pkl", "wb") as f:
    pickle.dump(dict(res=res, pert=pert, rows=rows), f)
print("time", time.time() - t0)
