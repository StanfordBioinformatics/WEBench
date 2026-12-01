# WHY: for every perturbed (layer-2 unit, layer-1 group) pair, bound over the WHOLE box (LP triangle relaxation of layer 1) the max of the unit's pre-activation subject to that group being active; pairs with max <= 0 are provably never co-active, so their delta is invisible. This is a bounding analysis over the domain (no point evaluation).
import numpy as np, pickle, time
from fractions import Fraction
from scipy.optimize import linprog
t0 = time.time()
with open("/work/l12.pkl", "rb") as f:
    D = pickle.load(f)
with open("/work/align2.pkl", "rb") as f:
    AL = pickle.load(f)
L1, L2, groups1, U1 = D["L1"], D["L2"], D["groups1"], D["U1"]
bestA, rat, Delta = AL["bestA"], AL["rat"], AL["Delta"]
NX = 17; K1 = len(groups1)
# layer-1 group expressions (primitive integer vectors)
P = np.zeros((K1, NX))
for p, k in groups1.items():
    P[k] = np.array([float(v) for v in p])
c0 = P[:, 0]; C = P[:, 1:]
u = c0 + np.abs(C).sum(1); l = c0 - np.abs(C).sum(1)
assert np.all(u > 0) and np.all(l < 0)
MA = L2["A"]["M"]; eA = L2["A"]["e"]; kA = L2["A"]["kind"]; kB = L2["B"]["kind"]
FA = np.array([[float(Fraction(int(v), 2**eA)) for v in row] for row in MA])
# perturbed pairs: B unit j (kind 2) -> A unit i, with deltas on g columns
pairs = {}   # (i, k) -> list of (j, delta in A-normalised units (positive q coefficient))
bad = 0
for (j, c), (d, bc, ac) in Delta.items():
    if kB[j] != 2: continue
    i = int(bestA[j]); r = rat[j]
    if c < NX or d >= 0: bad += 1
    pairs.setdefault((i, c - NX), []).append((j, float(-d / r)))
print("perturbed entries on kind-2 B rows:", sum(len(v) for v in pairs.values()), "distinct (A unit, group) pairs:", len(pairs), "anomalies:", bad)
# consistency: for a given (i,k) do all B copies have same normalised delta?
incons = [(key, v) for key, v in pairs.items() if len(set(round(x[1], 12) for x in v)) > 1]
print("pairs with inconsistent deltas across B copies:", len(incons), incons[:5])
# LP relaxation
nv = 16 + K1
A_ub = []; b_ub = []
for m in range(K1):
    row = np.zeros(nv); row[:16] = C[m]; row[16 + m] = -1.0
    A_ub.append(row); b_ub.append(-c0[m])
    s = u[m] / (u[m] - l[m])
    row = np.zeros(nv); row[:16] = -s * C[m]; row[16 + m] = 1.0
    A_ub.append(row); b_ub.append(s * (c0[m] - l[m]))
A_ub = np.array(A_ub); b_ub = np.array(b_ub)
bnds = [(-1, 1)] * 16 + [(0, float(u[m])) for m in range(K1)]
res_all = {}
# unconstrained max of each perturbed A unit (LP bound)
units = sorted(set(i for (i, k) in pairs))
print("distinct perturbed A units:", len(units))
for (i, k) in sorted(pairs):
    obj = np.zeros(nv); obj[:16] = FA[i, 1:NX]; obj[16:] = FA[i, NX:]
    row = np.zeros(nv); row[:16] = -C[k]; row[16 + k] = 1.0
    A2 = np.vstack([A_ub, row]); b2 = np.append(b_ub, c0[k])
    r = linprog(-obj, A_ub=A2, b_ub=b2, bounds=bnds, method="highs")
    if r.status == 0:
        res_all[(i, k)] = (-r.fun + FA[i, 0], r.x[:16].copy(), r.x[16 + k])
    else:
        res_all[(i, k)] = (None, None, None)
vals = [(key, v[0]) for key, v in res_all.items()]
infeas = [key for key, v in vals if v is None]
pos = sorted([(v, key) for key, v in vals if v is not None and v > 1e-9], reverse=True)
print("LP: infeasible", len(infeas), " max<=0:", sum(1 for key, v in vals if v is not None and v <= 1e-9), " possibly co-active:", len(pos))
# normalise by the scale of the unit: print the positive ones with LP value relative to the unit's unconstrained LP max
for v, (i, k) in pos[:60]:
    print(f"  A unit {i:3d} group {k:3d}: LP max z (given group active) = {v:.6g}; delta coefs {[round(x[1], 8) for x in pairs[(i, k)]]} ; B units {[x[0] for x in pairs[(i, k)]]}; interval ub of z = {float(L2['A']['ub'][i]) / 2**eA:.5g}")
with open("/work/pairs_lp.pkl", "wb") as f:
    pickle.dump(dict(pairs=pairs, res_all=res_all, P=P, FA=FA), f)
print("time", time.time() - t0)
