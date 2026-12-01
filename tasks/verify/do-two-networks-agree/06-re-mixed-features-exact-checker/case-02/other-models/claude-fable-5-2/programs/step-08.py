# WHY: For each perturbed pair and each perturbed layer-1 group k, solve the exact LP "maximize the A bump unit's pre-activation over the part of the box where e_k(x) >= 0". If this max is <= 0 the perturbation can never matter; if > 0 the two units really differ somewhere. Also show the raw weights behind one perturbation. LP bounding analysis over the domain; no network evaluation.
import numpy as np, pickle, time
from fractions import Fraction as F
from scipy.optimize import linprog
t0 = time.time()
S0 = pickle.load(open("/work/state.pkl", "rb"))
cert0, info, exprs = S0["cert"], S0["info"], S0["exprs"]
pairs = pickle.load(open("/work/pairs_l2.pkl", "rb"))
L1 = np.load("/work/layer1_canon.npz"); E1w, E1b = L1["E1w"], L1["E1b"]
gv = [('g', 1, k) for k in range(181)]
A_ub0 = np.hstack([E1w, -np.eye(181)]); b_ub0 = -E1b
bnds = [(-1, 1)] * 16 + [(0, None)] * 181
def lp_max(a, const, extra_rows=None, extra_rhs=None):
    cobj = np.concatenate([np.zeros(16), a])
    A_ub, b_ub = A_ub0, b_ub0
    if extra_rows is not None:
        A_ub = np.vstack([A_ub0, extra_rows]); b_ub = np.concatenate([b_ub0, extra_rhs])
    res = linprog(cobj, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method="highs")
    if res.status != 0: return None, None
    return const - res.fun, res.x
rows = []
for (ia, ib, r, d, dc) in pairs:
    e = exprs['A'][1][ia]
    a = -np.array([float(e.get(v, 0)) for v in gv]); c = float(e['c'])
    v0, x0 = lp_max(a, c)
    for k, dk in d.items():
        # constraint e_k(x) >= 0  ->  -w_k x <= b_k
        row = np.zeros((1, 16 + 181)); row[0, :16] = -E1w[k]
        vk, xk = lp_max(a, c, row, np.array([E1b[k]]))
        rows.append((ia, ib, k, float(-dk / r), c, v0, vk))
alive = [t for t in rows if t[6] is not None and t[6] > 1e-7]
print("perturbations:", len(rows), " with bump unit alive at all:", sum(1 for t in rows if t[5] > 1e-7), " with (unit active & e_k>=0) feasible with positive preact:", len(alive))
for t in sorted(alive, key=lambda t: -t[6])[:40]:
    print("  A unit %d / B unit %d, k=%d, delta=%.5g, c=%.5g, max z=%.5g, max z s.t. e_k>=0: %.6g" % t)
print("infeasible e_k>=0 count:", sum(1 for t in rows if t[6] is None))
neg = sorted([t[6] for t in rows if t[6] is not None and t[6] <= 1e-7], reverse=True)
print("largest non-positive values (max z s.t. e_k>=0):", np.round(neg[:15], 5))
print("ratio (max z s.t. e_k>=0)/c, sorted desc:", np.round(sorted([t[6] / t[4] for t in rows if t[6] is not None], reverse=True)[:40], 5))
pickle.dump(rows, open("/work/pert_lp.pkl", "wb"))
# raw weights behind one perturbation: pair A2/B17, k=23
k = 23
print("group 23 members (N, unit, lb, ub):", info[1][k])
for (N, i, lb, ub) in info[1][k]:
    u2 = 2 if N == 'A' else 17
    print("   ", N, i, "scale", float(cert0[N]['scale'][0][i]), "W2[%d,%d]=" % (u2, i), float(np.asarray(W[f"{N}_W2"])[u2, i]))
print("t=%.1f" % (time.time() - t0))
