# WHY: Build multi-needle candidate points from weights only: a small MILP over the box that maximizes a mean-field surrogate of y_A - y_B (resp. y_B - y_A): sum_m sbar_m * Delta_m(x), with Delta_m lower-bounded exactly via min(relu(z_m), sum_k delta_k relu(e_k)) for helpful needles and upper-bounded by sum_k delta_k relu(e_k) for harmful ones. The MILP witnesses are candidates to verify with EXECUTE.
import sys, pickle, time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix, csr_matrix
cn = np.load('/work/canon.npz')
P, Q, M2g, M2gB, c2, M3g2, twin = cn['P'], cn['Q'], cn['M2g'], cn['M2gB'], cn['c2'], cn['M3g2'], cn['twin']
d3, dd = cn['o3'], cn['o2']
n1 = len(Q)
sp = pickle.load(open('/work/special_lp.pkl', 'rb'))
tw = np.nonzero(twin)[0]
A = -M2g[tw]            # a_m (positive coefficients), shape (112,180)
c = c2[tw]
DL = M2g[tw] - M2gB[tw]  # delta >= 0
sall = d3 @ M3g2[:, tw]
sbar = dd[tw] + 0.5 * sall
U1 = np.maximum(0, np.abs(P).sum(1) + Q); L1 = Q - np.abs(P).sum(1)
maxz = np.array([sp['maxz'][m] for m in tw])
K = np.nonzero(DL.sum(0) > 0)[0]; kpos = {k: i for i, k in enumerate(K)}
print("perturbed layer-1 groups:", len(K))
def solve(sign, tlimit=100):
    w = sign * sbar
    Mp = np.nonzero(w > 0)[0]; Mm = np.nonzero(w < 0)[0]
    nK = len(K); nP = len(Mp)
    ix = 0; it = 16; iv = it + n1; ib = iv + nK; itau = ib + nK; ibeta = itau + nP; nv = ibeta + nP
    rows = []; lo = []; hi = []
    Acon = lil_matrix((n1 + 2 * nK + 3 * nP, nv)); r = 0; ub = []
    for k in range(n1):
        Acon[r, ix:ix + 16] = P[k]; Acon[r, it + k] = -1; ub.append(-Q[k]); r += 1
    for i, k in enumerate(K):
        Acon[r, iv + i] = 1; Acon[r, ix:ix + 16] = -P[k]; Acon[r, ib + i] = -L1[k]; ub.append(Q[k] - L1[k]); r += 1
        Acon[r, iv + i] = 1; Acon[r, ib + i] = -U1[k]; ub.append(0.0); r += 1
    for j, m in enumerate(Mp):
        Mz = A[m] @ U1 - c[m]
        Acon[r, itau + j] = 1; Acon[r, it:it + n1] = A[m]; Acon[r, ibeta + j] = Mz; ub.append(c[m] + Mz); r += 1
        Acon[r, itau + j] = 1; Acon[r, ibeta + j] = -maxz[m]; ub.append(0.0); r += 1
        Acon[r, itau + j] = 1
        for k in np.nonzero(DL[m])[0]:
            Acon[r, iv + kpos[k]] = -DL[m, k]
        ub.append(0.0); r += 1
    obj = np.zeros(nv)
    obj[itau:itau + nP] = -w[Mp]
    pen = (np.abs(w[Mm])[:, None] * DL[Mm]).sum(0)
    obj[it:it + n1] += pen
    lb = np.concatenate([-np.ones(16), np.zeros(n1), np.zeros(nK), np.zeros(nK), np.zeros(nP), np.zeros(nP)])
    ubv = np.concatenate([np.ones(16), U1, U1[K], np.ones(nK), maxz[Mp] + 1, np.ones(nP)])
    integ = np.zeros(nv); integ[ib:ib + nK] = 1; integ[ibeta:ibeta + nP] = 1
    t0 = time.time()
    res = milp(obj, constraints=LinearConstraint(csr_matrix(Acon), -np.inf, np.array(ub)), integrality=integ, bounds=Bounds(lb, ubv), options={'time_limit': tlimit, 'disp': False})
    print(f"sign {sign}: status {res.status} {res.message}  obj {-res.fun if res.x is not None else None}  time {time.time() - t0:.1f}s")
    if res.x is None: return None
    x = res.x[:16]; tau = res.x[itau:itau + nP]
    print("   #helpful needles with tau>0:", (tau > 1e-6).sum(), " sum tau:", tau.sum().round(1), " max tau:", tau.max().round(1), " gain term:", (w[Mp] * tau).sum().round(3), " penalty term:", (pen @ res.x[it:it + n1]).round(3))
    return dict(x=x, tau=tau, Mp=tw[Mp], obj=-res.fun, sign=sign)
out = {}
for sign in (+1, -1):
    out[sign] = solve(sign)
pickle.dump(out, open('/work/multi_cands.pkl', 'wb'))
Xs = np.load('/work/cand_points_sorted.npy')
rows = [np.clip(out[s]['x'], -1, 1) for s in (+1, -1) if out[s] is not None]
p2 = np.vstack(rows + [Xs[8 + i] for i in range(8 - len(rows))])
np.save('/work/pass2.npy', p2)
print(p2.round(4))
