# WHY: Build candidate counterexample points purely from weight-derived LPs over the box: (1) the point maximizing the summed normalized pre-activations of all bump units; (2) for each perturbed pair, the point maximizing the exact layer-2 difference min(z_A, sum_k delta_k*g_k) (LP per subset of perturbed k's). Rank by a crude downstream gain bound. Save the top candidates for EXECUTE. No network evaluation in code.
import numpy as np, pickle, time, itertools
from scipy.optimize import linprog
t0 = time.time()
S0 = pickle.load(open("/work/state.pkl", "rb"))
cert0, info, exprs = S0["cert"], S0["info"], S0["exprs"]
pairs = pickle.load(open("/work/pairs_l2.pkl", "rb"))
bump = pickle.load(open("/work/bump_lp.pkl", "rb"))
L1 = np.load("/work/layer1_canon.npz"); E1w, E1b = L1["E1w"], L1["E1b"]
gv = [('g', 1, k) for k in range(181)]
W3A = np.asarray(W["A_W3"]); W4A = np.asarray(W["A_W4"]).ravel()
kind3A = np.array(cert0['A']['kind'][2])
nT = 181
bnds = [(-1, 1)] * 16 + [(0, None)] * nT
A_relu = np.hstack([E1w, -np.eye(nT)]); b_relu = -E1b

# (1) center point: maximize sum_j z_j/c_j over alive A bump units
wsum = np.zeros(nT); cnt = 0
for (N, i), (val, c, xo) in bump.items():
    if N == 'A' and val > 1e-7:
        e = exprs['A'][1][i]
        wsum += -np.array([float(e.get(v, 0)) for v in gv]) / c; cnt += 1
res = linprog(np.concatenate([np.zeros(16), wsum]), A_ub=A_relu, b_ub=b_relu, bounds=bnds, method="highs")
xc = res.x[:16]
print("center LP: units", cnt, "objective sum z/c = %.4f (avg %.4f)" % (cnt - res.fun, 1 - res.fun / cnt))
print("xc =", np.round(xc, 4))

# (2) per perturbed pair: maximize t s.t. t <= z_A(x), t <= sum_{k in S} delta_k e_k(x)
cands = []
for (ia, ib, r, d, dc) in pairs:
    e = exprs['A'][1][ia]
    a = -np.array([float(e.get(v, 0)) for v in gv]); c = float(e['c'])
    ks = list(d.keys()); dl = {k: float(-d[k] / r) for k in ks}
    best = (-1, None, None)
    for m in range(1, len(ks) + 1):
        for Sset in itertools.combinations(ks, m):
            # vars: x(16), tau(181), t
            cobj = np.zeros(16 + nT + 1); cobj[-1] = -1
            A1 = np.hstack([A_relu, np.zeros((nT, 1))])
            row1 = np.zeros(16 + nT + 1); row1[16:16 + nT] = a; row1[-1] = 1      # t + sum a tau <= c
            row2 = np.zeros(16 + nT + 1); row2[-1] = 1
            rhs2 = 0.0
            for k in Sset:
                row2[:16] -= dl[k] * E1w[k]; rhs2 += dl[k] * E1b[k]              # t - sum dl e_k(x) <= 0
            A_ub = np.vstack([A1, row1, row2]); b_ub = np.concatenate([b_relu, [c, rhs2]])
            rr = linprog(cobj, A_ub=A_ub, b_ub=b_ub, bounds=bnds + [(None, None)], method="highs")
            if rr.status == 0 and -rr.fun > best[0]:
                best = (-rr.fun, rr.x[:16].copy(), Sset)
    gain = float(np.sum(np.abs(W4A) * np.abs(W3A[:, ia]) * (kind3A != 0)))
    cands.append((best[0] * gain, best[0], gain, c, ia, ib, best[2], best[1]))
cands.sort(key=lambda t: -t[0])
print("top candidates (potential, Delta*, gain, c, A unit, B unit, S):")
for t in cands[:20]:
    print("   %.4g  Delta=%.5g gain=%.5g c=%.5g  A%d/B%d S=%s" % (t[0], t[1], t[2], t[3], t[4], t[5], t[6]))
print("Delta*/c distribution:", np.round(np.sort([t[1] / t[3] for t in cands])[::8], 4))
pts = [xc] + [t[7] for t in cands[:7]]
pts = np.clip(np.array(pts, dtype=np.float64), -1.0, 1.0)
np.save("/work/pts1.npy", pts)
pickle.dump(cands, open("/work/cands.pkl", "wb"))
print("saved", pts.shape, "max|x|", np.abs(pts).max(), " pairwise dist to xc:", np.round(np.linalg.norm(pts - pts[0], axis=1), 3))
print("t=%.1f" % (time.time() - t0))
