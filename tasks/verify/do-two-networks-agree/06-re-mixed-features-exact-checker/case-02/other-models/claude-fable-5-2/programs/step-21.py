# WHY: Generate diverse LP witnesses inside the weight-derived region D_j(0.8) = {x : pair-j layer-2 difference LP value >= 0.8*optimum} for the seed pair A124/B98 (group 106): extreme points of the region along coordinate directions. They keep the layer-2 difference large while varying the layer-3 pattern. LP analysis only; points will be evaluated with EXECUTE.
import sys, time, pickle
sys.path.insert(0, "/work")
import numpy as np
import hl
from scipy.optimize._highspy import _core as hc
INF = hc.kHighsInf
cands = pickle.load(open("/work/cands.pkl", "rb")); gmap = pickle.load(open("/work/gmap.pkl", "rb"))
K1 = 181
A2 = -hl.G2A; DLT = hl.DLT; c2 = hl.c2; E1w, E1b, U1 = hl.E1w, hl.E1b, hl.U1
dstar = {}; Sbest = {}; xstar = {}
for (potential, ds, gain, c, ia, ib, S, x) in cands:
    m = gmap[ia]; dstar[m] = ds / (c / c2[m]); Sbest[m] = tuple(int(k) for k in S); xstar[m] = x
pickle.dump({"dstar": dstar, "Sbest": Sbest, "xstar": xstar}, open("/work/seedinfo.pkl", "wb"))
def base_model(j, rho):
    md = hl.Mdl(16 + K1); md.cl[:16] = -1; md.cu[:16] = 1; md.cl[16:] = 0; md.cu[16:] = U1
    for k in range(K1):
        r = np.zeros(md.ncol); r[:16] = -E1w[k]; r[16 + k] = 1; md.row(r, E1b[k], INF)
    r = np.zeros(md.ncol); r[16:16 + K1] = -A2[j]; md.row(r, rho * dstar[j] - c2[j], INF)
    r = np.zeros(md.ncol); rhs = 0.0
    for k in Sbest[j]: r[:16] += DLT[j, k] * E1w[k]; rhs += DLT[j, k] * E1b[k]
    md.row(r, rho * dstar[j] - rhs, INF)
    return md
def extreme_points(j, rho):
    md = base_model(j, rho); h = md.highs(); n = md.ncol
    pts = {}; rng = {}
    for i in range(16):
        v = np.zeros(n); v[i] = 1.0
        a = hl.opt(h, n, v, True); xa = np.array(h.getSolution().col_value)[:16].copy()
        b = hl.opt(h, n, v, False); xb = np.array(h.getSolution().col_value)[:16].copy()
        pts[(i, +1)] = xa; pts[(i, -1)] = xb; rng[i] = (b, a)
    return pts, rng
j = 106
pts, rng = extreme_points(j, 0.8)
widths = {i: rng[i][1] - rng[i][0] for i in rng}
print("region D_%d(0.8) coordinate ranges:" % j, {i: (round(rng[i][0], 3), round(rng[i][1], 3)) for i in rng})
order = sorted(widths, key=lambda i: -widths[i])
sel = []
for i in order[:4]:
    sel += [pts[(i, +1)], pts[(i, -1)]]
P = np.clip(np.array(sel), -1, 1)
print("selected coords:", order[:4], "pairwise distances to Delta-maximizer:", np.round(np.linalg.norm(P - np.clip(xstar[j], -1, 1), axis=1), 3))
print("min pairwise distance among points: %.3f" % min(np.linalg.norm(P[a] - P[b]) for a in range(8) for b in range(a)))
np.save("/work/pts2.npy", P)
pickle.dump({"j": j, "rho": 0.8, "pts": pts, "rng": rng, "order": order}, open("/work/extreme_j106.pkl", "wb"))
