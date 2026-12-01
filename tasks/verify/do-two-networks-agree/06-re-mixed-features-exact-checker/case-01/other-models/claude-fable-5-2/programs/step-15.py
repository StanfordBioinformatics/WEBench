# WHY: Geometry of the needle units from LP witnesses/bounds only: spread of the needles' LP maximizers (centers), per-coordinate extent of one needle's active region, and how many layer-1 groups are stable over a needle's active region (exact LP bounds over that convex region).
import sys, pickle, collections, time
sys.path.insert(0, '/work')
import numpy as np
from scipy.optimize import linprog
res = pickle.load(open('/work/res0.pkl', 'rb'))
g = res['gexpr']
sp = pickle.load(open('/work/special_lp.pkl', 'rb'))
P, Q = sp['P'], sp['Q']; n1 = len(Q)
pairs = pickle.load(open('/work/pairs2.pkl', 'rb'))
twinA = [p[0] for p in pairs]
centers = np.array([sp['argx'][m] for m in twinA])
print("needle centers (LP argmax of z_m): per-coordinate mean", centers.mean(0).round(3))
print("per-coordinate std", centers.std(0).round(3))
D = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
print("pairwise center distance: min", D[D > 0].min().round(3), "median", np.median(D[D > 0]).round(3), "max", D.max().round(3))
maxz = np.array([sp['maxz'][m] for m in twinA])
print("max z of twins: ", maxz.min(), maxz.max())
# one needle region: m0 = top-scored candidate (A-grp 63)
def needle(m):
    e = g[(2, m)]
    a = np.zeros(n1)
    for var, v in e.items():
        if var != 'c': a[var[2]] = -float(v)
    return a, float(e['c'])
bnds = [(-1, 1)] * 16 + [(0, None)] * n1
for m0, theta_frac in ((63, 0.0), (63, 0.5), (124, 0.0), (124, 0.5)):
    a, c = needle(m0)
    theta = theta_frac * sp['maxz'][m0]
    A_ub = np.vstack([np.hstack([P, -np.eye(n1)]), np.concatenate([np.zeros(16), a])[None, :]])
    b_ub = np.concatenate([-Q, [c - theta]])
    t0 = time.time()
    lo = np.zeros(n1); hi = np.zeros(n1)
    for k in range(n1):
        obj = np.concatenate([P[k], np.zeros(n1)])
        r1 = linprog(obj, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method='highs'); lo[k] = r1.fun + Q[k]
        r2 = linprog(-obj, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method='highs'); hi[k] = -r2.fun + Q[k]
    xlo = np.zeros(16); xhi = np.zeros(16)
    for i in range(16):
        obj = np.zeros(16 + n1); obj[i] = 1
        xlo[i] = linprog(obj, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method='highs').fun
        xhi[i] = -linprog(-obj, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method='highs').fun
    print(f"needle {m0} theta={theta:.0f}: layer-1 groups stable-off {(hi <= 0).sum()}, stable-on {(lo >= 0).sum()}, unstable {((lo < 0) & (hi > 0)).sum()};  x extent widths: min {(xhi - xlo).min():.3f} mean {(xhi - xlo).mean():.3f} max {(xhi - xlo).max():.3f}  time {time.time() - t0:.1f}s")
    print("    unstable ranges (hi-lo) median:", np.median((hi - lo)[(lo < 0) & (hi > 0)]).round(2), " hi max:", hi.max().round(2), " lo min:", lo.min().round(2))
