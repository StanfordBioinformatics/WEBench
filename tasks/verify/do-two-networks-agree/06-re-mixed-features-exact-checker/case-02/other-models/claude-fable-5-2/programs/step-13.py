# WHY: Bounding analysis over activation regions R_j = {x in box : bump unit j pre-activation >= level}: bounding box of the region and LP bounds of every layer-1 pre-activation over it (count of units that can change sign). This sizes an exact MILP for max |y_A - y_B| restricted to such regions. LP analysis only.
import numpy as np, time
from scipy.optimize import linprog
t0 = time.time()
C = np.load("/work/canon.npz")
E1w, E1b, U1, L1lb = C["E1w"], C["E1b"], C["U1"], C["L1lb"]
c2, G2A, G2B, pert, bump = C["c2"], C["G2A"], C["G2B"], C["pert"], C["bump"]
K1 = 181
def region_bounds(j, level):
    # region: x in box, tau_k >= e_k(x), tau_k >= 0, sum a_jk tau_k <= c_j*(1-level)
    a = -G2A[j]; c = c2[j]
    A_ub = np.vstack([np.hstack([E1w, -np.eye(K1)]), np.concatenate([np.zeros(16), a])[None, :]])
    b_ub = np.concatenate([-E1b, [c * (1 - level)]])
    bnds = [(-1, 1)] * 16 + [(0, None)] * K1
    lo = np.zeros(K1); hi = np.zeros(K1)
    for k in range(K1):
        obj = np.concatenate([E1w[k], np.zeros(K1)])
        r1 = linprog(obj, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method="highs")
        r2 = linprog(-obj, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method="highs")
        if r1.status != 0: return None
        lo[k] = r1.fun + E1b[k]; hi[k] = -r2.fun + E1b[k]
    xlo = np.zeros(16); xhi = np.zeros(16)
    for i in range(16):
        obj = np.zeros(16 + K1); obj[i] = 1
        xlo[i] = linprog(obj, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method="highs").fun
        xhi[i] = -linprog(-obj, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method="highs").fun
    return lo, hi, xlo, xhi
for j, name in ((106, "A124"), (42, "A49")):
    for level in (0.0, 0.05, 0.10):
        out = region_bounds(j, level)
        if out is None:
            print(name, "level", level, "infeasible"); continue
        lo, hi, xlo, xhi = out
        uns = int(np.sum((lo < -1e-9) & (hi > 1e-9))); on = int(np.sum(lo >= -1e-9)); off = int(np.sum(hi <= 1e-9))
        print("%s (group %d, c=%.4g) level %.2f: layer-1 unstable %d, always-on %d, always-off %d; box width mean %.3f max %.3f; t=%.1f" % (name, j, c2[j], level, uns, on, off, np.mean(xhi - xlo), np.max(xhi - xlo), time.time() - t0))
        print("    box lo:", np.round(xlo, 2)); print("    box hi:", np.round(xhi, 2))
