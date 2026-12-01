# WHY: for each perturbed bump s, LP-exact bounding box of its convex active region R_s = {x in box: sum_m w_sm relu(e_m(x)) <= c_s}, plus its centre (LP minimiser). Gives the size of the part of the domain where A and B can differ. Bounding analysis over the domain only.
import numpy as np, pickle, time
from scipy.optimize import linprog
t0 = time.time()
with open("/work/pairs_lp.pkl", "rb") as f:
    PL = pickle.load(f)
with open("/work/rbar.pkl", "rb") as f:
    RB = pickle.load(f)
P = PL["P"]; bumps, Wn, pert_idx = RB["bumps"], RB["Wn"], RB["pert_idx"]
K1 = P.shape[0]; c0 = P[:, 0]; C = P[:, 1:]
nv = 16 + K1
A_base = np.zeros((K1 + 1, nv)); A_base[:K1, :16] = C; A_base[:K1, 16:] = -np.eye(K1)
b_base = np.concatenate([-c0, [1.0]])
bnds = [(-1, 1)] * 16 + [(0, None)] * K1
LO = {}; HI = {}; CEN = {}
for cnt, bi in enumerate(pert_idx):
    A = A_base.copy(); A[K1, 16:] = Wn[bi]
    lo = np.zeros(16); hi = np.zeros(16)
    for i in range(16):
        obj = np.zeros(nv); obj[i] = 1.0
        r = linprog(obj, A_ub=A, b_ub=b_base, bounds=bnds, method="highs"); lo[i] = r.fun
        r = linprog(-obj, A_ub=A, b_ub=b_base, bounds=bnds, method="highs"); hi[i] = -r.fun
    obj = np.concatenate([np.zeros(16), Wn[bi]])
    r = linprog(obj, A_ub=A[:K1], b_ub=b_base[:K1], bounds=bnds, method="highs")
    LO[bi] = lo; HI[bi] = hi; CEN[bi] = (r.fun, r.x[:16].copy())
    if cnt == 0: print("first bump done at", time.time() - t0)
np.set_printoptions(linewidth=220, precision=3, suppress=True)
allLO = np.array([LO[bi] for bi in pert_idx]); allHI = np.array([HI[bi] for bi in pert_idx])
print("union bounding box lo:", allLO.min(0)); print("union bounding box hi:", allHI.max(0))
print("intersection box lo:", allLO.max(0)); print("intersection box hi:", allHI.min(0))
print("per-bump box widths: quantiles over (bump, coord):", np.quantile(allHI - allLO, [0, .25, .5, .75, 1]))
cen = np.array([CEN[bi][1] for bi in pert_idx])
print("centres: mean", cen.mean(0)); print("centres: std ", cen.std(0))
print("centres abs max:", np.abs(cen).max())
with open("/work/bumpbox.pkl", "wb") as f:
    pickle.dump(dict(LO=LO, HI=HI, CEN=CEN), f)
print("time", time.time() - t0)
