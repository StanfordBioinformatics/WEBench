# WHY: bounding analysis over the domain: R = set of x in the box where at least one bump unit can be active. Build a convex outer approximation Rbar = {x: sum_m wmin_m*relu(e_m(x)) <= 1} (wmin = elementwise min over bumps of w/c), then use LPs to get Rbar's bounding box and the exact range of every layer-1 group expression over Rbar. Tells how many layer-1 ReLUs are unstable where the networks can differ.
import numpy as np, pickle, time
from scipy.optimize import linprog
t0 = time.time()
with open("/work/pairs_lp.pkl", "rb") as f:
    PL = pickle.load(f)
with open("/work/struct3.pkl", "rb") as f:
    S3 = pickle.load(f)
pairs, P, FA = PL["pairs"], PL["P"], PL["FA"]
is_bump, is_pert, rep = S3["is_bump"], S3["is_pert"], S3["rep"]
NX = 17; K1 = P.shape[0]
c0 = P[:, 0]; C = P[:, 1:]
bumps = [s for s in range(len(is_bump)) if is_bump[s]]
Wn = np.array([-FA[rep[s], NX:] / FA[rep[s], 0] for s in bumps])   # normalised weights w/c  (bump active iff Wn[s] . g < 1)
print("normalised bump weights: shape", Wn.shape, "min", Wn.min(), "max", Wn.max(), "mean", Wn.mean())
print("per-group min over bumps / mean over bumps (quantiles):", np.quantile(Wn.min(0) / Wn.mean(0), [0, .25, .5, .75, 1]))
wmin_all = Wn.min(0)
pert_idx = [bi for bi, s in enumerate(bumps) if is_pert[s]]
wmin_pert = Wn[pert_idx].min(0)
nv = 16 + K1
A_base = np.zeros((K1, nv)); A_base[:, :16] = C; A_base[:, 16:] = -np.eye(K1)
b_base = -c0
bnds = [(-1, 1)] * 16 + [(0, None)] * K1
def solve(obj, wrow, extra_A=None, extra_b=None):
    A = np.vstack([A_base, np.concatenate([np.zeros(16), wrow])[None, :]] + ([extra_A] if extra_A is not None else []))
    b = np.concatenate([b_base, [1.0]] + ([extra_b] if extra_b is not None else []))
    r = linprog(obj, A_ub=A, b_ub=b, bounds=bnds, method="highs")
    return r
# 1) is Rbar nonempty: minimise wmin.g
for name, w in (("all bumps", wmin_all), ("perturbed bumps", wmin_pert)):
    obj = np.concatenate([np.zeros(16), w])
    r = linprog(obj, A_ub=A_base, b_ub=b_base, bounds=bnds, method="highs")
    print(name, ": min over box of wmin.g =", r.fun, " (Rbar nonempty iff < 1)")
# 2) for each bump: min over the box of its own normalised sum (bump can be active iff < 1)
mins = []
for bi, s in enumerate(bumps):
    obj = np.concatenate([np.zeros(16), Wn[bi]])
    r = linprog(obj, A_ub=A_base, b_ub=b_base, bounds=bnds, method="highs")
    mins.append(r.fun)
mins = np.array(mins)
print("per-bump min of normalised sum over box: quantiles", np.quantile(mins, [0, .1, .25, .5, .75, .9, 1]), " #bumps that can be active:", (mins < 1).sum(), "of", len(bumps))
print("  perturbed bumps:", np.quantile(mins[pert_idx], [0, .25, .5, .75, 1]))
# 3) bounding box of Rbar (perturbed bumps)
w = wmin_pert
lo = np.zeros(16); hi = np.zeros(16)
for i in range(16):
    obj = np.zeros(nv); obj[i] = 1.0
    r = solve(obj, w); lo[i] = r.fun
    r = solve(-obj, w); hi[i] = -r.fun
np.set_printoptions(linewidth=200, precision=4, suppress=True)
print("Rbar bounding box lo:", lo); print("Rbar bounding box hi:", hi)
# 4) exact range of each e_m over Rbar
el = np.zeros(K1); eu = np.zeros(K1)
for m in range(K1):
    obj = np.zeros(nv); obj[:16] = C[m]
    r = solve(obj, w); el[m] = r.fun + c0[m]
    r = solve(-obj, w); eu[m] = -r.fun + c0[m]
stable_on = (el >= 0).sum(); stable_off = (eu <= 0).sum()
print("layer-1 groups over Rbar: stably active", stable_on, "stably inactive", stable_off, "unstable", K1 - stable_on - stable_off)
print("range widths quantiles:", np.quantile(eu - el, [0, .25, .5, .75, 1]))
with open("/work/rbar.pkl", "wb") as f:
    pickle.dump(dict(bumps=bumps, Wn=Wn, wmin_pert=wmin_pert, wmin_all=wmin_all, lo=lo, hi=hi, el=el, eu=eu, mins=mins, pert_idx=pert_idx), f)
print("time", time.time() - t0)
