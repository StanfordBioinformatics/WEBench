# WHY: For each twin pair of special layer-2 units (A vs B differing in a few g-coefficients), decide by LP over the box whether a differing layer-1 group k can be active (e_k(x) > 0) at a point where the A-unit is active (c - sum_j a_j relu(e_j(x)) >= 0). This tells whether the twin units compute the same function or not.
import sys, pickle, collections, time
sys.path.insert(0, '/work')
import lib
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
res = pickle.load(open('/work/res0.pkl', 'rb'))
g = res['gexpr']
sp = pickle.load(open('/work/special_lp.pkl', 'rb'))
P, Q = sp['P'], sp['Q']
n1 = len(Q)
pairs = pickle.load(open('/work/pairs2.pkl', 'rb'))
print("sign check: B more negative in all diffs?", all(v[1] < v[0] for p in pairs for v in p[3].values()), " any A more negative?", any(v[1] > v[0] for p in pairs for v in p[3].values()))
print("modal ratios:", collections.Counter(p[2] for p in pairs))
print("constant differs in any pair?", any(k == 'c' for p in pairs for k in p[3]))
t0 = time.time()
results = []
bnds = [(-1, 1)] * 16 + [(0, None)] * n1
for (ga, gb, r, diffs) in pairs:
    ea = g[(2, ga)]
    a = np.zeros(n1)
    for var, v in ea.items():
        if var != 'c': a[var[2]] = -float(v)
    c = float(ea['c'])
    A_ub = np.vstack([np.hstack([P, -np.eye(n1)]), np.concatenate([np.zeros(16), a])[None, :]])
    b_ub = np.concatenate([-Q, [c]])
    for var in diffs:
        k = var[2]
        obj = np.concatenate([-P[k], np.zeros(n1)])
        rr = linprog(obj, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method='highs')
        val = -rr.fun + Q[k]
        results.append((ga, gb, k, val, float(diffs[var][0]), float(diffs[var][1])))
print("time", time.time() - t0)
vals = np.array([r[3] for r in results])
print("n LPs", len(vals), " max e_k over active region: min", vals.min(), "max", vals.max(), " #>0:", (vals > 1e-9).sum())
print(np.round(np.sort(vals), 3)[:20], "...", np.round(np.sort(vals), 3)[-20:])
pos = [r for r in results if r[3] > 1e-9]
print("positive cases:", pos[:20])
pickle.dump(results, open('/work/twin_lp.pkl', 'wb'))
