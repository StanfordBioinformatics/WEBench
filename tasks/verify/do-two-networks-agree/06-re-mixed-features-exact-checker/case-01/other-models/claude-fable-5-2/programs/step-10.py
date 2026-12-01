# WHY: (1) Summarize layer-1 group expressions (L1 norm of x-part and constant) and (2) for every special layer-2 group compute, by LP over the box, the exact maximum of its pre-activation c - sum_k a_k*relu(e_k(x)) (a concave function), to learn whether these units are truly dead on the box or active somewhere.
import sys, pickle, collections, time
sys.path.insert(0, '/work')
import lib
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
res = pickle.load(open('/work/res0.pkl', 'rb'))
g = res['gexpr']; U = res['U']
n1 = max(k[1] for k in g if k[0] == 1) + 1
P = np.zeros((n1, 16)); Q = np.zeros(n1)
for k in range(n1):
    e = g[(1, k)]
    for var, v in e.items():
        if var == 'c': Q[k] = float(v)
        else: P[k, var[1]] = float(v)
l1 = np.abs(P).sum(1)
print("layer-1 groups: |p|_1 min/median/max:", l1.min(), np.median(l1), l1.max(), " const q min/median/max:", Q.min(), np.median(Q), Q.max())
print("fraction with q>0:", (Q > 0).mean(), " q/|p|1 quantiles:", np.quantile(Q / l1, [0, .1, .25, .5, .75, .9, 1]))
# LP for special groups
mem = res['members'][2]
special = []
for gid in sorted(mem):
    e = g[(2, gid)]
    if all(v < 0 for k, v in e.items() if k != 'c') and e.get('c', 0) > 0 and not any(k[0] == 'x' for k in e if k != 'c'):
        special.append(gid)
print("special groups:", len(special))
t0 = time.time()
maxz = {}
argx = {}
A_ub = np.hstack([P, -np.eye(n1)])  # P x - t <= -Q
b_ub = -Q
bnds = [(-1, 1)] * 16 + [(0, None)] * n1
for gid in special:
    e = g[(2, gid)]
    a = np.zeros(n1)
    for var, v in e.items():
        if var != 'c': a[var[2]] = -float(v)
    c = float(e['c'])
    r = linprog(np.concatenate([np.zeros(16), a]), A_ub=A_ub, b_ub=b_ub, bounds=bnds, method='highs')
    maxz[gid] = c - r.fun
    argx[gid] = r.x[:16]
print("LP time", time.time() - t0)
onlyA = set(res['onlyA'][2]); onlyB = set(res['onlyB'][2])
vals = np.array([maxz[k] for k in special])
print("max z over box for special groups: min", vals.min(), "max", vals.max())
print("number with max z > 0:", (vals > 0).sum(), " of", len(vals))
for name, S in (("shared", [k for k in special if k not in onlyA and k not in onlyB]), ("onlyA", [k for k in special if k in onlyA]), ("onlyB", [k for k in special if k in onlyB])):
    v = np.array([maxz[k] for k in S])
    print(name, len(S), "max z: min", v.min(), "median", np.median(v), "max", v.max(), " #>0:", (v > 0).sum())
    print("   sorted:", np.round(np.sort(v), 2)[:10], "...", np.round(np.sort(v), 2)[-10:])
pickle.dump({'maxz': maxz, 'argx': argx, 'special': special, 'P': P, 'Q': Q}, open('/work/special_lp.pkl', 'wb'))
