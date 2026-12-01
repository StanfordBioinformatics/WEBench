# WHY: Build candidate witness points purely from weight analysis: for each of the 112 perturbed twin units, solve small LPs over the box maximizing the guaranteed layer-2 discrepancy min(z_A(x), sum_{k in S} delta_k e_k(x)) (over subsets S of the perturbed layer-1 groups); also compute a weight-based sensitivity proxy of the output to that unit, to rank candidates before testing them with EXECUTE.
import sys, pickle, collections, time, itertools
sys.path.insert(0, '/work')
import lib
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
res = pickle.load(open('/work/res0.pkl', 'rb'))
res2 = pickle.load(open('/work/res_alias.pkl', 'rb'))
g = res['gexpr']
sp = pickle.load(open('/work/special_lp.pkl', 'rb'))
P, Q = sp['P'], sp['Q']
n1 = len(Q)
pairs = pickle.load(open('/work/pairs2.pkl', 'rb'))
Wd = lib.load()
t0 = time.time()
cands = []
for (ga, gb, r, diffs) in pairs:
    ea = g[(2, ga)]
    a = np.zeros(n1)
    for var, v in ea.items():
        if var != 'c': a[var[2]] = -float(v)
    c = float(ea['c'])
    ks = [var[2] for var in diffs]
    dl = {var[2]: float(diffs[var][0] - diffs[var][1]) for var in diffs}  # delta_k > 0
    best = (-1, None, None)
    for rsz in range(1, len(ks) + 1):
        for S in itertools.combinations(ks, rsz):
            # variables: x(16), t(n1), tau ; maximize tau
            nv = 16 + n1 + 1
            rows = []; rhs = []
            # t_j >= P_j x + Q_j  ->  P x - t <= -Q
            A1 = np.hstack([P, -np.eye(n1), np.zeros((n1, 1))]); b1 = -Q
            # tau + a.t <= c
            r2 = np.concatenate([np.zeros(16), a, [1.0]])
            # tau - sum_S delta_k P_k x <= sum_S delta_k Q_k
            px = sum(dl[k] * P[k] for k in S); qx = sum(dl[k] * Q[k] for k in S)
            r3 = np.concatenate([-px, np.zeros(n1), [1.0]])
            A_ub = np.vstack([A1, r2[None, :], r3[None, :]]); b_ub = np.concatenate([b1, [c], [qx]])
            obj = np.zeros(nv); obj[-1] = -1
            bnds = [(-1, 1)] * 16 + [(0, None)] * n1 + [(None, None)]
            rr = linprog(obj, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method='highs')
            if rr.status == 0 and -rr.fun > best[0]:
                best = (-rr.fun, rr.x[:16].copy(), S)
    cands.append(dict(ga=ga, gb=gb, tau=best[0], x=best[1], S=best[2], dl=dl))
print("LP time", time.time() - t0)
taus = np.array([cd['tau'] for cd in cands])
print("tau (max guaranteed layer-2 discrepancy, primitive units): min", taus.min(), "median", np.median(taus), "max", taus.max())
# sensitivity proxy: effect on output through layer 3 (network A actual units), using alias-analysis expressions
kind3 = [res2['kind'][('A', 3, i)] for i in range(256)]
W4 = Wd['A_W4'][0]
for cd in cands:
    var = ('g', 2, cd['ga'])
    coefs = np.array([float(res2['expr'][('A', 3, i)].get(var, 0)) if kind3[i] != 0 else 0.0 for i in range(256)])
    contrib = W4 * coefs
    cd['sens_all'] = contrib.sum(); cd['sens_l1'] = np.abs(contrib).sum(); cd['sens_l2'] = np.sqrt((contrib ** 2).sum())
    cd['score'] = cd['tau'] * cd['sens_l2']
order = np.argsort([-cd['score'] for cd in cands])
print("top 16 candidates by tau*sens_l2:")
for o in order[:16]:
    cd = cands[o]
    print(f"  idx {o} A-grp {cd['ga']} tau={cd['tau']:.2f} S={cd['S']} sens_all={cd['sens_all']:.4f} sens_l1={cd['sens_l1']:.4f} sens_l2={cd['sens_l2']:.4f} score={cd['score']:.2f}  max|x|={np.abs(cd['x']).max():.3f}")
print("score quantiles:", np.quantile([cd['score'] for cd in cands], [0, .25, .5, .75, 1]))
pickle.dump(cands, open('/work/cands.pkl', 'wb'))
X = np.array([cands[o]['x'] for o in order])
X = np.clip(X, -1.0, 1.0)
np.save('/work/cand_points_sorted.npy', X)
np.save('/work/cand_order.npy', order)
np.save('/work/pass1.npy', X[:8])
print(X[:8].round(4))
