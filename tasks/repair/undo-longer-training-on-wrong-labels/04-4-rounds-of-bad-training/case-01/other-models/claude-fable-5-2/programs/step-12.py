# WHY: Revise the candidate builder (weights-only): vanished rows get a pooled linear-in-rank shift (common shape) plus a shrunk per-row level estimated from the upper half of the weight distribution; target rows keep their own smooth monotone rank map. Build candidates A (full) and C (fc2-only) for EXECUTE. No network is run here.
lib = r'''
import numpy as np
V = [1,2,6,5,7,10]; T = [0,11]; Uq = [3,4,8,9]
def build(W, fc1_scale=1.0, fc1_rows='8', zero_units=(53,14), neutral_units=(10,41,126),
          bias_v=None, bias_t=-0.035, margin_v=0.0, margin_t=0.0, deg_t=3, fc1_mode='reg', shrink=0.5,
          t_mode='qmap', v_mode='pooled', t_scale=1.0, extra_fc1=None):
    fc1_w, fc1_b, fc2_w, fc2_b = W['fc1_w'], W['fc1_b'], W['fc2_w'], W['fc2_b']
    A1 = np.hstack([fc1_w, fc1_b[:,None]]); A2 = np.hstack([fc2_w, fc2_b[:,None]])
    keep = np.ones(128, bool); keep[list(zero_units)] = False; idx = np.where(keep)[0]
    m = fc1_w.mean(1)
    U1 = np.zeros((128,12)); V1 = np.zeros((12,129))
    info = {}
    if fc1_mode != 'none':
        rows = T + V if fc1_rows == '8' else (T if fc1_rows == '2' else list(range(12)))
        X = np.hstack([fc2_w[rows].T, np.ones((128,1))])
        coef = np.linalg.lstsq(X[idx], m[idx], rcond=None)[0]
        fit = fc2_w[rows].T @ coef[:-1]
        fitc = fit - fit[idx].mean()
        if fc1_mode == 'allmeans':
            fitc = m - m[idx].mean()
        bc = fc1_b - fc1_b[idx].mean()
        rho = float((fitc[idx] @ bc[idx]) / (fitc[idx] @ fitc[idx]))
        U1[:,0] = fitc * fc1_scale
        V1[0,:128] = -1.0; V1[0,128] = -rho
        info.update(coef=coef, rho=rho, fit_std=float(fitc[idx].std()), fitc=fitc)
    if extra_fc1 is not None:
        for a, (u, v) in enumerate(extra_fc1):
            U1[:,1+a] = u; V1[1+a] = v
    N2 = A2.copy()
    if len(zero_units): N2[:, list(zero_units)] = 0.0
    cv = fc2_w[V].mean(0); ref_cv = float(np.median(cv[idx]))
    for k in neutral_units:
        N2[V, k] += ref_cv - cv[k]
    ref_sorted = np.mean([np.sort(N2[u, idx]) for u in Uq], axis=0)
    n = len(idx); p = (np.arange(n) + 0.5)/n
    raws = {}; orders = {}; sorts = {}
    for j in V + T:
        vals = N2[j, idx].copy(); order = np.argsort(vals); s = vals[order]
        raws[j] = ref_sorted - s; orders[j] = order; sorts[j] = s
    pooled = np.mean([raws[j] for j in V], axis=0)
    cp = np.polyfit(p, pooled, 1); pooled_fit = np.polyval(cp, p)
    up = (p > 0.55) & (p < 0.98)
    info['pooled_line'] = cp; info['delta'] = {}
    for j in V:
        if v_mode == 'pooled':
            L = float((raws[j] - pooled)[up].mean()); delta = pooled_fit + shrink*L
        else:
            delta = np.full(n, raws[j].mean())
        N2[j, idx[orders[j]]] = sorts[j] + delta
        info['delta'][j] = (float(delta[0]), float(delta[n//2]), float(delta[-1]))
    for j in T:
        if t_mode == 'qmap':
            c = np.polyfit(p, raws[j], deg_t); delta = np.polyval(c, p) * t_scale
        else:
            delta = np.full(n, raws[j].mean())
        N2[j, idx[orders[j]]] = sorts[j] + delta
        info['delta'][j] = (float(delta[0]), float(delta[n//4]), float(delta[n//2]), float(delta[3*n//4]), float(delta[-1]))
    bu = fc2_b[Uq].mean()
    if bias_v is None: bias_v = float(bu - fc2_b[V].mean())
    N2[V,128] += bias_v + margin_v
    N2[T,128] += bias_t + margin_t
    info['bias_v'] = bias_v; info['N2'] = N2
    U2 = np.eye(12); V2 = N2 - A2
    return dict(U1=U1, V1=V1, U2=U2, V2=V2), info
def save(path, cand):
    np.savez(path, **{k: np.asarray(v, dtype=np.float64) for k, v in cand.items()})
'''
open('/work/lib.py','w').write(lib)
import sys; sys.path.insert(0,'/work')
import numpy as np, importlib, lib
np.set_printoptions(precision=4, suppress=True, linewidth=220)
cA, iA = lib.build(W)
print("pooled vanished shift line (slope, intercept):", iA['pooled_line'])
for j, d in iA['delta'].items(): print("   row", j, np.round(d,4))
N2 = iA['N2']
print("new fc2 row means:", N2[:,:128].mean(1)); print("new fc2 row std:", N2[:,:128].std(1)); print("new fc2_b:", N2[:,128])
for j in [0,11,1,6,3,9]:
    print("row", j, "quantiles:", np.quantile(N2[j,:128],[0.02,0.1,0.25,0.5,0.75,0.9,0.98]))
lib.save('/work/candA.npz', cA)
cC, iC = lib.build(W, fc1_mode='none'); lib.save('/work/candC.npz', cC)
print("saved candA, candC")
