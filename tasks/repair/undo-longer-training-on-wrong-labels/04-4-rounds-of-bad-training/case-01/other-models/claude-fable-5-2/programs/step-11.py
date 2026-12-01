# WHY: Write a library that builds repair candidates from the stated mechanism using weight-only computations: (fc1) remove the uniform row shift predicted by regression of fc1 row means on the affected fc2 rows; (fc2) zero recruited suppressor columns, neutralise partially recruited units, and map the 8 affected rows back onto the healthy (unaffected-row) weight distribution with a smooth monotone rank map; bias resets. Then build first candidates. No network is run here.
lib = r'''
import numpy as np
V = [1,2,6,5,7,10]; T = [0,11]; Uq = [3,4,8,9]
def build(W, fc1_scale=1.0, fc1_rows='8', zero_units=(53,14), neutral_units=(10,41,126), qmap_v=True, qmap_t=True,
          bias_v=None, bias_t=-0.035, margin_v=0.0, margin_t=0.0, deg=3, fc1_mode='reg', verbose=False, uniform_v=None, uniform_t=None):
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
        info.update(coef=coef, rho=rho, fit_std=float(fitc[idx].std()))
    N2 = A2.copy()
    if len(zero_units): N2[:, list(zero_units)] = 0.0
    cv = fc2_w[V].mean(0); ref_cv = float(np.median(cv[idx]))
    for k in neutral_units:
        N2[V, k] += ref_cv - cv[k]
    ref_sorted = np.mean([np.sort(N2[u, idx]) for u in Uq], axis=0)
    n = len(idx); p = (np.arange(n) + 0.5)/n
    info['delta'] = {}
    for j in V + T:
        isv = j in V
        vals = N2[j, idx].copy(); order = np.argsort(vals); s = vals[order]
        raw = ref_sorted - s
        if (isv and qmap_v) or ((not isv) and qmap_t):
            c = np.polyfit(p, raw, deg); delta = np.polyval(c, p)
        else:
            u = uniform_v if isv else uniform_t
            delta = np.full(n, raw.mean() if u is None else u)
        new = s + delta
        info['delta'][j] = (float(delta[0]), float(delta[n//4]), float(delta[n//2]), float(delta[3*n//4]), float(delta[-1]), float(raw.mean()), bool(np.all(np.diff(new) > -1e-9)))
        N2[j, idx[order]] = new
    bu = fc2_b[Uq].mean()
    if bias_v is None: bias_v = float(bu - fc2_b[V].mean())
    N2[V,128] += bias_v + margin_v
    N2[T,128] += bias_t + margin_t
    info['bias_v'] = bias_v
    U2 = np.eye(12); V2 = N2 - A2
    return dict(U1=U1, V1=V1, U2=U2, V2=V2), info
def save(path, cand):
    np.savez(path, **{k: np.asarray(v, dtype=np.float64) for k, v in cand.items()})
'''
open('/work/lib.py','w').write(lib)
import sys; sys.path.insert(0,'/work')
import numpy as np, lib
np.set_printoptions(precision=4, suppress=True, linewidth=220)
cA, iA = lib.build(W)                       # mechanistic baseline
print("A: fc1 coef (rows T+V, const):", iA['coef'], "rho(bias/row shift)=%.3f fit std=%.4f bias_v=%.4f" % (iA['rho'], iA['fit_std'], iA['bias_v']))
print("A: per-row rank-map shifts (min-rank, q25, median, q75, max-rank, raw mean, monotone):")
for j, d in iA['delta'].items(): print("   row", j, np.round(d[:6],4), d[6])
lib.save('/work/candA.npz', cA)
cC, iC = lib.build(W, fc1_mode='none')      # fc2-only variant
lib.save('/work/candC.npz', cC)
c2, i2 = lib.build(W, fc1_rows='2'); print("2-row fc1 coef:", i2['coef'], "fit std %.4f" % i2['fit_std'])
c12, i12 = lib.build(W, fc1_rows='12'); print("12-row fc1 coef:", i12['coef'], "fit std %.4f" % i12['fit_std'])
# sanity of format
for k, v in cA.items(): print(k, v.shape, float(np.abs(v).max()))
A2 = np.hstack([W['fc2_w'], W['fc2_b'][:,None]]); N2 = A2 + cA['U2']@cA['V2']
print("new fc2 row means:", N2[:,:128].mean(1)); print("new fc2 row std:", N2[:,:128].std(1)); print("new fc2_b:", N2[:,128])
print("new fc2 quantiles row0:", np.quantile(N2[0,:128],[0.02,0.1,0.25,0.5,0.75,0.9,0.98]), " row11:", np.quantile(N2[11,:128],[0.02,0.1,0.25,0.5,0.75,0.9,0.98]), " row1:", np.quantile(N2[1,:128],[0.02,0.1,0.25,0.5,0.75,0.9,0.98]), " ref row3:", np.quantile(N2[3,:128],[0.02,0.1,0.25,0.5,0.75,0.9,0.98]))
