# WHY: (1) Validate the algebra/identifiability on synthetic data; (2) identify the
# 8 damage ratios theta = (rho_2,rho_8,rho_10,rho_5,rho_9,rho_11,sigma_3,sigma_6)
# from the given fc2 rows by nonlinear least squares over: the measured coordinate-mean
# deficits (8 equations), the unaffected-row invariance (rows*_u must equal the given
# r1_u since unaffected rows barely drifted), nonnegativity of recovered class means
# (h=relu>=0), the Adam drift bound, and functional checks (damaged head must
# reproduce the mislabels at the recovered class means; repaired head must classify
# them correctly). All computed from the given weights only.
import numpy as np
from scipy.optimize import least_squares
np.set_printoptions(precision=4, suppress=True, linewidth=200)

D = np.load("/work/_public.npz")
R1 = D["fc2_w"]*1.0; b2 = D["fc2_b"]*1.0
U=[0,1,4,7]; VA=[2,8,10]; VB=[5,9,11]; VIC=VA+VB
mis = np.array([0,1,3,3,4,6,6,7,3,6,3,6])
mc = R1.mean(1); base = mc[U].mean()
defv = np.array([ (mc[v]-base)*128 for v in VIC ])
def3 = (mc[3]-base)*128; def6 = (mc[6]-base)*128
print("victim deficits (coord-sum units):", defv, " impostor3:", def3, " impostor6:", def6)

def F_of(th):
    F = np.full((12,12), -1/12.0)
    for u in U: F[u,u] = 1-1/12.0
    for i,v in enumerate(VIC): F[v,v] = 1-th[i]-1/12.0
    F[3,3] = 1-1/12.0
    for v in VA: F[3,v] = -1/12.0 + th[6]/3.0
    F[6,6] = 1-1/12.0
    for v in VB: F[6,v] = -1/12.0 + th[7]/3.0
    return F

def solve_X(th):
    F = F_of(th)
    return np.linalg.solve(F, R1), np.linalg.cond(F)

def residuals(th, w):
    try:
        X, cond = solve_X(th)
    except Exception:
        return np.full(3000, 1e3)
    if not np.all(np.isfinite(X)) or cond > 1e8: return np.full(3000, 1e3)
    Xbar = X.mean(0); rows_star = X - Xbar
    sX = X.sum(1); sXU = sX[U].mean()
    rdef = []
    for i,v in enumerate(VIC): rdef.append((1-th[i])*sX[v] - sXU - defv[i])
    rdef.append(sX[3]-sXU + (th[6]/3.0)*sX[VA].sum() - def3)
    rdef.append(sX[6]-sXU + (th[7]/3.0)*sX[VB].sum() - def6)
    rdef = np.array(rdef)/4.0
    rinv = np.concatenate([rows_star[u]-R1[u] for u in U])*3.0
    rneg = np.minimum(X,0.0).ravel()*2.0
    drift = [th[i]*X[v] for i,v in enumerate(VIC)]
    drift.append((th[6]/3.0)*X[VA].sum(0)); drift.append((th[7]/3.0)*X[VB].sum(0))
    radam = np.concatenate([np.maximum(np.abs(d)-0.392,0) for d in drift])*2.0
    # functional: damaged head at class means must give the mislabel
    Z = X @ R1.T + b2[None,:]      # Z[d,c] = kappa-scaled r1_c . mu_d + b_c
    idx = np.arange(12)
    zt = Z[idx, mis]; Zo = Z.copy(); Zo[idx,mis] = -1e18
    rdam = np.maximum(Zo.max(1) - zt, 0)/1.0
    # functional: repaired rows at class means must give correct class (no bias yet -> use bias-free)
    Y = X @ rows_star.T            # Y[d,c]
    Yo = Y.copy(); Yo[idx,idx] = -1e18
    rrep = np.maximum(Yo.max(1) - Y[idx,idx], 0)/2.0
    return np.concatenate([rdef, rinv, rneg, radam, rdam, rrep])

# ---- synthetic validation of the model math and identifiability ----
rng = np.random.default_rng(1)
th_true = np.array([0.30,0.27,0.24,0.31,0.28,0.25,0.9,0.45])
Xt = np.abs(rng.standard_normal((12,128)))*0.5 + 0.1   # nonneg "class means"*kappa
R1s = F_of(th_true) @ Xt
def resid_synth(th):
    F = F_of(th)
    if abs(np.linalg.det(F))<1e-9: return np.full(100,1e3)
    Xs = np.linalg.solve(F, R1s)
    Xb = Xs.mean(0); rs = Xs - Xb
    sX = Xs.sum(1); sXU = sX[U].mean()
    mcs = R1s.mean(1); bs = mcs[U].mean()
    dv = np.array([(mcs[v]-bs)*128 for v in VIC]); d3=(mcs[3]-bs)*128; d6=(mcs[6]-bs)*128
    rd=[]
    for i,v in enumerate(VIC): rd.append((1-th[i])*sX[v]-sXU-dv[i])
    rd.append(sX[3]-sXU+(th[6]/3)*sX[VA].sum()-d3)
    rd.append(sX[6]-sXU+(th[7]/3)*sX[VB].sum()-d6)
    ri = np.concatenate([rs[u]-R1s[u] for u in U])
    return np.concatenate([np.array(rd)/4.0, ri*3.0])
best=None
for s in range(6):
    th0 = th_true*(0.5+0.3*rng.random(8)) if s else th_true*0.6
    r = least_squares(resid_synth, th0, bounds=([0.01]*6+[0.01,0.01],[0.95]*6+[6,6]))
    if best is None or r.cost<best.cost: best=r
print("\nSYNTHETIC: true theta:", th_true)
print("recovered theta :", best.x, " cost:", best.cost)
Xs = np.linalg.solve(F_of(best.x), R1s)
print("recovered X vs true X: max abs diff %.4f, rel %.4f" % (np.abs(Xs-Xt).max(), np.abs(Xs-Xt).max()/np.abs(Xt).max()))
print("rows*_u vs r1_u max diff: %.5f" % max(np.abs((Xs-Xs.mean(0))[u]-R1s[u]).max() for u in U))

# ---- real identification ----
best=None; allsol=[]
starts = [np.array([0.3,0.3,0.3,0.3,0.3,0.3,0.9,0.45]),
          np.array([0.15,0.15,0.15,0.15,0.15,0.15,0.5,0.3]),
          np.array([0.45,0.45,0.45,0.45,0.45,0.45,1.5,0.8]),
          np.array([0.25,0.2,0.3,0.35,0.3,0.25,1.2,0.6])]
for s in range(12):
    th0 = starts[s % len(starts)] * (0.7+0.6*rng.random(8))
    r = least_squares(lambda t: residuals(t,None), th0, bounds=([0.01]*6+[0.01,0.01],[0.95]*6+[6,6]))
    allsol.append((r.cost, r.x))
allsol.sort(key=lambda t:t[0])
print("\nREAL: top solutions (cost, theta):")
for c,x in allsol[:6]:
    print("cost %.4f  rho=%s sigma=(%.3f,%.3f)" % (c, np.array2string(x[:6],precision=3), x[6], x[7]))
th = allsol[0][1]
X, cond = solve_X(th)
Xbar = X.mean(0); rows_star = X - Xbar
print("\nbest theta:", th, " cond(F):", cond)
print("X nonneg frac: %.4f  max neg: %.4f" % ((X>=0).mean(), -X.min()))
print("class sums sX:", X.sum(1))
print("rows*_u - r1_u (norms):", [round(float(np.linalg.norm(rows_star[u]-R1[u])),4) for u in U],
      " vs ||r1_u||:", [round(float(np.linalg.norm(R1[u])),3) for u in U])
Z = X @ R1.T + b2[None,:]
print("damaged head at class means -> argmax:", Z.argmax(1), " (mislabels:", mis, ")")
Y = X @ rows_star.T
print("repaired head (no bias) at class means -> argmax:", Y.argmax(1))
np.savez("/work/ident2.npz", th=th, X=X, rows_star=rows_star)
