# WHY: Weights-only test of asymmetry (ReLU-mask effect) in the fc1 damage: split each target row into its positive and negative parts as separate regressors for (a) fc1 row means and (b) the partial channel patterns, and compare slopes/DC/group-score components on the two sides. No network is run.
import sys; sys.path.insert(0,'/work')
import numpy as np, ext
np.set_printoptions(precision=4, suppress=True, linewidth=220)
fc1_w, fc1_b, fc2_w = W['fc1_w'], W['fc1_b'], W['fc2_w']
keep = np.ones(128,bool); keep[[53,14]] = False; idx = np.where(keep)[0]
m = fc1_w.mean(1)
def cen(v): return v - v[idx].mean()
w0 = cen(fc2_w[0]); w11 = cen(fc2_w[11]); cats = cen(fc2_w[[5,7,10]].sum(0)); bulls = cen(fc2_w[[1,2,6]].sum(0))
pos = lambda v: np.maximum(v, 0); neg = lambda v: np.minimum(v, 0)
def fit(cols, names, y=m):
    X = np.hstack([np.array(cols).T, np.ones((128,1))])[idx]
    coef, res, rk, sv = np.linalg.lstsq(X, y[idx], rcond=None)
    pred = X @ coef; rss = ((y[idx]-pred)**2).sum(); tss = ((y[idx]-y[idx].mean())**2).sum()
    cov = rss/(len(idx)-X.shape[1]) * np.linalg.inv(X.T@X)
    se = np.sqrt(np.diag(cov))
    print("  R2=%.3f resid sd=%.4f |" % (1-rss/tss, np.sqrt(rss/len(idx))), ", ".join("%s=%.3f(%.3f)" % (n, c, s) for n, c, s in zip(names+['const'], coef, se)))
    return coef, rss
print("row-mean regressions:")
c_lin, rss_lin = fit([w0, w11, cats, bulls], ['w0','w11','cats','bulls'])
c_pw, rss_pw = fit([pos(w0), neg(w0), pos(w11), neg(w11), cats, bulls], ['w0+','w0-','w11+','w11-','cats','bulls'])
c_pw2, rss_pw2 = fit([pos(w0), neg(w0), pos(w11), neg(w11), pos(cats), neg(cats), pos(bulls), neg(bulls)], ['w0+','w0-','w11+','w11-','cats+','cats-','bulls+','bulls-'])
F = ((rss_lin-rss_pw)/2)/(rss_pw/(len(idx)-7)); print("  F-test linear vs split targets: F=%.2f (2,%d dof)" % (F, len(idx)-7))
# uncentred split (split at raw zero of the faulty weights, and at the estimated healthy zero)
for label, shift0, shift11 in [("split at raw 0", fc2_w[0,idx].mean(), fc2_w[11,idx].mean()), ("split at healthy-0 (raw - 0.03)", fc2_w[0,idx].mean()-0.03, fc2_w[11,idx].mean()-0.035)]:
    a0 = w0 + shift0; a11 = w11 + shift11
    print(label); fit([pos(a0), neg(a0), pos(a11), neg(a11), cats, bulls], ['w0+','w0-','w11+','w11-','cats','bulls'])
print("bias regressions:")
fit([w0, w11, cats, bulls], ['w0','w11','cats','bulls'], y=fc1_b)
fit([pos(w0), neg(w0), pos(w11), neg(w11), cats, bulls], ['w0+','w0-','w11+','w11-','cats','bulls'], y=fc1_b)
# partial channel patterns with split target regressors
others = [cen(fc2_w[j]) for j in [1,2,3,4,5,6,7,8,9,10]]
Xs = np.array([pos(w0), neg(w0), pos(w11), neg(w11)] + others).T[idx]
W1c = fc1_w[idx] - fc1_w[idx].mean(0, keepdims=True)
Xs_c = Xs - Xs.mean(0, keepdims=True)
B = np.linalg.lstsq(Xs_c, W1c, rcond=None)[0]
extra, kap, part = ext.fc1_terms(W, f_v=None)
S0 = -extra[0][1][:128]; S11 = -extra[1][1][:128]
nd = lambda v: v - v.mean()
pc = nd(fc1_w[idx].sum(0)/np.sqrt(len(idx)))
sl = lambda y, s: float((nd(y)@s)/(s@s))
for nm, r, S in [('w0+',0,S0), ('w0-',1,S0), ('w11+',2,S11), ('w11-',3,S11)]:
    print("split partial pattern %s: DC %.3f std %.3f slope on own group score %.3f slope on pc %.3f" % (nm, B[r].mean(), nd(B[r]).std(), sl(B[r], S), sl(B[r], pc)))
print("unsplit: row0 DC %.3f std %.3f slope S0 %.3f pc %.3f | row11 DC %.3f std %.3f slope S11 %.3f pc %.3f" % (part[0].mean(), nd(part[0]).std(), sl(part[0],S0), sl(part[0],pc), part[11].mean(), nd(part[11]).std(), sl(part[11],S11), sl(part[11],pc)))
print("n units with w0>0: %d, w11>0: %d ; norms pos/neg parts w0: %.3f %.3f w11: %.3f %.3f" % ((w0[idx]>0).sum(), (w11[idx]>0).sum(), np.linalg.norm(pos(w0)[idx]), np.linalg.norm(neg(w0)[idx]), np.linalg.norm(pos(w11)[idx]), np.linalg.norm(neg(w11)[idx])))
