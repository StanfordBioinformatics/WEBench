# WHY: Consistency analysis of returned source outputs (passes 1-8): compare the slope of mean probe logit vs squared row norm with the weights-only prediction -kappa*mean_activation, and decompose the mean logit into the ones-direction part and the remainder. Analysis only; no weights are set from this.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
src = np.load("/work/probe_source_1_8.npz"); Z = src["Z"]; Hh = src["H"]
fc2_w = np.array(W['fc2_w']); fc2_b = np.array(W['fc2_b'])
n=128; u1=np.ones(n)/np.sqrt(n)
Wt = fc2_w - fc2_w.mean(0, keepdims=True); Wp = Wt - np.outer(Wt@u1,u1); kd = np.sum(Wp**2,1)
dc = np.load("/work/design_consts.npz"); kappa = float(dc["kappa"])
zbar = Z.mean(0); mbar = Hh.mean()
X = np.vstack([kd, np.ones(20)]).T
sl, ic = np.linalg.lstsq(X, zbar, rcond=None)[0]
print("mean activation %.3f ; weights-only prediction of slope = -kappa*mbar = %.3f ; measured slope of mean probe logit vs Kperp = %.3f (corr %.3f)" % (mbar, -kappa*mbar, sl, np.corrcoef(zbar, kd)[0,1]))
ones_part = mbar*fc2_w.sum(1)                 # contribution of the ones-direction component of the mean activation
rest = zbar - fc2_b - ones_part               # contribution of the non-uniform part of the mean activation
print("ones-direction part of mean logit:", ones_part)
print("remaining part (non-uniform mean activation):", rest)
print("corr(ones part, Kperp) = %.3f ; corr(rest, Kperp) = %.3f ; sd ones part %.3f, sd rest %.3f" % (np.corrcoef(ones_part, kd)[0,1], np.corrcoef(rest, kd)[0,1], ones_part.std(), rest.std()))
# log-mean-exp of each source logit over probes (marginal mass per breed on the probe set)
lme = np.log(np.mean(np.exp(Z - np.logaddexp.reduce(Z,axis=1,keepdims=True)), 0))
print("log mean softmax prob per breed over probes:", lme)
