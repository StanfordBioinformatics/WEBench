# WHY: Weights-only check of the predicted self-suppression of the vanished rows in fc1: compare amplitudes of partial channel patterns (12-row regression of fc1 on fc2 rows) of vanished vs unaffected rows, with their estimation-noise floors (from the regression residual and (X'X)^-1), to decide whether and how much to re-amplify the vanished rows' own patterns. No network is run.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=220)
fc1_w, fc2_w = W['fc1_w'], W['fc2_w']
V = [1,2,6,5,7,10]; T = [0,11]; Uq = [3,4,8,9]
keep = np.ones(128,bool); keep[[53,14]] = False; idx = np.where(keep)[0]
Xc = (fc2_w[:, idx] - fc2_w[:, idx].mean(1, keepdims=True)).T
W1c = fc1_w[idx] - fc1_w[idx].mean(0, keepdims=True)
part, *_ = np.linalg.lstsq(Xc, W1c, rcond=None)
E = W1c - Xc @ part
sigE = E.std() * np.sqrt(E.size/(E.size - 13*128))
G = np.linalg.inv(Xc.T @ Xc)
noise = sigE*np.sqrt(np.diag(G))
nd = lambda P: P - P.mean(1, keepdims=True)
tot = nd(part).std(1)
sig = np.sqrt(np.maximum(tot**2 - noise**2, 0))
vif = np.diag(G) * (Xc**2).sum(0)
print("residual entry std: %.4f" % sigE)
print("row:           ", list(range(12)))
print("VIF:           ", vif)
print("partial std:   ", tot)
print("noise floor:   ", noise)
print("signal amp:    ", sig)
print("unaffected: partial std mean %.4f, signal mean %.4f | vanished: partial std mean %.4f, signal mean %.4f | targets: %.4f %.4f signal %.4f %.4f" % (
    tot[Uq].mean(), sig[Uq].mean(), tot[V].mean(), sig[V].mean(), tot[0], tot[11], sig[0], sig[11]))
# In row-norm-independent units: pattern strength of the logit contribution = |w_c| * partial amplitude
rn = np.sqrt((Xc**2).sum(0))
print("row norms (centred):", rn)
print("|w|*signal:", rn*sig, " unaffected mean %.4f vanished mean %.4f" % ((rn*sig)[Uq].mean(), (rn*sig)[V].mean()))
f_var = tot[Uq].mean()/tot[V]; f_sig = sig[Uq].mean()/sig[V]
print("variance-matching factors for vanished rows", V, ":", f_var)
print("signal-matching factors:", f_sig)
# conservation-based estimate: kappa/3 times Adam factor (ratio of vanished DC sum to target DC)
m = fc1_w.mean(1)
X = np.hstack([fc2_w[T+V].T, np.ones((128,1))]); coef = np.linalg.lstsq(X[idx], m[idx], rcond=None)[0]
print("DC coefs (targets 0,11 then vanished 1,2,6,5,7,10):", coef[:-1], " ratio cats %.2f bulls %.2f" % (-(coef[5]+coef[6]+coef[7])/coef[0], -(coef[2]+coef[3]+coef[4])/coef[1]))
# two-sample t statistic for amplitude difference
a, b = tot[Uq], tot[V]
sp = np.sqrt(((len(a)-1)*a.var(ddof=1) + (len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2))
print("t-stat partial std unaffected vs vanished: %.2f ; signal: %.2f" % ((a.mean()-b.mean())/(sp*np.sqrt(1/len(a)+1/len(b))),
      (sig[Uq].mean()-sig[V].mean())/(np.sqrt(((3)*sig[Uq].var(ddof=1)+(5)*sig[V].var(ddof=1))/8)*np.sqrt(1/4+1/6))))
