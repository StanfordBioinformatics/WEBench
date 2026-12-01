# WHY: Validation analysis on returned source logits (128 probes): is the covariance of the source logits across probe images proportional to the fc2 Gram matrix (isotropy of feature variation inside the fc2 row space), and is Var(z_a - z_b) across probes proportional to |w_a - w_b|^2 across the 10 class pairs (the quantity that sets the per-class offset correction)? Analysis only; nothing is set from it.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
src = np.load("/work/probe_source_1_8.npz"); Z = src["Z"]; Hh = src["H"]
fc2_w = np.array(W['fc2_w'])
classes = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
n=128; u1=np.ones(n)/np.sqrt(n)
Wt = fc2_w - fc2_w.mean(0, keepdims=True); Wp = Wt - np.outer(Wt@u1,u1); Kp = Wp@Wp.T
Zc = Z - Z.mean(1, keepdims=True)            # remove per-image common shift (argmax-irrelevant)
C = np.cov(Zc.T)
iu = np.triu_indices(20, 1)
print("corr(offdiag cov of logits, offdiag Kperp) = %.3f ; corr(diag) = %.3f" % (np.corrcoef(C[iu], Kp[iu])[0,1], np.corrcoef(np.diag(C), np.diag(Kp))[0,1]))
a_fit = (C*Kp).sum()/(Kp*Kp).sum()
print("least-squares scale C ~ a*Kperp: a = %.2f ; relative residual %.3f" % (a_fit, np.linalg.norm(C-a_fit*Kp)/np.linalg.norm(C)))
# pairwise differences: all 190 breed pairs
dv = np.array([np.var(Z[:,i]-Z[:,j]) for i,j in zip(*iu)]); dk = np.array([np.sum((Wp[i]-Wp[j])**2) for i,j in zip(*iu)])
print("all 190 breed pairs: corr(Var(z_i - z_j), |w_i - w_j|^2) = %.3f ; mean ratio %.2f (sd %.2f)" % (np.corrcoef(dv, dk)[0,1], (dv/dk).mean(), (dv/dk).std()))
cv = np.array([np.var(Z[:,a]-Z[:,b]) for a,b in classes]); ck = np.array([np.sum((Wp[a]-Wp[b])**2) for a,b in classes])
print("10 class pairs: Var(z_a - z_b) =", cv); print("               |Delta|^2      =", ck); print("               ratio          =", cv/ck, " corr %.3f" % np.corrcoef(cv, ck)[0,1])
# same after dividing each image's logits by its mean activation (scale-normalised)
Zn = Z/Hh.mean(1, keepdims=True)
cvn = np.array([np.var(Zn[:,a]-Zn[:,b]) for a,b in classes])
print("scale-normalised ratio:", cvn/ck, " corr %.3f" % np.corrcoef(cvn, ck)[0,1])
