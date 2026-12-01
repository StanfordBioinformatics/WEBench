# WHY: Compute analytic decoder-prior moments and weight diagnostics, without running a network.
import numpy as np
from scipy.special import ndtr
from scipy.stats import multivariate_normal
A = np.load("/work/source_arrays.npz")
D1, D2, e1, e2 = [A[k] for k in ("D1","D2","e1","e2")]
Q = D1 @ D1.T
sd = np.sqrt(np.diag(Q))
t = e1 / sd
phi = np.exp(-t*t/2)/np.sqrt(2*np.pi)
hm = sd*phi + e1*ndtr(t)
H2 = np.empty((128,128))
for i in range(128):
    H2[i,i] = (sd[i]**2+e1[i]**2)*ndtr(t[i])+e1[i]*sd[i]*phi[i]
    for j in range(i):
        r = np.clip(Q[i,j]/(sd[i]*sd[j]), -1+1e-12, 1-1e-12)
        s = np.sqrt(1-r*r)
        ai, aj = t[i], t[j]
        pij = multivariate_normal.cdf([ai,aj], mean=[0.,0.],
                                     cov=[[1.,r],[r,1.]], maxpts=200000,
                                     abseps=1e-10, releps=1e-10)
        u, v = (aj-r*ai)/s, (ai-r*aj)/s
        val = sd[i]*sd[j]*(
            (r+ai*aj)*pij + ai*phi[j]*ndtr(v)
            + aj*phi[i]*ndtr(u)
            + s*phi[i]*np.exp(-u*u/2)/np.sqrt(2*np.pi))
        H2[i,j] = H2[j,i] = val
HC = H2-np.outer(hm,hm)
gcov = D2 @ HC @ D2.T
gcov = (gcov+gcov.T)/2
gmean = D2 @ hm + e2
X=A["X_cal"]
xm=X.mean(axis=0)
xc=(X-xm).T@(X-xm)/len(X)
print("cal covariance trace", np.trace(xc), "mean norm^2", xm@xm)
print("analytic decoder covariance trace", np.trace(gcov), "mean norm^2", gmean@gmean)
print("analytic decoder mean", gmean.reshape(8,8))
print("analytic decoder pixel std", np.sqrt(np.maximum(0,np.diag(gcov))).reshape(8,8))
print("decoder covariance eigenvalues", np.linalg.eigvalsh(gcov)[::-1])
print("decoder output weight singular values", np.linalg.svd(D2,compute_uv=False))
print("M row norms", np.linalg.norm(A["M"],axis=1))
print("L row norms", np.linalg.norm(A["L"],axis=1))
B = D2.T@D2
Jmetric = D1.T @ ((B+np.diag(np.diag(B)))/4) @ D1
print("decoder sensitivity diagonal", np.diag(Jmetric))
np.savez("/work/moments.npz", gmean=gmean, gcov=gcov, xmean=xm, xcov=xc,
         Jmetric=Jmetric)
np.save("/work/cal.npy", X)
