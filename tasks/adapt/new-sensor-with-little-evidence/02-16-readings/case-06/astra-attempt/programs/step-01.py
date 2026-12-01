# WHY: Inspect the supplied arrays and sensor summary statistics; no network is evaluated.
import numpy as np
from pathlib import Path
print("keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", (float(a.min()), float(a.max())))
mu=np.asarray(W["mu"])
P=np.asarray(W["P"])
C=np.linalg.solve(P, np.linalg.solve(P, np.eye(12)).T)
X=np.asarray(W["deploy_x"])
m=X.mean(axis=0)
S=np.cov(X,rowvar=False,ddof=1)
np.set_printoptions(precision=5,suppress=True,linewidth=170)
print("planes:\n",W["planes"])
print("mu:",mu)
print("source covariance eigenvalues:",np.linalg.eigvalsh(C))
print("source covariance:\n",C)
print("deployment mean:",m)
print("deployment covariance eigenvalues:",np.linalg.eigvalsh(S))
print("deployment covariance:\n",S)
np.savez("/work/source.npz",**{k:np.asarray(W[k]) for k in W})
np.savez("/work/stats.npz",C=C,mean=m,S=S,n=np.array(len(X)))
