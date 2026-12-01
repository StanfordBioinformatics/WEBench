# WHY: Inspect supplied arrays and first/second moments to assess identifiability of the sensor change.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", float(a.min()), float(a.max()))
mu=np.array(W["mu"])
P=np.array(W["P"])
C=np.linalg.inv(P) @ np.linalg.inv(P).T
X=np.array(W["deploy_x"])
m=X.mean(axis=0)
S=np.cov(X,rowvar=False,bias=False)
print("planes:",W["planes"])
print("mu:",mu)
print("source covariance eigenvalues:",np.linalg.eigvalsh(C))
print("source std:",np.sqrt(np.diag(C)))
print("deployment mean:",m)
print("deployment std:",np.sqrt(np.diag(S)))
print("deployment covariance eigenvalues:",np.linalg.eigvalsh(S))
np.savez("/work/source.npz",**{k:np.array(W[k]) for k in W})
np.savez("/work/moments.npz",C=C,m=m,S=S)
