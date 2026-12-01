# WHY: Inspect supplied arrays and sensor moments to assess what affine calibration the evidence supports.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", float(a.min()), float(a.max()))
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in W})
mu=np.asarray(W["mu"])
P=np.asarray(W["P"])
C=np.linalg.inv(P)@np.linalg.inv(P).T
X=np.asarray(W["deploy_x"])
print("planes",W["planes"])
print("mu",mu)
print("source covariance eigenvalues",np.linalg.eigvalsh(C))
print("source covariance\n",C)
print("deployment mean",X.mean(0))
print("deployment covariance\n",np.cov(X,rowvar=False,ddof=0))
print("deployment readings\n",X)
