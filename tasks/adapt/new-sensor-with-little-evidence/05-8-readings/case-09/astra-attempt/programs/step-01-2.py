# WHY: Inspect source covariance and deployment summary statistics without running a network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys", list(W.keys()))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
mu=np.asarray(W["mu"])
P=np.asarray(W["P"])
C=np.linalg.inv(P.T @ P)
X=np.asarray(W["deploy_x"])
S=np.cov(X,rowvar=False,bias=True)
print("planes",W["planes"])
print("mu",mu)
print("C eigenvalues",np.linalg.eigvalsh(C))
print("C",C)
print("deploy mean",X.mean(0))
print("deploy sample covariance",S)
for k in ["W1","b1","W2","b2","W3","b3"]:
    a=np.asarray(W[k]); print(k,"norm",np.linalg.norm(a),"min,max",a.min(),a.max())
print("W1 singular values",np.linalg.svd(W["W1"],compute_uv=False))
np.savez("/work/moments.npz",C=C,m=X.mean(0),S=S)
