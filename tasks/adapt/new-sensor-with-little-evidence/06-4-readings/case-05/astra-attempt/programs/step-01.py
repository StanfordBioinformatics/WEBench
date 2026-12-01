# WHY: Inspect source weights and supplied-data moments; no network is evaluated.
import numpy as np
from pathlib import Path
print("W keys:", list(W.keys()))
np.savez("/work/source.npz", **{k: np.asarray(W[k]) for k in W.keys()})
mu=np.asarray(W["mu"]); P=np.asarray(W["P"])
C=np.linalg.inv(P)@np.linalg.inv(P).T
X=np.asarray(W["deploy_x"])
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("planes",W["planes"])
print("mu",mu)
print("covariance eigenvalues",np.linalg.eigvalsh(C))
print("covariance",C)
print("deploy mean",X.mean(0))
print("deploy covariance",np.cov(X,rowvar=False,bias=True))
for k in ["P","W1","b1","W2","b2","W3","b3"]:
    a=np.asarray(W[k])
    print(k, "shape",a.shape,"range",a.min(),a.max(),"norm",np.linalg.norm(a))
    if a.ndim==2: print("singular values",np.linalg.svd(a,compute_uv=False))
    else: print(a)
