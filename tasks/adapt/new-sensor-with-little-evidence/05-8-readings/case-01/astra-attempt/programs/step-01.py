# WHY: Inspect weight metadata and sensor moments; no network outputs or activations are computed.
import numpy as np
from pathlib import Path
print("W keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", float(np.min(a)), float(np.max(a)), "norm", float(np.linalg.norm(a)))
mu=np.asarray(W["mu"]); P=np.asarray(W["P"]); X=np.asarray(W["deploy_x"])
C=np.linalg.inv(P)@np.linalg.inv(P).T
S=np.cov(X,rowvar=False,bias=True)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("planes:",W["planes"])
print("mu:",mu)
print("source covariance eigenvalues:",np.linalg.eigvalsh(C))
print("source covariance:\n",C)
print("deployment mean:",X.mean(axis=0))
print("deployment covariance:\n",S)
print("deployment covariance eigenvalues:",np.linalg.eigvalsh(S))
np.savez("/work/source_arrays.npz", **{k:np.asarray(v) for k,v in W.items()})
np.savez("/work/moments.npz",C=C,S=S,m=X.mean(axis=0))
