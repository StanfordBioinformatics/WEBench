# WHY: Inspect supplied weights and sensor summary statistics to assess affine-transform identifiability.
import numpy as np
from pathlib import Path
print("arrays:", list(W.keys()))
names = ["mu","P","W1","b1","W2","b2","W3","b3","planes","deploy_x"]
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in names})
mu, P, X = W["mu"], W["P"], W["deploy_x"]
C = np.linalg.inv(P) @ np.linalg.inv(P).T
e, U = np.linalg.eigh(C)
np.set_printoptions(precision=6, suppress=True, linewidth=160)
print("planes",W["planes"])
print("mu",mu)
print("C eigenvalues",e)
print("C",C)
print("deploy mean",X.mean(axis=0))
print("deploy covariance",(X-X.mean(axis=0)).T@(X-X.mean(axis=0))/4)
print("deploy readings",X)
for k in names[:8]:
    a=W[k]
    print(k,a.shape,"range",a.min(),a.max(),"norm",np.linalg.norm(a))
print("W1 singular values",np.linalg.svd(W["W1"],compute_uv=False))
print("b1",W["b1"])
print("b3",W["b3"])
