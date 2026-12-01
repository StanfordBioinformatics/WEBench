# WHY: Inspect supplied arrays and compute moment statistics; no network is evaluated.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    v = np.asarray(W[k])
    print(k, v.shape, v.dtype, "range", (float(v.min()), float(v.max())))
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
C = np.linalg.inv(P) @ np.linalg.inv(P).T
X = np.asarray(W["deploy_x"])
print("planes", W["planes"])
print("mu", mu)
print("C eigenvalues", np.linalg.eigvalsh(C))
print("C", C)
print("deploy mean", X.mean(0))
print("deploy covariance", np.cov(X, rowvar=False, bias=True))
print("deploy centered singular values", np.linalg.svd(X-X.mean(0), compute_uv=False))
np.savez("/work/source.npz", **{k: np.asarray(W[k]) for k in W})
np.savez("/work/moments.npz", C=C, m=X.mean(0), S=np.cov(X, rowvar=False, bias=True))
