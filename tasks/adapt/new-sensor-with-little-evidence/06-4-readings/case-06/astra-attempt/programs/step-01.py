# WHY: Inspect weight-derived covariance and supplied-data summaries to assess sensor identifiability.
import numpy as np
from pathlib import Path
print("keys", list(W.keys()))
for k in W:
    a = W[k]
    print(k, a.shape, a.dtype, "norm", np.linalg.norm(a), "range", (a.min(), a.max()))
P = W["P"]
C = np.linalg.inv(P) @ np.linalg.inv(P).T
print("mu", W["mu"])
print("planes", W["planes"])
print("covariance eigenvalues", np.linalg.eigvalsh(C))
print("covariance", C)
X = W["deploy_x"]
print("deployment mean", X.mean(0))
print("deployment centered singular values", np.linalg.svd(X-X.mean(0),compute_uv=False))
print("deployment covariance", (X-X.mean(0)).T@(X-X.mean(0))/len(X))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
np.save("/work/source_cov.npy", C)
