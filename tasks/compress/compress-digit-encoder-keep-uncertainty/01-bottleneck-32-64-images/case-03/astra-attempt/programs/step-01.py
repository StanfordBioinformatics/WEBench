# WHY: Inspect supplied arrays and calibration mean/covariance without evaluating the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    z = np.asarray(W[k])
    print(k, z.shape, z.dtype, "norm", float(np.linalg.norm(z)), "range", float(z.min()), float(z.max()))
X = W["X_cal"]
C = X.T @ X / len(X)
print("pixel mean:\n", X.mean(0).reshape(8,8))
print("pixel second moment:\n", np.diag(C).reshape(8,8))
s = np.linalg.svd(W["W"], compute_uv=False)
ev = np.linalg.eigvalsh(C)[::-1]
print("W singular values:", s)
print("calibration second-moment eigenvalues:", ev)
print("W rank32 tail energy fraction:", np.sum(s[32:]**2)/np.sum(s**2))
print("input rank32 tail energy fraction:", np.sum(ev[32:])/np.sum(ev))
np.savez("/work/statistics.npz", mean=X.mean(0), second=C,
         covariance=np.cov(X, rowvar=False, bias=True))
np.save("/work/calibration.npy", X)
