# WHY: Inspect available weight arrays and weight-only spectra without running the network.
import numpy as np
from pathlib import Path
print("W container:", type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    arrays = {k: np.asarray(W[k]) for k in W.keys()}
else:
    print("W shape:", getattr(W, "shape", None))
    arrays = {k: np.asarray(globals()[k]) for k in
              ["W","b","M","a","L","d","D1","e1","D2","e2","X_cal"]}
for k, v in arrays.items():
    print(k, v.shape, "range", (float(v.min()), float(v.max())),
          "norm", float(np.linalg.norm(v)))
np.savez("/work/source_arrays.npz", **arrays)
A = arrays["W"]
s = np.linalg.svd(A, compute_uv=False)
print("W singular values:", np.round(s, 4))
print("W residual squared fraction at rank32:", np.sum(s[32:]**2)/np.sum(s**2))
X = arrays["X_cal"]
mean = X.mean(axis=0)
cov = (X-mean).T @ (X-mean)/len(X)
print("calibration mean grid:\n", np.round(mean.reshape(8,8),3))
print("calibration variance grid:\n", np.round(np.diag(cov).reshape(8,8),3))
print("calibration covariance eigenvalues:", np.round(np.linalg.eigvalsh(cov)[::-1],4))
np.save("/work/calibration.npy", X)
