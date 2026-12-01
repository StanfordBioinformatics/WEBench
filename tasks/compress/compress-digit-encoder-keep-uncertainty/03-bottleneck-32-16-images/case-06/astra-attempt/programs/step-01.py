# WHY: Inspect supplied arrays and spectra without evaluating the network on inputs.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    v = W[k]
    print(k, v.shape, v.dtype, "range", float(v.min()), float(v.max()),
          "norm", float(np.linalg.norm(v)))
np.savez("/work/source_arrays.npz", **{k: W[k] for k in W})
A = W["W"]
s = np.linalg.svd(A, compute_uv=False)
print("W singular values:", s)
print("W rank32 relative residual:", np.linalg.norm(s[32:])/np.linalg.norm(s))
X = W["X_cal"]
print("Calibration pixel means:\n", X.mean(axis=0).reshape(8,8))
print("Calibration pixel standard deviations:\n", X.std(axis=0).reshape(8,8))
C = X.T @ X / len(X)
print("Calibration second-moment eigenvalues:", np.linalg.eigvalsh(C)[::-1])
np.save("/work/cal.npy", X)
