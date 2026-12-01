# WHY: Inspect tensor shapes, weight spectra, and permitted calibration summary statistics.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k, v in W.items()})
for k, v in W.items():
    v = np.asarray(v)
    print(k, v.shape, v.dtype, "range", float(v.min()), float(v.max()),
          "norm", float(np.linalg.norm(v)))
A = np.asarray(W["W"])
X = np.asarray(W["X_cal"])
m = X.mean(axis=0)
C = X.T @ X / len(X)
Cc = C - np.outer(m, m)
np.savez("/work/input_statistics.npz", mean=m, second_moment=C, covariance=Cc)
s = np.linalg.svd(A, compute_uv=False)
print("W singular values", np.round(s, 5))
print("second-moment eigenvalues", np.round(np.linalg.eigvalsh(C)[::-1], 7))
print("mean image", np.round(m.reshape(8, 8), 3))
print("rms image", np.round(np.sqrt(np.diag(C)).reshape(8, 8), 3))
print("head norms", np.linalg.norm(W["M"], axis=1), np.linalg.norm(W["L"], axis=1))
print("bias percentiles", np.quantile(W["b"], [0, .1, .25, .5, .75, .9, 1]))
