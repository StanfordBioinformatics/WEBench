# WHY: Inspect supplied arrays and weight spectra; no network is evaluated.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    q = np.asarray(W[k])
    print(k, q.shape, q.dtype, "range", (q.min(), q.max()), "norm", np.linalg.norm(q))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
A = np.asarray(W["W"])
X = np.asarray(W["X_cal"])
C = X.T @ X / len(X)
s = np.linalg.svd(A, compute_uv=False)
ev = np.linalg.eigvalsh(C)[::-1]
print("W singular values:", s)
print("Calibration second-moment eigenvalues:", ev)
print("Pixel means:", X.mean(axis=0).reshape(8,8))
print("b:", W["b"])
print("M row norms:", np.linalg.norm(W["M"],axis=1))
print("L row norms:", np.linalg.norm(W["L"],axis=1))
print("a,d:", W["a"], W["d"])
