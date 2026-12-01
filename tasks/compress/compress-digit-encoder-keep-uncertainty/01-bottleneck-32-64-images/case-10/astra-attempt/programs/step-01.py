# WHY: Inspect available arrays and weight/input-moment spectra without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    z = np.asarray(W[k])
    print(k, z.shape, z.dtype, "norm", float(np.linalg.norm(z)), "range", float(z.min()), float(z.max()))
A = np.asarray(W["W"])
X = np.asarray(W["X_cal"])
C = X.T @ X / len(X)
m = X.mean(axis=0)
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
np.savez("/work/input_moments.npz", mean=m, second=C, covariance=C-np.outer(m,m))
print("W singular values", np.linalg.svd(A,compute_uv=False))
print("input second-moment eigenvalues", np.linalg.eigvalsh(C)[::-1])
print("M row norms", np.linalg.norm(W["M"],axis=1))
print("L row norms", np.linalg.norm(W["L"],axis=1))
print("b", W["b"])
print("a,d", W["a"], W["d"])
