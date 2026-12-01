# WHY: Inspect supplied arrays, weight spectra, and input summary statistics without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    v = np.asarray(W[k])
    print(k, v.shape, v.dtype, "min", float(v.min()), "max", float(v.max()), "norm", float(np.linalg.norm(v)))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
w = np.asarray(W["W"])
s = np.linalg.svd(w, compute_uv=False)
print("W singular values:", s)
x = np.asarray(W["X_cal"])
mean = x.mean(axis=0)
second = x.T @ x / len(x)
print("Input mean image:\n", mean.reshape(8,8))
print("Second-moment eigenvalues:", np.linalg.eigvalsh(second)[::-1])
print("Bias:", np.asarray(W["b"]))
print("M singular values:", np.linalg.svd(W["M"], compute_uv=False))
print("L singular values:", np.linalg.svd(W["L"], compute_uv=False))
