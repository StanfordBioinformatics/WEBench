# WHY: Inspect the supplied arrays and weight spectra without running the network.
import numpy as np
import os
print("W container:", type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
print("work files:", os.listdir("/work"))
for name in ["W", "b", "M", "a", "L", "d", "D1", "e1", "D2", "e2", "X_cal"]:
    arr = np.asarray(W[name])
    print(name, arr.shape, arr.dtype, "norm", np.linalg.norm(arr),
          "min", arr.min(), "max", arr.max())
weights = np.asarray(W["W"])
s = np.linalg.svd(weights, compute_uv=False)
print("W singular values:", s)
X = np.asarray(W["X_cal"])
mean = X.mean(axis=0)
cov = (X-mean).T @ (X-mean) / len(X)
moment = X.T @ X / len(X)
print("mean image:", mean.reshape(8,8))
print("cov eigenvalues:", np.linalg.eigvalsh(cov)[::-1])
print("moment eigenvalues:", np.linalg.eigvalsh(moment)[::-1])
np.savez("/work/stats.npz", mean=mean, cov=cov, moment=moment)
np.save("/work/cal.npy", X)
