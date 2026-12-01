# WHY: Inspect supplied weights and permitted data summary statistics without running the network.
import numpy as np
from pathlib import Path

print(type(W))
print(list(W.keys()))
for name in W:
    z = np.asarray(W[name])
    print(name, z.shape, z.dtype, "range", float(z.min()), float(z.max()),
          "norm", float(np.linalg.norm(z)))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k, v in W.items()})

A = np.asarray(W["W"])
X = np.asarray(W["X_cal"])
mean = X.mean(axis=0)
C = X.T @ X / len(X)
cov = C - np.outer(mean, mean)
np.savez("/work/input_summaries.npz", mean=mean, second=C, cov=cov)
print("W singular values:", np.linalg.svd(A, compute_uv=False))
print("Second-moment eigenvalues:", np.linalg.eigvalsh(C)[::-1])
print("Mean image:", mean.reshape(8, 8))
print("Pixel standard deviations:", np.sqrt(np.maximum(np.diag(cov), 0)).reshape(8, 8))
