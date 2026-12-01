# WHY: Inspect supplied arrays and weight spectra without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for name, arr in W.items():
    arr = np.asarray(arr)
    print(name, arr.shape, arr.dtype,
          "min/max", float(arr.min()), float(arr.max()),
          "norm", float(np.linalg.norm(arr)))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
A = np.asarray(W["W"])
s = np.linalg.svd(A, compute_uv=False)
print("W singular values:", s)
print("rank32 relative Frobenius residual:",
      np.sqrt(np.sum(s[32:]**2)/np.sum(s**2)))
print("W column norms as image:\n", np.linalg.norm(A, axis=0).reshape(8,8))
X = np.asarray(W["X_cal"])
print("calibration mean:\n", X.mean(axis=0).reshape(8,8))
print("calibration second moment diagonal:\n", (X**2).mean(axis=0).reshape(8,8))
