# WHY: Inspect supplied arrays and weight spectra without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for name, arr in W.items():
    arr = np.asarray(arr)
    print(name, arr.shape, arr.dtype, "range", (float(arr.min()), float(arr.max())),
          "norm", float(np.linalg.norm(arr)))
A = np.asarray(W["W"])
s = np.linalg.svd(A, compute_uv=False)
print("W singular values:", s)
print("rank32 relative squared residual:", np.sum(s[32:]**2)/np.sum(s**2))
X = np.asarray(W["X_cal"])
print("cal mean image:", X.mean(axis=0).reshape(8,8))
print("cal pixel second moments:", (X**2).mean(axis=0).reshape(8,8))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
