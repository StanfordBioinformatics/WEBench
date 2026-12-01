# WHY: Inspect supplied arrays and weight spectra without evaluating the network.
import numpy as np, os
from collections.abc import Mapping
print("W container:", type(W))
if isinstance(W, Mapping):
    print("keys:", list(W.keys()))
    arrays = {k: np.asarray(v) for k, v in W.items()}
else:
    raise RuntimeError("Expected the supplied arrays in a mapping.")
for k, v in arrays.items():
    print(k, v.shape, v.dtype, "range", float(v.min()), float(v.max()),
          "norm", float(np.linalg.norm(v)))
np.savez("/work/source_arrays.npz", **arrays)
A = arrays["W"]
s = np.linalg.svd(A, compute_uv=False)
print("W singular values:", np.round(s, 5))
print("rank-32 Frobenius residual ratio:", np.linalg.norm(s[32:])/np.linalg.norm(s))
X = arrays["X_cal"]
print("calibration mean image:\n", np.round(X.mean(axis=0).reshape(8,8), 3))
print("calibration pixel second moments:\n", np.round((X*X).mean(axis=0).reshape(8,8), 3))
print("bias quantiles:", np.quantile(arrays["b"], [0,.1,.25,.5,.75,.9,1]))
