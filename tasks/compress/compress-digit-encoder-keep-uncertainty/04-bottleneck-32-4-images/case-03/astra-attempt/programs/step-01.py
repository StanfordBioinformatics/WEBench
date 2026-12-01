# WHY: Inspect supplied weight arrays and spectra; no network evaluation.
import numpy as np
from pathlib import Path
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    arrays = {k: np.asarray(W[k]) for k in W.keys()}
else:
    raise RuntimeError("Expected named weight arrays.")
for k, v in arrays.items():
    print(k, v.shape, v.dtype, "min/max", float(v.min()), float(v.max()), "norm", float(np.linalg.norm(v)))
np.savez("/work/source_arrays.npz", **arrays)
w = arrays["W"]
s = np.linalg.svd(w, compute_uv=False)
print("W singular values:", s)
print("rank32 relative Frobenius residual:", np.linalg.norm(s[32:])/np.linalg.norm(s))
print("bias:", arrays["b"])
x = arrays["X_cal"]
print("calibration mean image:\n", x.mean(axis=0).reshape(8,8))
print("calibration second-moment diagonal:\n", (x*x).mean(axis=0).reshape(8,8))
