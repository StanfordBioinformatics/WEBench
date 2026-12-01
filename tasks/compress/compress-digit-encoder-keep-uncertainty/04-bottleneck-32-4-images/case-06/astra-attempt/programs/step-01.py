# WHY: Inspect the supplied arrays and weight spectra without running the network.
import numpy as np
from pathlib import Path

print("W container:", type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    arrays = {k: np.asarray(W[k]) for k in W.keys()}
else:
    raise RuntimeError("Expected the supplied arrays in a mapping named W.")
np.savez("/work/source_arrays.npz", **arrays)
for k, v in arrays.items():
    print(k, v.shape, "range", float(v.min()), float(v.max()),
          "norm", float(np.linalg.norm(v)))
for k in ["W", "M", "L", "D1", "D2"]:
    s = np.linalg.svd(arrays[k], compute_uv=False)
    print(k, "singular values:", np.round(s, 5))
x = arrays["X_cal"]
print("calibration mean:\n", np.round(x.mean(axis=0).reshape(8,8), 3))
print("W column norms:\n", np.round(np.linalg.norm(arrays["W"], axis=0).reshape(8,8), 3))
print("D2 row norms:\n", np.round(np.linalg.norm(arrays["D2"], axis=1).reshape(8,8), 3))
np.save("/work/calibration.npy", x)
