# WHY: Inspect supplied weight tensors and calibration ranges; no network is evaluated.
import numpy as np
print("Keys:", list(W.keys()))
for k in W:
    v = np.asarray(W[k])
    print(k, v.shape, "min", v.min(), "max", v.max(), "norm", np.linalg.norm(v))
    if v.ndim == 1:
        print(v)
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k, v in W.items()})
