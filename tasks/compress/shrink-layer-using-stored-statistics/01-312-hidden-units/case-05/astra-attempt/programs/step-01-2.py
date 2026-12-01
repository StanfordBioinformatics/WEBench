# WHY: Inspect supplied weights to prepare a weight-only Gaussian-moment calculation.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", float(a.min()), float(a.max()))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
