# WHY: Inspect supplied weight tensors and box bounds without evaluating a network.
import numpy as np
from pathlib import Path
print("W keys:", list(W.keys()))
for k in ["src_W", "src_b", "src_A", "src_c", "box_lo", "box_hi", "calibration"]:
    x = np.asarray(W[k])
    print(k, x.shape, x.dtype, "min/max", x.min(), x.max())
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W.keys()})
B = np.column_stack((W["src_W"], W["src_b"]))
n = np.linalg.norm(B, axis=1)
a = np.linalg.norm(W["src_A"], axis=0)
print("input row norm quantiles:", np.quantile(n, [0,.1,.25,.5,.75,.9,1]))
print("output column norm quantiles:", np.quantile(a, [0,.1,.25,.5,.75,.9,1]))
U = B / n[:,None]
cos = U @ U.T
np.fill_diagonal(cos, 0)
nearest = np.max(np.abs(cos), axis=1)
print("nearest absolute cosine quantiles:", np.quantile(nearest, [0,.1,.25,.5,.75,.9,1]))
print("pairs with absolute cosine > .99:")
for i,j in zip(*np.where(np.triu(np.abs(cos) > .99, 1))):
    print(i, j, "cos", cos[i,j], "norms", n[i], n[j],
          "output norms", a[i], a[j])
