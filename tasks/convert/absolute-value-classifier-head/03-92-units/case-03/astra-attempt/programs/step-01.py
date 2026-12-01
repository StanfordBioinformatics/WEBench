# WHY: Inspect supplied weight arrays and domain bounds; no network is evaluated.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", a.min(), a.max(), "norm", np.linalg.norm(a))
import os
os.makedirs("/work",exist_ok=True)
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in W})
