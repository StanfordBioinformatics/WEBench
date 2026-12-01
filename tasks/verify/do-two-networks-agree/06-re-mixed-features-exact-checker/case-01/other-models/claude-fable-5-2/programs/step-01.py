# WHY: Inspect the supplied weight arrays (shapes, sparsity, value ranges, zero rows/cols) to understand the structure of networks A and B before any analysis.
import numpy as np
try:
    print(type(W))
    keys = list(W.keys())
    print(keys)
except Exception as e:
    print("W not directly available:", e)
    import os
    print(os.listdir('.'))
    print(os.listdir('/work'))
for k in keys:
    a = np.array(W[k])
    print(k, a.shape, a.dtype, "nnz=", np.count_nonzero(a), "min=", a.min(), "max=", a.max(), "absmin_nz=", (np.abs(a[a!=0]).min() if np.count_nonzero(a) else None))
# save for later blocks
np.savez('/work/weights.npz', **{k: np.array(W[k]) for k in keys})
