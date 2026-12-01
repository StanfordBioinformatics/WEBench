# WHY: inspect how the weights are exposed and their basic structure (shapes, zero patterns, magnitude ranges) to plan the exact symbolic analysis
import numpy as np, os
try:
    print(type(W))
    keys = list(W.keys()) if hasattr(W, 'keys') else dir(W)
    print(keys)
except Exception as e:
    print("W not available:", e)
    print(os.listdir('/work'))
for k in keys:
    a = np.asarray(W[k])
    nz = np.count_nonzero(a)
    print(k, a.shape, a.dtype, "nonzeros:", nz, "of", a.size, "absmax:", np.abs(a).max(), "absmin_nz:", np.abs(a[a!=0]).min() if nz else None)
print(os.listdir('/work'))
