# WHY: inspect sizes, value magnitudes, integer/power-of-two structure of all tensors
import numpy as np
for k in sorted(W):
    v = W[k]
    nz = np.abs(v[v!=0])
    print(k, v.shape, "nnz", np.count_nonzero(v), "absmax", (np.abs(v).max() if v.size else 0))
    if nz.size:
        # check powers of two: mantissa should be 1
        m = nz / 2.0**np.floor(np.log2(nz))
        print("   unique mantissas (mod sign):", np.unique(np.abs(m))[:10])
