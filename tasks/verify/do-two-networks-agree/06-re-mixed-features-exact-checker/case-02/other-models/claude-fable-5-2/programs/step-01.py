# WHY: Inspect the weights of A and B (sparsity, zero rows/columns, bias signs, value ranges) to understand how the two networks are structured and related; weight-only analysis.
import numpy as np
try:
    W
except NameError:
    import glob, os
    print("W not preloaded; files:", glob.glob('/work/*'))
    raise
print(type(W))
keys = list(W.keys()) if hasattr(W, 'keys') else None
print(keys)
for k in keys:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "nnz=%d" % np.count_nonzero(a), "min=%.6g max=%.6g" % (a.min(), a.max()), "absmin_nz=%.6g" % (np.abs(a[a != 0]).min() if np.count_nonzero(a) else 0))
for N in "AB":
    for l in (1, 2, 3):
        Wl = np.asarray(W[f"{N}_W{l}"]); bl = np.asarray(W[f"{N}_b{l}"])
        zr = np.sum(~Wl.any(axis=1)); zc = np.sum(~Wl.any(axis=0))
        print(N, l, "zero rows:", zr, "zero cols:", zc, "bias>0:", int((bl > 0).sum()), "bias<0:", int((bl < 0).sum()), "bias==0:", int((bl == 0).sum()))
        nnz_per_row = (Wl != 0).sum(axis=1)
        print("   nnz per row: min %d max %d mean %.1f" % (nnz_per_row.min(), nnz_per_row.max(), nnz_per_row.mean()))
    W4 = np.asarray(W[f"{N}_W4"]); print(N, "W4 nnz", np.count_nonzero(W4), "b4", np.asarray(W[f"{N}_b4"]))
import os
print(os.listdir('/work'))
