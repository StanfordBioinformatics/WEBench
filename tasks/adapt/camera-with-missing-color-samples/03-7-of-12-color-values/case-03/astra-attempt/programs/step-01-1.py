# WHY: Inspect supplied camera matrices and weight statistics for an analytic adaptation.
import numpy as np
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
print("keys", list(W.keys()))
R = np.asarray(W['cam_resp'])
np.set_printoptions(precision=7, suppress=True, linewidth=150)
print("cam_resp:\n", R)
for a in range(2):
    for b in range(2):
        r = R[a,b]
        print("site", (a,b), "rank", np.linalg.matrix_rank(r), "sv", np.linalg.svd(r, compute_uv=False), "row sums", r.sum(axis=1))
C = W['conv1_w'].reshape(96,12)
print("conv1 singular values", np.linalg.svd(C, compute_uv=False))
for key in ['conv1_w','bn1_g','bn1_b','bn1_mean','bn1_var']:
    x = np.asarray(W[key])
    print(key, "min/max/mean/std", x.min(), x.max(), x.mean(), x.std())
np.savez('/work/source_arrays.npz', **{k: np.array(v, dtype=np.float64) for k,v in W.items() if k!='cam_resp'})
np.save('/work/cam_resp.npy', R)
