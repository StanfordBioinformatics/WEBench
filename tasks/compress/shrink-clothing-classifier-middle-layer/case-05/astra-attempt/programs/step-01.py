# WHY: Inspect supplied weights and their spectra without evaluating any network.
import numpy as np
import os
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, "norm", np.linalg.norm(a), "min/max", a.min(), a.max())
    if a.ndim==2:
        s=np.linalg.svd(a,compute_uv=False)
        print("singular values:", np.round(s[:35],5))
        print("rank6 energy fraction:", np.sum(s[:6]**2)/np.sum(s**2))
print("work files:", os.listdir("/work"))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k],dtype=np.float64) for k in W})
