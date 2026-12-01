# WHY: Inspect source weight shapes, scales, sparsity, and singular values to identify weight-level structure.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in W:
    a=np.asarray(W[name])
    print(name, a.shape, "min/max", (a.min(),a.max()), "norm",np.linalg.norm(a),
          "zero fraction", np.mean(a==0))
    if a.ndim==2:
        s=np.linalg.svd(a,compute_uv=False)
        print("  singular values:",np.round(s,5))
np.savez("/work/sources.npz",**{k:np.asarray(W[k]) for k in W})
