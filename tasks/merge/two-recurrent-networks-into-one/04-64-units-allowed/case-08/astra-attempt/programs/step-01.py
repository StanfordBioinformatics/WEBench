# WHY: Inspect supplied weights, their scales and ranks without running either network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for name in W:
    a=np.asarray(W[name])
    print(name, a.shape, "range", (a.min(),a.max()), "norm", np.linalg.norm(a),
          "zero fraction", np.mean(a==0))
    if a.ndim==2:
        s=np.linalg.svd(a,compute_uv=False)
        print(" singular values:",np.round(s,5))
np.savez("/work/sources.npz",**{k:np.asarray(W[k]) for k in W})
print("work files",list(Path("/work").iterdir()))
