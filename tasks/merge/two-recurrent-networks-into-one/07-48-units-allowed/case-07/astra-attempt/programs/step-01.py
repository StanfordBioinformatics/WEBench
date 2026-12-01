# WHY: Inspect source weights, sparsity, and matrix spectra without running either network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for p in ("A","B"):
    print("\nSOURCE",p)
    for suffix in ("W_ih","W_hh","b_ih","b_hh","V","c"):
        a=np.asarray(W[p+"_"+suffix])
        print(suffix, a.shape, "range", (a.min(),a.max()), "norm",np.linalg.norm(a),
              "zeros",np.mean(a==0))
        if a.ndim==2:
            print(" singular values:",np.round(np.linalg.svd(a,compute_uv=False),6))
np.savez("/work/sources.npz",**{k:np.array(v) for k,v in W.items()})
