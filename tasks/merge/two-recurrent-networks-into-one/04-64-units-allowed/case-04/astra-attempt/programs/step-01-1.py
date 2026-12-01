# WHY: Inspect source parameter structure and save a local read-only-equivalent copy for later weight-only analysis.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
np.savez("/work/sources.npz", **{k: np.asarray(v) for k,v in W.items()})
for k,v in W.items():
    a=np.asarray(v)
    print(k, a.shape, "min/max", a.min(), a.max(), "norm", np.linalg.norm(a),
          "zero_fraction", np.mean(a==0))
for p in ("A","B"):
    print("\n",p)
    for name in ("W_ih","W_hh","V"):
        a=np.asarray(W[p+"_"+name])
        s=np.linalg.svd(a,compute_uv=False)
        print(name, "singular values",np.round(s,6))
    a=np.asarray(W[p+"_W_hh"]).reshape(3,64,64)
    print("recurrent row norms", np.round(np.linalg.norm(a,axis=2),4))
