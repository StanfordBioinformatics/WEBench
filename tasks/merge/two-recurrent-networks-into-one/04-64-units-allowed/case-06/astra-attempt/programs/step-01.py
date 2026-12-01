# WHY: Inspect only supplied weights for sparsity, rank, and structural redundancy.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys", list(W.keys()))
np.savez("/work/sources.npz", **{k:np.array(v) for k,v in W.items()})
for p in ("A","B"):
    print("\nSOURCE",p)
    for name in ("W_ih","W_hh","b_ih","b_hh","V","c"):
        a=np.asarray(W[p+"_"+name])
        print(name, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a), "zeros", np.mean(a==0))
    for g in range(3):
        wi=W[p+"_W_ih"][g*64:(g+1)*64]
        wh=W[p+"_W_hh"][g*64:(g+1)*64]
        print("gate", g, "ih row norms", np.round(np.quantile(np.linalg.norm(wi,axis=1),[0,.1,.25,.5,.75,.9,1]),5))
        print("gate", g, "hh sv", np.round(np.linalg.svd(wh,compute_uv=False),5))
    print("V sv", np.linalg.svd(W[p+"_V"],compute_uv=False))
