# WHY: Inspect only the supplied weights for sparsity, scale, and low-rank structure.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("W type:", type(W))
print("keys:", list(W.keys()))
np.savez("/work/sources.npz", **{k: np.asarray(W[k]) for k in W.keys()})
for name in W.keys():
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(),a.max()), "norm", np.linalg.norm(a), "zero%", np.mean(a == 0))
    if a.ndim == 2:
        s = np.linalg.svd(a,compute_uv=False)
        print(" singular values:", np.round(s,6))
for p in ["A","B"]:
    print("\n",p,"unit stats")
    ih=np.asarray(W[p+"_W_ih"]).reshape(3,64,8)
    hh=np.asarray(W[p+"_W_hh"]).reshape(3,64,64)
    for i in range(64):
        print(i, "ih",np.round(np.linalg.norm(ih[:,i,:],axis=1),4),
              "hh_row",np.round(np.linalg.norm(hh[:,i,:],axis=1),4),
              "hh_col",np.round(np.linalg.norm(hh[:,:,i],axis=1),4),
              "V",np.round(np.asarray(W[p+"_V"])[:,i],4))
