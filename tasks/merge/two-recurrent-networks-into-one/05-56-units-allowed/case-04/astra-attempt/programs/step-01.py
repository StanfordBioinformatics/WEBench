# WHY: Inspect the supplied weight arrays for sparsity, scale, and algebraic redundancy.
import numpy as np
from pathlib import Path
print("Keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (float(a.min()),float(a.max())),
          "norm",float(np.linalg.norm(a)), "zeros",float(np.mean(a==0)))
np.savez("/work/sources.npz", **{k:np.asarray(W[k]) for k in W})
for p in ("A","B"):
    print("\nSOURCE",p)
    for k in ("W_ih","W_hh","V"):
        a=np.asarray(W[p+"_"+k])
        s=np.linalg.svd(a,compute_uv=False)
        print(k,"singular values",np.round(s,6))
    v=np.linalg.norm(W[p+"_V"],axis=0)
    print("output column norms",np.round(v,5))
