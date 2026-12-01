# WHY: Inspect source weight shapes, scales, sparsity, and spectra to identify weight-only merge mechanisms.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a), "zeros", np.mean(a == 0))
np.savez("/work/sources.npz", **{k: np.asarray(W[k]) for k in W})
for p in ("A", "B"):
    print("\n", p)
    for key in ("W_ih", "W_hh", "V"):
        a=np.asarray(W[p+"_"+key])
        print(key, "singular values", np.round(np.linalg.svd(a,compute_uv=False),6))
    v=np.linalg.norm(W[p+"_V"],axis=0)
    print("output col norms", np.round(v,5))
