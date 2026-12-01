# WHY: Inspect supplied parameter arrays and weight-matrix spectra without evaluating either network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for name in W:
    a=np.asarray(W[name])
    print(name, a.shape, "range", (float(a.min()),float(a.max())), "mean/std", (float(a.mean()),float(a.std())))
    if a.ndim>=2:
        s=np.linalg.svd(a.reshape(a.shape[0],-1),compute_uv=False)
        e=np.cumsum(s*s)/np.sum(s*s)
        print("  ranks for energy .5,.8,.9,.95,.99:", [int(np.searchsorted(e,p)+1) for p in [.5,.8,.9,.95,.99]])
np.savez('/work/source_weights.npz',**{k:np.array(W[k]) for k in W})
print("Saved a working copy of source weights.")
