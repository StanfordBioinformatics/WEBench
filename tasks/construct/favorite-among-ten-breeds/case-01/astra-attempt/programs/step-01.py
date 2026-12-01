# WHY: Inspect supplied parameter statistics and weight-matrix spectra only.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W), list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())))
    if a.ndim>=2:
        s=np.linalg.svd(a.reshape(a.shape[0],-1),compute_uv=False)
        print("  singular values:",np.round(s[:12],4),
              "energy ranks:", [int(np.searchsorted(np.cumsum(s*s)/np.sum(s*s),p)+1) for p in [.5,.9,.99]])
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
