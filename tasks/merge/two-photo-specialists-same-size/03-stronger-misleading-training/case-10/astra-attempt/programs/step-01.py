# WHY: Inspect supplied weight shapes, sparsity, and magnitudes to identify weight-only merge structure.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    x=np.asarray(W[k])
    print(k, x.shape, "norm",round(float(np.linalg.norm(x)),5),
          "range",tuple(round(float(v),6) for v in (x.min(),x.max())),
          "zero_frac",round(float(np.mean(x==0)),5))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
