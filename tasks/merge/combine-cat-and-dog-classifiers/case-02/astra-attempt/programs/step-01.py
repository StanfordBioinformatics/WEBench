# WHY: Inspect the supplied weights and save a local copy for weight-only analysis.
import numpy as np, os
print(type(W))
print(list(W.keys()))
np.savez("/work/sources.npz", **{k: np.asarray(v) for k,v in W.items()})
for k,v in W.items():
    v=np.asarray(v)
    print(k, v.shape, "norm",round(float(np.linalg.norm(v)),5),
          "mean",round(float(v.mean()),6),"std",round(float(v.std()),6),
          "range",tuple(round(float(t),5) for t in (v.min(),v.max())))
