# WHY: Inspect supplied weight statistics; this uses weights only, not network activations.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "mean",round(float(a.mean()),5),"std",round(float(a.std()),5),
          "min/max",round(float(a.min()),4),round(float(a.max()),4),
          "norm",round(float(np.linalg.norm(a)),4))
np.savez("/work/weights.npz", **{k:np.asarray(W[k]) for k in W})
