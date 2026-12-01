# WHY: Inspect the supplied weights and their scales; this does not run the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "mean/std", round(float(a.mean()),5), round(float(a.std()),5),
          "range", np.round([a.min(),a.max()],4), "norm", round(float(np.linalg.norm(a)),4))
np.savez("/work/weights_copy.npz", **{k:np.asarray(W[k]) for k in W})
