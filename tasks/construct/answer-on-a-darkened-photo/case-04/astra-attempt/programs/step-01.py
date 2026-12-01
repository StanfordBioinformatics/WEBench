# WHY: Inspect supplied parameter shapes and magnitudes without evaluating the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())), "norm",float(np.linalg.norm(a)))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
