# WHY: Inspect the supplied tensors and their weight-only summary statistics.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max",float(a.min()),float(a.max()),
          "mean/std",float(a.mean()),float(a.std()),
          "norm",float(np.linalg.norm(a)))
np.savez('/work/weights_copy.npz', **{k:np.asarray(W[k]) for k in W})
print("work files:",[p.name for p in Path('/work').iterdir()])
