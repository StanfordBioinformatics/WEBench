# WHY: Inspect the supplied weight arrays and save a local copy for weight-only analysis.
import numpy as np
from pathlib import Path
print(type(W))
names = list(W.keys())
print(names)
np.savez('/work/weights.npz', **{k: np.asarray(W[k]) for k in names})
for k in names:
    a = np.asarray(W[k])
    print(k, a.shape, "mean", round(float(a.mean()),5), "std", round(float(a.std()),5),
          "range", np.round([a.min(),a.max()],4))
