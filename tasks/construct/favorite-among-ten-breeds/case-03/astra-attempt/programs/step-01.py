# WHY: Inspect supplied weight statistics and save a local copy for weight-only analysis.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
names = list(W.keys())
print(names)
for k in names:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()),
          "norm", float(np.linalg.norm(a)))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in names})
