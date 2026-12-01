# WHY: Inspect the supplied arrays and their weight-only statistics.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "mean", float(a.mean()), "std", float(a.std()),
          "min", float(a.min()), "max", float(a.max()), "norm", float(np.linalg.norm(a)))
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in W})
