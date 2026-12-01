# WHY: Inspect the supplied weight arrays and their scales before choosing weight-only diagnostics.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "mean", float(a.mean()), "std", float(a.std()),
          "min/max", float(a.min()), float(a.max()), "norm", float(np.linalg.norm(a)))
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in W})
