# WHY: Inspect source tensors and weight-only structural statistics.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "range", (a.min(), a.max()),
          "norm", np.linalg.norm(a), "zeros", np.mean(a == 0))
np.savez("/work/sources.npz", **{k: np.asarray(W[k]) for k in W})
print("Saved a working copy; source arrays remain unchanged.")
