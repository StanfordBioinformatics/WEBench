# WHY: Inspect the supplied weight arrays and their numerical structure without evaluating either network.
import numpy as np
from pathlib import Path

print("W type:", type(W))
print("Keys:", list(W.keys()))
for name in W:
    a = W[name]
    nz = a[a != 0]
    print(name, a.shape, "nonzero", nz.size,
          "range", (float(a.min()), float(a.max())),
          "minabs_nonzero", float(np.min(np.abs(nz))) if nz.size else 0,
          "unique", np.unique(a).size)
Path("/work").mkdir(exist_ok=True)
np.savez("/work/weights_copy.npz", **{k: np.asarray(W[k]) for k in W})
