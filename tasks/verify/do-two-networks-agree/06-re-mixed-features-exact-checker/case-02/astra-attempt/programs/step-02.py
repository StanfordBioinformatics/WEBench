# WHY: Inspect the supplied weights to plan symbolic analysis, without evaluating a network.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "nonzero", np.count_nonzero(a),
          "min", a.min(), "max", a.max(),
          "distinct", len(np.unique(a)))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/weights_copy.npz", **{k: np.asarray(W[k]) for k in W})
