# WHY: Inspect the supplied weight arrays and save a local copy for algebraic analysis.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for key in W:
    a = np.asarray(W[key])
    print(key, a.shape, a.dtype, "nonzero", np.count_nonzero(a),
          "range", (a.min(), a.max()))
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in W})
