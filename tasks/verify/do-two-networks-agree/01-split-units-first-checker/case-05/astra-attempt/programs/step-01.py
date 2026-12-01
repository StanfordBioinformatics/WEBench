# WHY: Inspect the supplied weight arrays and their structure before algebraic equivalence analysis.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("names:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype,
          "nonzero", np.count_nonzero(a),
          "range", (float(a.min()), float(a.max())))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/weights_copy.npz", **{name: np.asarray(W[name]) for name in W})
