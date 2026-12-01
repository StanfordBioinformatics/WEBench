# WHY: Inspect the provided weight arrays and their numerical structure without evaluating either network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "nnz", np.count_nonzero(a),
          "min", np.min(a), "max", np.max(a),
          "unique", len(np.unique(a)))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/weights_copy.npz", **{k: np.asarray(v) for k,v in W.items()})
