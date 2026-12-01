# WHY: Inspect supplied arrays and their weight/data-summary statistics without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    v = np.asarray(W[k])
    print(k, v.shape, v.dtype, "min/max", float(v.min()), float(v.max()),
          "norm", float(np.linalg.norm(v)))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
