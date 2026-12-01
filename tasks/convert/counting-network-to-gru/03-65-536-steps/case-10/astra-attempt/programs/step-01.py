# WHY: Inspect the supplied weight arrays and their sparsity; no network execution.
import numpy as np
from pathlib import Path
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W:
        a = np.asarray(W[k])
        print(k, a.shape, "nonzero", np.count_nonzero(a), "range", (a.min(), a.max()))
    np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
else:
    print(W)
