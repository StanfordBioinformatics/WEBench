# WHY: Inspect the supplied weight arrays and their sparsity without running a network.
import numpy as np
from pathlib import Path
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W:
        a = W[k]
        print(k, a.shape, "nonzero", np.count_nonzero(a),
              "range", (np.min(a), np.max(a)))
    np.savez("/work/source_weights.npz", **{k: W[k] for k in W})
else:
    print(W)
