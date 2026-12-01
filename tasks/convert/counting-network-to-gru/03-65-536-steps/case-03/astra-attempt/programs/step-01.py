# WHY: Inspect the supplied weight arrays and their sparsity; this does not execute a network.
import numpy as np
from pathlib import Path
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W:
        a = np.asarray(W[k])
        print(k, a.shape, "nonzeros", np.count_nonzero(a))
    np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
else:
    print(W)
print("files", list(Path("/work").iterdir()))
