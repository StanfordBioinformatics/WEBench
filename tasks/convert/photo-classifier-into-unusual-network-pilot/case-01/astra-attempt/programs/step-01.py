# WHY: Inspect the supplied weight tensors and available task metadata; no network is evaluated.
import os
import numpy as np
print("work files:", os.listdir("/work"))
print("W type:", type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a))
    if a.size <= 32:
        print(a)
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
