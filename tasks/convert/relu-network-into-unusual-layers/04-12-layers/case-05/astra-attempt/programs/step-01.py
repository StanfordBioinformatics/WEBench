# WHY: Inspect the supplied weights and architecture without evaluating either network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype)
    print(a)
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
