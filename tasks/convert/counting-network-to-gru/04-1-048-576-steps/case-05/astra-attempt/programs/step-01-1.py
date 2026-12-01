# WHY: Inspect only the supplied weights and their sparse structure.
import numpy as np
from pathlib import Path
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W.keys():
        a=np.asarray(W[k])
        print(k, a.shape, a.dtype)
    np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
else:
    print(repr(W)[:2000])
