# WHY: Inspect supplied weight arrays and spectral structure without running the network.
import numpy as np
from pathlib import Path
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W:
        q = np.asarray(W[k])
        print(k, q.shape, q.dtype, "norm", np.linalg.norm(q), "minmax", (q.min(), q.max()))
    np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
else:
    print("W shape", getattr(W, "shape", None))
    print("Available array names:", [(k, getattr(v, "shape", None)) for k,v in list(globals().items()) if isinstance(v,np.ndarray)])
