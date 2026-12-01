# WHY: Inspect the supplied arrays and encoding conditioning before algebraic compilation; no network is evaluated.
import numpy as np
from collections.abc import Mapping
print("W type:", type(W))
if isinstance(W, Mapping):
    print("Keys:", list(W.keys()))
    for k in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
        a = np.asarray(W[k])
        print(k, "shape", a.shape, "dtype", a.dtype)
        if k != "encoding":
            print(a)
    E = np.asarray(W["encoding"], dtype=np.float64)
    print("Encoding singular values:", np.linalg.svd(E, compute_uv=False))
    print("Encoding condition number:", np.linalg.cond(E))
else:
    print(W)
