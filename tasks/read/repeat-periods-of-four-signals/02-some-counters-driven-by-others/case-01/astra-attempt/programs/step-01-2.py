# WHY: Inspect the supplied arrays to identify the recurrence mechanism without executing it.
import numpy as np
from collections.abc import Mapping
print("W container type:", type(W))
if isinstance(W, Mapping):
    print("keys:", list(W))
    for k in ("W", "b", "V", "c", "h0"):
        a = np.asarray(W[k])
        print(k, a.shape)
        print(a)
    np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in ("W","b","V","c","h0")})
else:
    print("Available names:", sorted(k for k in globals() if not k.startswith("_")))
    print("W:", W)
