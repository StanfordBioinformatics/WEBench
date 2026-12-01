# WHY: Inspect only the supplied weight tensors and their sparsity; no network is evaluated.
import numpy as np
from collections.abc import Mapping
print(type(W))
if isinstance(W, Mapping):
    print(W.keys())
    a = {k: np.asarray(W[k]) for k in ("W","U","b","V","c")}
else:
    print(dir(W))
    raise RuntimeError("Need the array-container interface.")
np.savez("/work/source_weights.npz", **a)
for i in range(44):
    row = a["W"][i]
    nz = [(int(j), float(row[j])) for j in np.flatnonzero(row)]
    print(i, "U", a["U"][i].tolist(), "b", a["b"][i], "W", nz, "V", a["V"][:,i].tolist())
print("c", a["c"])
