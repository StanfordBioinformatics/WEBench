# WHY: Inspect the supplied weight arrays and their sparsity to identify the source construction.
import numpy as np
from pathlib import Path
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    a = {k: np.asarray(W[k]) for k in ["W","U","b","V","c"]}
else:
    print(repr(W)[:1000])
    raise RuntimeError("Need array access details")
np.savez("/work/source_weights.npz", **a)
for k,v in a.items():
    print(k, v.shape, "nonzero", np.count_nonzero(v), "range", np.min(v), np.max(v))
for i in range(48):
    nz = np.flatnonzero(a["W"][i])
    print(i, "U", a["U"][i].tolist(), "b",a["b"][i],
          "W",[(int(j),float(a["W"][i,j])) for j in nz],
          "V",a["V"][:,i].tolist())
print("c",a["c"])
