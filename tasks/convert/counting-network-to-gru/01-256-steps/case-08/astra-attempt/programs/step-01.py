# WHY: Inspect the supplied weight arrays and their sparse structure.
import numpy as np
from pathlib import Path
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W:
        a=np.asarray(W[k])
        print(k, a.shape, a.dtype)
    np.savez("/work/source.npz", **{k:np.asarray(W[k]) for k in ["W","U","b","V","c"]})
else:
    print(W)
print("files", list(Path("/work").iterdir()))
