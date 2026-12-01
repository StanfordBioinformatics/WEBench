# WHY: Inspect the supplied weight arrays and sparse connectivity to recover the source construction.
import numpy as np
from pathlib import Path
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W.keys():
        a=np.asarray(W[k]); print(k,a.shape,a.dtype)
print("Files:", list(Path("/work").iterdir()))
