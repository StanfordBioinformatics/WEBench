# WHY: Inspect supplied weights and metadata to derive the source mechanism algebraically.
import numpy as np
from pathlib import Path
print("W container:", type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    for k in W.keys():
        a = np.asarray(W[k])
        print(k, a.shape, a.dtype)
        print(a)
else:
    print(W)
print("work files:", list(Path("/work").iterdir()))
