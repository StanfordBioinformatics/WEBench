# WHY: Inspect the supplied weight arrays and metadata; no network is run.
import numpy as np
from pathlib import Path
print("W object type:", type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    for name in W.keys():
        a = np.asarray(W[name])
        print(name, a.shape, a.dtype)
        print(a)
else:
    print(W)
print("work files:", [str(p) for p in Path("/work").iterdir()])
