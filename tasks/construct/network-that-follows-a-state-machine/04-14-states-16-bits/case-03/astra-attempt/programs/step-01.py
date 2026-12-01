# WHY: Inspect the supplied weight arrays and affine encoding; no network is evaluated.
import numpy as np
from pathlib import Path
print("W type:", type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
        a = np.asarray(W[name])
        print(name, a.shape, a.dtype)
        print(a)
else:
    print(W)
print("work files:", [str(p) for p in Path("/work").iterdir()])
