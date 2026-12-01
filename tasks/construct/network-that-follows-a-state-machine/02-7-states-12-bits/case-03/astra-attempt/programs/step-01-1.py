# WHY: Locate and inspect the supplied program and encoding arrays; no network is evaluated.
import os
import numpy as np
print("W available:", "W" in globals())
if "W" in globals():
    print("W type:", type(W))
    if hasattr(W, "keys"):
        print("W keys:", list(W.keys()))
        for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
            if name in W:
                a = np.asarray(W[name])
                print(name, a.shape, a.dtype, "\n", a)
print("/work files:", os.listdir("/work"))
