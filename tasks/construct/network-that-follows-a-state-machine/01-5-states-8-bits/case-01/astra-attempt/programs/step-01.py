# WHY: Read the supplied program and affine encoding; this does not run a network.
import numpy as np
from pathlib import Path

print("W type:", type(W))
if hasattr(W, "keys"):
    print("W keys:", list(W.keys()))
    for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
        a = np.asarray(W[name])
        print(name, a.shape, a.dtype)
        print(a)
        np.save("/work/source_" + name + ".npy", a)
else:
    print("Available /work files:", [str(p) for p in Path("/work").iterdir()])
