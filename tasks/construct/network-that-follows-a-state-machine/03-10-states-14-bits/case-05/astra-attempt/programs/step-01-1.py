# WHY: Inspect the supplied program and input encoding; this does not run a network.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)
print("encoding condition number:", np.linalg.cond(np.asarray(W["encoding"])))
print("work files:", [p.name for p in Path("/work").iterdir()])
