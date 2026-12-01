# WHY: Inspect the supplied program and affine encoding to design an exact compiler.
import numpy as np
from pathlib import Path

print("W type:", type(W))
print("W keys:", list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)
print("Encoding condition number:", np.linalg.cond(np.asarray(W["encoding"])))
print("Work files:", [str(p) for p in Path("/work").iterdir()])
