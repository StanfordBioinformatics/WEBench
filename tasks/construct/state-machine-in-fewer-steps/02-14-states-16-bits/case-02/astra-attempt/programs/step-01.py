# WHY: Inspect the supplied arrays and encoding conditioning before constructing weights algebraically.
import os
import numpy as np

print("W type:", type(W))
if hasattr(W, "keys"):
    print("W keys:", list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype,
          "min:", a.min(), "max:", a.max())
    if name in ("transition_zero", "transition_one"):
        print("one-hot rows:", np.all((a == 0) | (a == 1)) and np.all(a.sum(axis=1) == 1))
    if name in ("initial", "accept"):
        print("values:", a)
E = np.asarray(W["encoding"], dtype=np.float64)
print("encoding condition number:", np.linalg.cond(E))
print("encoding infinity norm:", np.linalg.norm(E, ord=np.inf))
print("/work files:", os.listdir("/work"))
