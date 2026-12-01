# WHY: Inspect the supplied weight arrays and encoding conditioning without running a network.
import numpy as np
from pathlib import Path

print("W type:", type(W))
print("W keys:", list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype)
    print(a)
E = np.asarray(W["encoding"], dtype=np.float64)
print("encoding rank:", np.linalg.matrix_rank(E))
print("encoding condition number:", np.linalg.cond(E))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/supplied_arrays.npz", **{
    name: np.asarray(W[name])
    for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset")
})
