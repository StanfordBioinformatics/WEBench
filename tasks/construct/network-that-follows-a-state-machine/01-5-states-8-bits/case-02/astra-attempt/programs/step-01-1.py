# WHY: Inspect the supplied program and affine encoding to construct weights algebraically, without running a network.
import numpy as np
from pathlib import Path

print("W type:", type(W))
if hasattr(W, "keys"):
    print("W keys:", list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype)
    print(a)
E = np.asarray(W["encoding"], dtype=np.float64)
print("Encoding rank:", np.linalg.matrix_rank(E))
print("Encoding condition number:", np.linalg.cond(E))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz",
         **{name: np.asarray(W[name]) for name in
            ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset")})
