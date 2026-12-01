# WHY: Inspect the supplied weight arrays and encoding conditioning without evaluating a network.
import numpy as np
from collections.abc import Mapping

print("W type:", type(W))
print("Available arrays:", list(W.keys()))
names = ["transition_zero", "transition_one", "initial", "accept", "encoding", "offset"]
for name in names:
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype)
    if name not in ("encoding", "offset"):
        print(a)
E = np.asarray(W["encoding"], dtype=np.float64)
print("Encoding condition number:", np.linalg.cond(E))
print("Encoding maximum absolute entry:", np.max(np.abs(E)))
print("Offset maximum absolute entry:", np.max(np.abs(W["offset"])))
np.savez("/work/supplied_arrays.npz", **{name: np.asarray(W[name]) for name in names})
