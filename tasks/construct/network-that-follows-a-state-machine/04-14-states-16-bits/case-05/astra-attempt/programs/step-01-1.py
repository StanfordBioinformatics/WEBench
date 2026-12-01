# WHY: Inspect the supplied weights and encoding conditioning without evaluating a network.
import numpy as np
from collections.abc import Mapping
print("W type:", type(W))
if isinstance(W, Mapping):
    print("W keys:", list(W.keys()))
    for name in ["transition_zero", "transition_one", "initial", "accept", "encoding", "offset"]:
        a = np.asarray(W[name])
        print(name, "shape", a.shape, "dtype", a.dtype)
        print(a)
    E = np.asarray(W["encoding"])
    print("encoding singular values:", np.linalg.svd(E, compute_uv=False))
    print("encoding condition:", np.linalg.cond(E))
    np.savez("/work/supplied_arrays.npz", **{
        name: np.array(W[name], dtype=np.float64, copy=True)
        for name in ["transition_zero", "transition_one", "initial", "accept", "encoding", "offset"]
    })
else:
    print("W attributes:", dir(W))
