# WHY: Inspect only supplied weights and verify the algebraic prerequisites for the construction.
import numpy as np
print("W type:", type(W))
print("W keys:", list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype)
    if name != "encoding":
        print(a)
E = np.asarray(W["encoding"], dtype=np.float64)
print("encoding rank:", np.linalg.matrix_rank(E))
print("encoding condition number:", np.linalg.cond(E))
