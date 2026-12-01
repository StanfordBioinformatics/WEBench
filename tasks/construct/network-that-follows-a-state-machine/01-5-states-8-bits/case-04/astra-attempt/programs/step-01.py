# WHY: Inspect the supplied program and encoding to construct weights algebraically, without running a network.
import numpy as np
print("Available arrays:", list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)
E = np.asarray(W["encoding"], dtype=np.float64)
print("Encoding rank:", np.linalg.matrix_rank(E))
print("Encoding condition number:", np.linalg.cond(E))
