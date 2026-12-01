# WHY: Inspect the supplied program and encoding to construct weights algebraically, without running a network.
import numpy as np
print("Available arrays:", list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    if name != "encoding":
        print(a)
E = np.asarray(W["encoding"], dtype=np.float64)
s = np.linalg.svd(E, compute_uv=False)
print("Encoding singular value range:", s[-1], s[0])
print("Encoding condition number:", s[0] / s[-1])
