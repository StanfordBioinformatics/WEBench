# WHY: Inspect the supplied program and encoding to construct weights algebraically, without evaluating any network.
import numpy as np
print("Arrays:", list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype)
    if name != "encoding":
        print(a)
E = np.asarray(W["encoding"])
print("Encoding singular values:", np.linalg.svd(E, compute_uv=False))
print("Encoding max absolute entry:", np.max(np.abs(E)))
