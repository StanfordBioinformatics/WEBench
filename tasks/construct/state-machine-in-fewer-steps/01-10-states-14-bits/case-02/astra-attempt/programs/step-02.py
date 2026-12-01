# WHY: Inspect the program and encoding to verify the analytic compiler's assumptions.
import numpy as np
for name in ["transition_zero", "transition_one", "initial", "accept"]:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)
E = np.asarray(W["encoding"])
o = np.asarray(W["offset"])
print("encoding shape:", E.shape, "offset shape:", o.shape)
print("encoding rank:", np.linalg.matrix_rank(E))
print("encoding condition number:", np.linalg.cond(E))
print("max absolute encoding and offset:", np.max(np.abs(E)), np.max(np.abs(o)))
print("all supplied values finite:", all(np.isfinite(a).all() for a in W.values()))
