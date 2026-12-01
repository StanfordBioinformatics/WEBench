# WHY: Inspect the supplied program and encoding to choose a numerically safe analytic compilation.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()))
E = np.asarray(W["encoding"], dtype=np.float64)
print("encoding condition number:", np.linalg.cond(E))
print("encoding singular values:", np.linalg.svd(E, compute_uv=False))
for name in ("transition_zero", "transition_one"):
    T = np.asarray(W[name])
    print(name, "binary:", bool(np.all((T == 0) | (T == 1))),
          "one-hot rows:", bool(np.all(T.sum(axis=1) == 1)))
print("initial one-hot:", bool(np.all((W["initial"] == 0) | (W["initial"] == 1)) and np.sum(W["initial"]) == 1))
print("accept binary:", bool(np.all((W["accept"] == 0) | (W["accept"] == 1))))
