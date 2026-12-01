# WHY: Inspect formal coefficients and the proved bound to choose a safe analytic encoding.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
print("Available arrays:", list(W.keys()))
for name in ("A", "B", "c", "C", "d", "radius"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype,
          "min", float(a.min()), "max", float(a.max()))
A = np.asarray(W["A"])
B = np.asarray(W["B"])
c = np.asarray(W["c"])
bound = np.abs(A).sum(axis=0) + np.abs(B).sum(axis=0) + np.abs(c)
print("Coefficient-derived maximum |preactivation| bound:", float(bound.max()))
print("Maximum absolute column sum of A:", float(np.abs(A).sum(axis=0).max()))
np.savez("/work/formal_coefficients.npz",
         **{name: np.asarray(W[name]) for name in ("A", "B", "c", "C", "d", "radius")})
