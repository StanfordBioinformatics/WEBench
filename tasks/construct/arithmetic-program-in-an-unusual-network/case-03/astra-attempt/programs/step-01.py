# WHY: Inspect formal coefficients and bounds to choose an analytic encoding; no network is run.
import numpy as np
from collections.abc import Mapping

print("W container:", type(W).__name__)
if hasattr(W, "keys"):
    print("Available arrays:", list(W.keys()))
for name in ("A", "B", "c", "C", "d", "radius"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype,
          "min", float(a.min()), "max", float(a.max()),
          "max_abs", float(np.max(np.abs(a))))
A = np.asarray(W["A"])
B = np.asarray(W["B"])
c = np.asarray(W["c"])
C = np.asarray(W["C"])
bounds = np.sum(np.abs(A), axis=0) + np.sum(np.abs(B), axis=0) + np.abs(c)
print("Direct preactivation box bounds: min/max", float(bounds.min()), float(bounds.max()))
print("A spectral norm:", float(np.linalg.norm(A, 2)))
print("C largest absolute column sum:", float(np.sum(np.abs(C), axis=0).max()))
print("radius:", np.asarray(W["radius"]).tolist())
