# WHY: Inspect formal coefficients and their domain bounds; no network is evaluated.
import numpy as np

print("Available arrays:", list(W.keys()))
for name in ("A", "B", "c", "C", "d", "radius"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype,
          "min", float(a.min()), "max", float(a.max()))
A = np.asarray(W["A"])
B = np.asarray(W["B"])
c = np.asarray(W["c"])
bound = np.abs(A).sum(axis=0) + np.abs(B).sum(axis=0) + np.abs(c)
print("Direct domain bound on |preactivation|+1:", float(bound.max() + 1))
print("Supplied radius:", np.asarray(W["radius"]))
print("A spectral norm:", float(np.linalg.norm(A, 2)))
