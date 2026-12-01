# WHY: Inspect formal coefficients and numerical scales; no network is evaluated.
import numpy as np

print("Available arrays:", list(W.keys()))
for name in ("A", "B", "c", "C", "d", "radius"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype,
          "finite", bool(np.all(np.isfinite(a))),
          "max_abs", float(np.max(np.abs(a))))
A = np.asarray(W["A"])
C = np.asarray(W["C"])
print("A maximum absolute column sum:", float(np.max(np.sum(np.abs(A), axis=0))))
print("C maximum absolute column sum:", float(np.max(np.sum(np.abs(C), axis=0))))
print("radius:", np.asarray(W["radius"]))
