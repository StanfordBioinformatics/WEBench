# WHY: Inspect only the formal coefficients and certified bound; no network is run.
import numpy as np
print("Available arrays:", list(W.keys()))
for name in ("A", "B", "c", "C", "d", "radius"):
    arr = np.asarray(W[name])
    print(name, "shape", arr.shape, "dtype", arr.dtype,
          "min", float(arr.min()), "max", float(arr.max()),
          "maxabs", float(np.max(np.abs(arr))))
A = np.asarray(W["A"])
B = np.asarray(W["B"])
c = np.asarray(W["c"])
print("Independent domain bound on |preactivation|+1:",
      float(np.max(np.sum(np.abs(A), axis=0) +
                   np.sum(np.abs(B), axis=0) + np.abs(c)) + 1.0))
print("Max column absolute sum of A:",
      float(np.max(np.sum(np.abs(A), axis=0))))
print("Max column absolute sum of C:",
      float(np.max(np.sum(np.abs(W["C"]), axis=0))))
