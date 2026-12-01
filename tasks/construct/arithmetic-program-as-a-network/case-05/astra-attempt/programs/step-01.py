# WHY: Inspect only the formal coefficient arrays and their magnitudes before constructing the exact hinge representation.
import numpy as np
for name in ("A", "B", "c", "C", "d", "radius"):
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype,
          "max_abs:", float(np.max(np.abs(a))))
A = np.asarray(W["A"])
print("State-map infinity-norm bound (row-vector layout):",
      float(np.max(np.sum(np.abs(A), axis=0))))
