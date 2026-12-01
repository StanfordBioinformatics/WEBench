# WHY: Inspect only the formal coefficient arrays and radius before constructing the symbolic compilation.
import numpy as np

for name in ("A", "B", "c", "C", "d", "radius"):
    a = np.asarray(W[name])
    print(name, "shape=", a.shape, "dtype=", a.dtype,
          "finite=", bool(np.isfinite(a).all()),
          "max_abs=", float(np.max(np.abs(a))))
A = np.asarray(W["A"])
print("A_max_absolute_column_sum=", float(np.max(np.sum(np.abs(A), axis=0))))
print("radius=", np.asarray(W["radius"]).tolist())
