# WHY: Inspect the supplied weight shapes and magnitudes before constructing analytic selector gates.
import numpy as np
print("Available arrays:", sorted(W.keys()))
for name in sorted(W.keys()):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype,
          "min", np.min(a), "max", np.max(a))
print("selector_bit:", np.asarray(W["selector_bit"]).tolist())
