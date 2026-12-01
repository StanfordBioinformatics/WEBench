# WHY: Inspect formal coefficient shapes and magnitudes for the analytic construction; no network is evaluated.
import numpy as np

for name in ("A", "B", "c", "C", "d", "radius"):
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype,
          "finite:", bool(np.isfinite(a).all()),
          "max_abs:", float(np.max(np.abs(a))))
print("A maximum absolute column sum:",
      float(np.max(np.sum(np.abs(W["A"]), axis=0))))
print("radius:", np.asarray(W["radius"]))
