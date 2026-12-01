# WHY: Inspect the supplied tensors and establish weight-only scale statistics.
import numpy as np
print(type(W))
print(list(W.keys()))
for k, v in W.items():
    a = np.asarray(v)
    print(k, a.shape, "mean", round(float(a.mean()),6),
          "std", round(float(a.std()),6),
          "min", round(float(a.min()),6), "max", round(float(a.max()),6))
np.savez("/work/weights.npz", **W)
