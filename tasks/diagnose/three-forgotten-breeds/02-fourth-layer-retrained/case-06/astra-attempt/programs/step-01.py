# WHY: Inspect the supplied weight arrays and their scale before choosing weight-only diagnostics.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "mean", float(a.mean()), "std", float(a.std()),
          "min", float(a.min()), "max", float(a.max()))
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in W})
