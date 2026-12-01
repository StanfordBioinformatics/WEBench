# WHY: Inspect the supplied arrays and basic weight statistics without evaluating the network.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in W})
