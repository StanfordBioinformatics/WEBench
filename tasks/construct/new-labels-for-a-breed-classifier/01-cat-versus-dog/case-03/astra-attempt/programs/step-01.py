# WHY: Inspect supplied weight shapes and head geometry; this does not run the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "range", (float(a.min()), float(a.max())),
          "mean", float(a.mean()), "std", float(a.std()))
np.savez('/work/source_weights.npz', **{name: np.asarray(W[name]) for name in W})
