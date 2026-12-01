# WHY: Inspect source weight scales and structure to guide weight-only compression.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (float(a.min()), float(a.max())),
          "mean/std", (float(a.mean()), float(a.std())),
          "norm", float(np.linalg.norm(a)))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
