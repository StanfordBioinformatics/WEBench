# WHY: Inspect supplied weights without computing network outputs or activations.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", float(a.min()), float(a.max()),
          "mean", float(a.mean()), "std", float(a.std()),
          "norm", float(np.linalg.norm(a)))
np.savez("/work/source_copy.npz", **{k: np.asarray(W[k]) for k in W})
