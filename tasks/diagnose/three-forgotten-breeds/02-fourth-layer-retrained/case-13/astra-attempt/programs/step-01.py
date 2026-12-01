# WHY: Inspect supplied tensor statistics to guide weight-only analysis of conv4.
import numpy as np
print(type(W))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "mean", round(float(a.mean()),5),
          "std", round(float(a.std()),5), "norm", round(float(np.linalg.norm(a)),4),
          "range", (round(float(a.min()),4), round(float(a.max()),4)))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
