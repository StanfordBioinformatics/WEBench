# WHY: Inspect supplied tensor statistics and weight-only channel structure.
import numpy as np
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()), "norm", float(np.linalg.norm(a)))
np.savez('/work/source_weights.npz', **{k: np.asarray(W[k]) for k in W})
