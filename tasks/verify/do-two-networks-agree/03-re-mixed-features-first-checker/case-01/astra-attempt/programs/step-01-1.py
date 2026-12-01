# WHY: Inspect the supplied weight arrays and their numerical structure without evaluating either network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    v = np.asarray(W[k])
    print(k, v.shape, "min", v.min(), "max", v.max(),
          "nonzero", np.count_nonzero(v), "unique", len(np.unique(v)))
