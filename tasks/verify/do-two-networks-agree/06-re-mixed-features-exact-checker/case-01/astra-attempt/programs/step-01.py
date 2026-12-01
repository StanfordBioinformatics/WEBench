# WHY: Inspect the supplied weights and their sparsity to plan exact symbolic verification.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in W:
    a = W[name]
    print(name, a.shape, a.dtype, "nonzero", np.count_nonzero(a),
          "range", (float(a.min()), float(a.max())))
