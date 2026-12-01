# WHY: Inspect only the supplied weight arrays and their sparsity.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W.keys():
        a = W[k]
        print(k, a.shape, a.dtype, "nonzeros", np.count_nonzero(a),
              "range", (np.min(a), np.max(a)))
    np.savez("/work/source_weights.npz", **{k:W[k] for k in W.keys()})
else:
    print(W)
