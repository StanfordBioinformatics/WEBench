# WHY: Inspect the supplied weight container and array structure without running a network.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W.keys():
        a = W[k]
        print(k, a.shape, a.dtype, "nonzero", np.count_nonzero(a),
              "range", (float(a.min()), float(a.max())))
else:
    print(repr(W)[:2000])
