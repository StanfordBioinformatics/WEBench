# WHY: Inspect the supplied weight arrays and their sparsity; no network is run.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W:
        a=np.asarray(W[k])
        print(k, a.shape, "range", (a.min(), a.max()), "nonzeros", np.count_nonzero(a))
else:
    print(W)
