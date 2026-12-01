# WHY: Inspect the supplied weight arrays and their sparsity; no network is run.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W.keys():
        a=np.asarray(W[k])
        print(k, a.shape, np.min(a), np.max(a), np.count_nonzero(a))
else:
    print(W)
