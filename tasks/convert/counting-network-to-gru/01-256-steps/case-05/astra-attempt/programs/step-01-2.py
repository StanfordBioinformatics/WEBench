# WHY: Inspect the supplied weight arrays and their sparse structure without running the network.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W:
        a = W[k]
        print(k, np.shape(a), np.min(a), np.max(a), np.count_nonzero(a))
else:
    print(W)
