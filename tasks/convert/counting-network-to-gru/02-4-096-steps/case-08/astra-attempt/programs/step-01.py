# WHY: Inspect the supplied weight tensors and their sparse connectivity.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W:
        a = np.asarray(W[k])
        print(k, a.shape)
else:
    print(np.asarray(W).shape)
