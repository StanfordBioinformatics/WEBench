# WHY: Inspect supplied weight arrays and sparsity; this does not execute a network.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W:
        a = W[k]
        print(k, a.shape, a.dtype)
else:
    print(W)
