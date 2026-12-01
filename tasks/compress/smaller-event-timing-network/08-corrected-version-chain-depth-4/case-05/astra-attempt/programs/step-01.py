# WHY: Inspect supplied weight tensors and constants; no network is executed.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for name in W:
        a = np.asarray(W[name])
        print(name, a.shape, a.dtype)
        print(a)
else:
    print(W)
