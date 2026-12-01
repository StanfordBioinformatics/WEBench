# WHY: Inspect the supplied weight arrays and filesystem; no network is evaluated.
import numpy as np, os
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W:
        a = np.asarray(W[k])
        print(k, a.shape, a.dtype)
print(os.listdir("/work"))
