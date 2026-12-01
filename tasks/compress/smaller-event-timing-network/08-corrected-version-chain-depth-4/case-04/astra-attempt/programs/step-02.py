# WHY: Inspect the supplied weights and constants to identify an analytic compression.
import numpy as np
print("W container:", type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    for name in W.keys():
        a = np.asarray(W[name])
        print(name, a.shape, a.dtype)
        print(a)
else:
    print(W)
