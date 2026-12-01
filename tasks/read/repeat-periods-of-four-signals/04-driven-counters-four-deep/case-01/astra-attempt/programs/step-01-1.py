# WHY: Inspect the supplied arrays and their exact coefficients; no network is run.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    for name in ("W", "b", "V", "c", "h0"):
        a = W[name]
        print(name, a.shape, a.dtype)
        print(a)
else:
    print(W)
