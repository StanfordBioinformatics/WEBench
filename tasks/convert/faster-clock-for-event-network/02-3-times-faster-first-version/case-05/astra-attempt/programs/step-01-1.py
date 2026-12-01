# WHY: Inspect the supplied weight arrays to identify the source's algebraic mechanism.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for key in W.keys():
        a = W[key]
        print(key, getattr(a, "shape", None))
        print(a)
else:
    print(W)
