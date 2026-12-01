# WHY: Inspect the supplied weight arrays and their sparse structure; no network is evaluated.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W:
        a = W[k]
        print(k, getattr(a, "shape", None))
else:
    print(getattr(W, "shape", None))
