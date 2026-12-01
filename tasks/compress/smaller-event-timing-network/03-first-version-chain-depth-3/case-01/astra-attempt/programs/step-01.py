# WHY: Inspect the supplied tensors and their exact coefficients; no network is run.
import numpy as np
from collections.abc import Mapping
print(type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    for k in W.keys():
        a = np.asarray(W[k])
        print(k, a.shape, a.dtype)
        print(a)
else:
    print(W)
