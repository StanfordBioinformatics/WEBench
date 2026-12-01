# WHY: Inspect the supplied weight tensors to derive an analytic re-clocking design.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    for k in W.keys():
        print(k, np.asarray(W[k]).shape)
        print(np.asarray(W[k]))
else:
    print(W)
