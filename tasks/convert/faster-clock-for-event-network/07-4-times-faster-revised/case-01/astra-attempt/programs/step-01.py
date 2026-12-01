# WHY: Inspect the supplied read-only tensors and their connectivity; this does not run a network.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    for name in W.keys():
        print(name, np.asarray(W[name]).shape)
        print(np.asarray(W[name]))
else:
    print(W)
