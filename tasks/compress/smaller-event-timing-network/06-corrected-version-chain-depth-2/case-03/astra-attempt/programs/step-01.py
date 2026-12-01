# WHY: Inspect the supplied tensors and connectivity without running the network.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    for name in W.keys():
        print(name, np.asarray(W[name]).shape, np.asarray(W[name]))
else:
    print(W)
