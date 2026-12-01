# WHY: Inspect the supplied weight arrays without executing the network.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for name in W.keys():
        print(name, np.asarray(W[name]))
else:
    print(W)
