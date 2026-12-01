# WHY: Inspect the supplied weights and metadata to identify the network's algebraic structure.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for key in W.keys():
        print(key, np.shape(W[key]))
        print(W[key])
else:
    print(W)
