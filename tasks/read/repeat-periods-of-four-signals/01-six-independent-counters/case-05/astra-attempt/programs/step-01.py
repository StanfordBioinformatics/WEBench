# WHY: Inspect the supplied arrays and sparse connections to derive the network's dynamics from its weights.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for name in W.keys():
        a = W[name]
        print(name, a.shape, a.dtype)
        if name == "W":
            for i in range(a.shape[0]):
                print("row", i, [(int(j), float(a[i,j])) for j in np.flatnonzero(a[i])])
        else:
            print(a)
else:
    print(W)
