# WHY: Inspect the supplied arrays and sparse connections to identify the hand-built mechanisms.
import numpy as np
print("W container type:", type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    for name in W:
        a = np.asarray(W[name])
        print(name, a.shape, a.dtype)
        if a.ndim == 2:
            for i, row in enumerate(a):
                print(i, [(int(j), float(row[j])) for j in np.flatnonzero(row)])
        else:
            print(a.tolist())
else:
    print(W)
