# WHY: Inspect the supplied arrays and their sparse connectivity; this does not run the network.
import numpy as np
print("W container type:", type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    for name in ("W", "b", "V", "c", "h0"):
        a = np.asarray(W[name])
        print(name, a.shape)
        if name == "W":
            for i, row in enumerate(a):
                print(i, [(int(j), float(row[j])) for j in np.flatnonzero(row)])
        else:
            print(a)
else:
    print("shape:", getattr(W, "shape", None))
    print("available array names:", [(k, getattr(v, "shape", None)) for k, v in globals().copy().items() if isinstance(v, np.ndarray)])
