# WHY: Inspect the supplied arrays and their sparse coefficients; no network is evaluated.
import numpy as np
print("W object:", type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    for name in ["W", "b", "V", "c", "h0"]:
        a = np.asarray(W[name])
        print(name, a.shape, a.dtype)
        if a.ndim == 2:
            for i, row in enumerate(a):
                print(i, [(int(j), float(row[j])) for j in np.flatnonzero(row)])
        else:
            print(a)
else:
    print("available names:", [k for k in globals() if not k.startswith("_")])
