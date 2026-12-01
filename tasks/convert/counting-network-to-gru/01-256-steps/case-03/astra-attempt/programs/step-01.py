# WHY: Inspect the supplied weight container and locate its arrays; no network is run.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W.keys():
        a = W[k]
        print(k, getattr(a, "shape", None))
else:
    print(getattr(W, "shape", None))
print("available arrays:", [(k, getattr(v, "shape", None)) for k,v in list(globals().items()) if isinstance(v, np.ndarray)])
