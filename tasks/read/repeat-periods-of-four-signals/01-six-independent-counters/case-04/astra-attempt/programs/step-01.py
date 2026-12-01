# WHY: Inspect the supplied weight container and array metadata without evaluating the network.
import numpy as np
print("Container type:", type(W))
if hasattr(W, "keys"):
    print("Keys:", list(W.keys()))
    for k in W.keys():
        a = W[k]
        print(k, type(a), getattr(a, "shape", None), getattr(a, "dtype", None))
else:
    print("Shape:", getattr(W, "shape", None))
    print("Available array names:", [(k, getattr(v, "shape", None)) for k,v in globals().copy().items() if isinstance(v, np.ndarray)])
