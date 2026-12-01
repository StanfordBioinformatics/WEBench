# WHY: Inspect the supplied arrays and their storage layout; this does not run the network.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for name, arr in W.items():
        print(name, np.shape(arr))
        print(np.asarray(arr))
else:
    print(W)
    print("Available array names:", [k for k,v in globals().copy().items() if isinstance(v, np.ndarray)])
