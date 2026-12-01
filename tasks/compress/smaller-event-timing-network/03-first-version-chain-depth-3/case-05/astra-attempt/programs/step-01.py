# WHY: Inspect the supplied weight arrays and metadata; this does not run the network.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for name in W.keys():
        print(name, np.asarray(W[name]).shape)
        print(np.asarray(W[name]))
else:
    print(W)
    print("Available names:", [k for k in globals() if not k.startswith("_")])
