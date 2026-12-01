# WHY: Identify the supplied arrays and their shapes; no network is run.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W.keys():
        print(k, np.shape(W[k]))
else:
    print(repr(W))
