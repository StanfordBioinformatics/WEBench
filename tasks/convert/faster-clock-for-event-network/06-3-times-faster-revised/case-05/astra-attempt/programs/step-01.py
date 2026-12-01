# WHY: Inspect the supplied weight arrays and metadata to identify the hand-built mechanism.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W.keys():
        print(k, np.asarray(W[k]))
else:
    print(W)
