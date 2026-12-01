# WHY: Inspect the supplied weight arrays and metadata to identify the source mechanism.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W:
        print(k, np.asarray(W[k]).shape)
        print(np.asarray(W[k]))
else:
    print(W)
