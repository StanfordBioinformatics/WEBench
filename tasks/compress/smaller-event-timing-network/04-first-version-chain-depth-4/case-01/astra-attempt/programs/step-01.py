# WHY: Inspect the supplied weight arrays and metadata to identify the source's hand-built mechanism.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W.keys():
        a = np.asarray(W[k])
        print(k, a.shape)
        print(a)
else:
    print(W)
