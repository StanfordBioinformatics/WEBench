# WHY: Inspect the supplied weight container and file layout without running a network.
import os, numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W:
        a=np.asarray(W[k]); print(k,a.shape,a.dtype)
else:
    print(getattr(W,"shape",None))
print(os.listdir("/work"))
