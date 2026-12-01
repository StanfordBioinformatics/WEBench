# WHY: Inspect the supplied parameter arrays and their sparse structure; no network is run.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for name in W:
        a = W[name]
        print(name, np.asarray(a).shape)
        print(a)
else:
    print(W)
