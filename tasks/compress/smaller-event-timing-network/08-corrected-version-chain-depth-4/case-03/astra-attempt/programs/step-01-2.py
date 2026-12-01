# WHY: Inspect the supplied weight arrays and their sparsity to derive an analytic compression.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for name in W.keys():
        a = np.asarray(W[name])
        print(name, a.shape)
        print(a)
else:
    print(W)
