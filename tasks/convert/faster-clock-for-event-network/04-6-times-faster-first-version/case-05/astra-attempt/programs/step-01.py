# WHY: Inspect the supplied weight arrays and metadata to derive an analytic re-clocking design.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in W:
    print(name, np.asarray(W[name]).shape)
    print(np.asarray(W[name]))
