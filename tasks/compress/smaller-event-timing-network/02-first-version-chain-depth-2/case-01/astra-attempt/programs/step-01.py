# WHY: Inspect only the supplied parameter arrays to identify the hand-built mechanism.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in W:
    print(name, np.asarray(W[name]).shape)
    print(np.asarray(W[name]))
