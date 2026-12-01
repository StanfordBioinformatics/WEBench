# WHY: Inspect the supplied weight arrays and selector; this does not evaluate either network.
import numpy as np
print("Available arrays:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)
