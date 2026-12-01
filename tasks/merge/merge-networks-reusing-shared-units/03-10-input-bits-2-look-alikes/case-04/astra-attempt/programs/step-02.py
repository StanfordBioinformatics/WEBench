# WHY: Inspect the supplied weights and selector without evaluating either network.
import numpy as np
print("Available arrays:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)
