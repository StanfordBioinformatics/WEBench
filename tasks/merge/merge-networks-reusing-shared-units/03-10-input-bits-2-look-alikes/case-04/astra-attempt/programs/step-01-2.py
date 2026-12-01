# WHY: Inspect the supplied weights and selector to design an analytic merge.
import numpy as np
print("Available arrays:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)
