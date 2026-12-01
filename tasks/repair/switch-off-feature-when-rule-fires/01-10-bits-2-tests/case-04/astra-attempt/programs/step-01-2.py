# WHY: Inspect supplied weights and shapes for an analytic conditional-suppression construction.
import numpy as np
print("W type:", type(W))
print("Keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)
