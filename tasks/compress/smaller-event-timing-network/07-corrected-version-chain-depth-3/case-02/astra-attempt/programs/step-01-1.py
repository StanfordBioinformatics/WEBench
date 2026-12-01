# WHY: Inspect the supplied weights and initial-state constants to derive an analytic compression.
import numpy as np
print("W container:", type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    for k in W.keys():
        print(k, np.asarray(W[k]).shape)
        print(np.asarray(W[k]))
else:
    print(W)
