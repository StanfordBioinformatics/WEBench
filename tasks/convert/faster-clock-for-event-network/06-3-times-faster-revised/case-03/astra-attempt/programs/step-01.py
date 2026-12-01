# WHY: Inspect the supplied arrays and their sparsity; this does not execute a network.
import numpy as np
print("W container:", type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    for k in W:
        print(k, np.shape(W[k]))
    for k in ("W", "b", "V", "c", "h0", "width_budget", "rate", "check_steps"):
        print(k, "=\n", W[k])
else:
    print(W)
