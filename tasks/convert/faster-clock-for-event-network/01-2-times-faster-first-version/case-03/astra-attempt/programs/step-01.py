# WHY: Inspect supplied weights and metadata to derive an analytic target design.
import numpy as np
print("W container:", type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    for k in W.keys():
        print(k, np.asarray(W[k]).shape)
    for k in ["W", "b", "V", "c", "h0", "width_budget", "rate", "check_steps"]:
        print(k, "=", np.asarray(W[k]))
else:
    print(W)
