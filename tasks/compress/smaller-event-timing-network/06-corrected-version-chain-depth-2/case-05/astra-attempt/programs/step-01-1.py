# WHY: Inspect the supplied read-only weight arrays and task constants.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    for name in W.keys():
        print(name, np.asarray(W[name]).shape)
    for name in ("W", "b", "V", "c", "h0", "width_budget", "rate", "check_steps"):
        print(name, "=\n", np.asarray(W[name]))
else:
    print(W)
