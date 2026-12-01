# WHY: Inspect the supplied arrays to identify the recurrence and output wiring.
import numpy as np
print("W container:", type(W))
if isinstance(W, dict):
    print("keys:", list(W))
    for name in ("W", "b", "V", "c", "h0"):
        print(name, np.asarray(W[name]).shape)
        print(np.asarray(W[name]))
else:
    print(W)
    print("available names:", [k for k in globals() if not k.startswith("_")])
