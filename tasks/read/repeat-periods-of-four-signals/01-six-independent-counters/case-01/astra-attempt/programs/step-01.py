# WHY: Inspect the supplied weight container and arrays to identify the hand-built recurrence.
import numpy as np
print("W container type:", type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    for name in W.keys():
        a = np.asarray(W[name])
        print(name, a.shape)
        print(a)
else:
    print("W:", W)
    for name in ("b", "V", "c", "h0"):
        print(name, globals().get(name, "not in globals"))
