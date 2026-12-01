# WHY: Inspect only the supplied weight arrays and initial-state constants.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    for name in ["W", "b", "V", "c", "h0"]:
        a = np.asarray(W[name])
        print(name, a.shape)
        print(a)
else:
    print("W:", W)
    for name in ["b", "V", "c", "h0"]:
        print(name, globals().get(name, "<not bound>"))
