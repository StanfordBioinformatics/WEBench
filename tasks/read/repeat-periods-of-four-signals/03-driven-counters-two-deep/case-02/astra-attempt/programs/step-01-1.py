# WHY: Inspect the supplied weight arrays and initial state to identify the hand-built recurrence.
import numpy as np
from collections.abc import Mapping
print("W container type:", type(W))
if isinstance(W, Mapping):
    print("keys:", list(W.keys()))
    for name in ["W", "b", "V", "c", "h0"]:
        a = np.asarray(W[name])
        print(name, a.shape, a.dtype)
        print(a)
else:
    print("W:", W)
    print("available names:", [k for k in globals() if not k.startswith("_")])
