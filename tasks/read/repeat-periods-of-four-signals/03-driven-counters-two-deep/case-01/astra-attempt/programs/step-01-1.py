# WHY: Inspect the supplied arrays to identify the hand-built recurrence; no network execution.
import numpy as np
print("W container type:", type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    for k in W:
        a = np.asarray(W[k])
        print(k, a.shape)
        print(a)
else:
    print(W)
    print("Available array names:", [k for k in ("b", "V", "c", "h0") if k in globals()])
    for k in ("b", "V", "c", "h0"):
        if k in globals():
            print(k, globals()[k])
