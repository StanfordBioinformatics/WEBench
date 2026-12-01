# WHY: Read the supplied weights and initial state to identify the recurrence mechanism.
import numpy as np
np.set_printoptions(linewidth=220, precision=16, suppress=True)
print("W container type:", type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    for k in W:
        a = np.asarray(W[k])
        print(k, a.shape)
        print(a)
else:
    print(W)
    for k in ("b", "V", "c", "h0"):
        if k in globals():
            print(k, globals()[k])
