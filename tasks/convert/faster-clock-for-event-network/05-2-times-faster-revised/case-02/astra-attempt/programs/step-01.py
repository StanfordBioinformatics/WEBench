# WHY: Inspect the supplied weight arrays to identify the hand-built recurrence.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for name in W.keys():
        print(name, np.shape(W[name]))
    for name in ("W", "b", "V", "c", "h0", "width_budget", "rate", "check_steps"):
        print(name, "\n", W[name])
else:
    print(W)
