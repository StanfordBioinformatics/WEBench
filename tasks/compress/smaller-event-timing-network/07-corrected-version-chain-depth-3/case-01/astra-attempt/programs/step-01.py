# WHY: Inspect the supplied tensors and their exact entries to identify the source mechanism.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for name in W.keys():
        print(name, np.asarray(W[name]).shape)
    for name in ("W", "b", "V", "c", "h0", "width_budget", "rate", "check_steps"):
        print(name, repr(np.asarray(W[name])))
else:
    print(repr(W))
