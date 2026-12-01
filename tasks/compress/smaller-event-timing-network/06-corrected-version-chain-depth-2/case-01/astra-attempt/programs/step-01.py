# WHY: Inspect the supplied weight arrays and their structure; no network is executed.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for name in W:
        print(name, np.asarray(W[name]).shape)
    for name in ("W", "b", "V", "c", "h0", "width_budget", "rate", "check_steps"):
        print(name, "=\n", np.asarray(W[name]))
else:
    print(W)
