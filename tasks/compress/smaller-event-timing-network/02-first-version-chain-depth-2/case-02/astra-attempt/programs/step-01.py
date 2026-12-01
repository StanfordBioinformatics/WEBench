# WHY: Inspect the supplied weight arrays and metadata; no network is evaluated.
import numpy as np
print("W container type:", type(W))
if hasattr(W, "keys"):
    print("Keys:", list(W.keys()))
    for name in W.keys():
        print(name, np.asarray(W[name]).shape)
    for name in ("W", "b", "V", "c", "h0", "width_budget", "rate", "check_steps"):
        print(name, "=\n", W[name])
else:
    print(W)
    print("Available globals:", sorted(k for k in globals() if not k.startswith("_")))
