# WHY: Inspect the supplied weight arrays to identify the source network's algebraic structure.
import numpy as np
print(type(W))
print(W.keys() if hasattr(W, "keys") else "no keys")
for name in ["W", "b", "V", "c", "h0", "width_budget", "rate", "check_steps"]:
    a = W[name]
    print(name, a.shape)
    print(a)
