# WHY: Inspect the supplied weight tensors and constants; this does not run the network.
import numpy as np
print(type(W))
print(W.keys() if hasattr(W, "keys") else "")
for name in ["W", "b", "V", "c", "h0", "width_budget", "rate", "check_steps"]:
    a = W[name]
    print(name, a.shape)
    print(a)
