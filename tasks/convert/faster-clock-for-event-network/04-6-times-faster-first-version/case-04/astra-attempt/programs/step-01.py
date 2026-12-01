# WHY: Inspect the supplied weight tensors and metadata to derive an analytic re-clocking construction.
import numpy as np
print(type(W))
print(W.keys() if hasattr(W, "keys") else "no keys")
for name in ["W", "b", "V", "c", "h0", "width_budget", "rate", "check_steps"]:
    a = W[name]
    print(name, np.asarray(a).shape)
    print(np.asarray(a))
