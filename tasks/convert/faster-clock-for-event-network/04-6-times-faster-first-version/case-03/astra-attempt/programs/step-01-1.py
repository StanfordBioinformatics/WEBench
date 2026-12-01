# WHY: Inspect the supplied weight arrays and metadata to derive an analytic re-clocking design.
import numpy as np
print(type(W))
print(W.keys() if hasattr(W, "keys") else "")
for name in ("W", "b", "V", "c", "h0", "width_budget", "rate", "check_steps"):
    a = W[name]
    print(name, a.shape)
    print(a)
np.savez("/work/source_weights.npz", **{name: W[name] for name in W.keys()})
