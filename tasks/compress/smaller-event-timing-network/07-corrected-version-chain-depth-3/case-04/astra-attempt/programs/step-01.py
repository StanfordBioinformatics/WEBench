# WHY: Inspect the supplied weight arrays to identify the hand-built mechanism.
import numpy as np
print(type(W))
print(W.keys() if hasattr(W, "keys") else "No keys attribute")
for name in ("W", "b", "V", "c", "h0", "width_budget", "rate", "check_steps"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)
np.savez("/work/source_arrays.npz", **{name: np.asarray(W[name]) for name in W.keys()})
