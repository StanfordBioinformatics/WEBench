# WHY: Inspect the supplied weight tensors and metadata to identify the source's analytic mechanism.
import numpy as np
print(type(W))
for name in ("W", "b", "V", "c", "h0", "width_budget", "rate", "check_steps"):
    a = W[name]
    print(name, a.shape)
    print(a)
np.savez("/work/source_weights.npz", **{name: W[name] for name in ("W","b","V","c","h0")})
