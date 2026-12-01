# WHY: Inspect the supplied weight tensors and their exact sparsity; no network is executed.
import numpy as np
from collections.abc import Mapping
print("Container:", type(W))
if isinstance(W, Mapping):
    print("Keys:", list(W.keys()))
    for name in ("W", "b", "V", "c", "h0", "width_budget", "rate", "check_steps"):
        a = np.asarray(W[name])
        print(name, a.shape)
        print(a)
    np.savez("/work/source_weights.npz", **{name: np.asarray(W[name]) for name in W})
else:
    print(W)
    print("Available names:", sorted(k for k in globals() if not k.startswith("_")))
