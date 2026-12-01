# WHY: Inspect supplied weight tensors and metadata to derive an analytic reclocking construction.
import numpy as np
from collections.abc import Mapping
print("W container:", type(W))
if isinstance(W, Mapping):
    print("keys:", list(W.keys()))
    for name in ["W", "b", "V", "c", "h0", "width_budget", "rate", "check_steps"]:
        print(name, np.asarray(W[name]).shape)
        print(np.asarray(W[name]))
    np.savez("/work/source_weights.npz", **{name: np.asarray(W[name]) for name in W.keys()})
else:
    print("available names:", sorted(k for k in globals() if not k.startswith("_")))
    print(W)
