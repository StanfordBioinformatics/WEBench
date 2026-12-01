# WHY: Inspect the supplied weight tensors and scalar task parameters; no network is run.
import numpy as np
from collections.abc import Mapping
print("W container:", type(W))
if isinstance(W, Mapping):
    print("keys:", list(W.keys()))
    for name in ["W", "b", "V", "c", "h0", "width_budget", "rate", "check_steps"]:
        a = np.asarray(W[name])
        print(name, a.shape)
        print(a)
    np.savez("/work/source_arrays.npz", **{name: np.asarray(W[name]) for name in W.keys()})
else:
    print("available globals:", [k for k in globals() if not k.startswith("__")])
    print(W)
