# WHY: Inspect supplied arrays and their sparsity to derive a structural re-clocking design.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W:
        print(k, np.asarray(W[k]).shape)
    np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
    for k in ["W", "b", "V", "c", "h0", "width_budget", "rate", "check_steps"]:
        print(k, np.asarray(W[k]))
else:
    print("Available arrays:", [(k, type(v).__name__) for k,v in globals().items() if isinstance(v,np.ndarray)])
