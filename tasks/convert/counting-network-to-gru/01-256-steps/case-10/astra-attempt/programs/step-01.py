# WHY: Inspect the supplied weight arrays and their sparsity; no network execution.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W.keys():
        a = np.asarray(W[k])
        print(k, a.shape, a.dtype, "nonzero", np.count_nonzero(a))
    np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
else:
    print("W shape", np.shape(W))
    print("available", [k for k in globals() if k in ["W","U","b","V","c"]])
