# WHY: Inspect the supplied weight arrays and their sparse structure; no network is run.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W:
        a=np.asarray(W[k])
        print(k, a.shape, "range", a.min(), a.max(), "nonzero", np.count_nonzero(a))
    np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
else:
    print(repr(W)[:2000])
