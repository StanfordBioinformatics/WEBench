# WHY: Inspect supplied tensors and camera parameters without running either network.
import numpy as np
print("Keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    if k.startswith("cam"):
        print(k, a)
    else:
        print(k, a.shape, "range", (a.min(),a.max()), "mean/std", (a.mean(),a.std()), "norm",np.linalg.norm(a))
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
