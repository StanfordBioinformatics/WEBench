# WHY: Inspect supplied parameter tensors and camera parameters without evaluating either network.
import numpy as np
print("keys:", list(W.keys()))
for k,v in W.items():
    a=np.asarray(v)
    if k.startswith("cam"):
        print(k, a)
    else:
        print(k, a.shape, "min/max", (a.min(),a.max()), "mean/std", (a.mean(),a.std()), "norm",np.linalg.norm(a))
np.savez("/work/source_weights.npz",**{k:np.asarray(v) for k,v in W.items()})
