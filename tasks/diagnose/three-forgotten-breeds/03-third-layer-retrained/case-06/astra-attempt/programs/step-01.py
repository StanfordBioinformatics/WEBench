# WHY: Inspect the supplied weights and their per-layer scales, without running the network.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k,v in W.items():
    a=np.asarray(v)
    print(k, a.shape, "mean/std", round(float(a.mean()),5), round(float(a.std()),5),
          "range", tuple(np.round([a.min(),a.max()],4)))
np.savez('/work/weights.npz', **W)
