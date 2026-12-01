# WHY: Inspect supplied parameter tensors without evaluating either network.
import numpy as np
import os
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())),
          "norm", float(np.linalg.norm(a)))
os.makedirs("/work",exist_ok=True)
np.savez("/work/source_weights.npz",**{k:np.array(W[k]) for k in W})
