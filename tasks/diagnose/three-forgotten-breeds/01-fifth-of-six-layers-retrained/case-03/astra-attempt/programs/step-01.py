# WHY: Inspect the supplied weight tensors and their distributions; no network is run.
import numpy as np
print(type(W))
print(list(W.keys()))
for k,v in W.items():
    a=np.asarray(v)
    print(k, a.shape, "mean",round(a.mean(),5),"std",round(a.std(),5),
          "norm",round(np.linalg.norm(a),4),"range",np.round([a.min(),a.max()],4))
np.savez('/work/weights.npz',**W)
