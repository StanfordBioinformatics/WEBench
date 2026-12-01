# WHY: Inspect supplied weight tensors and their scales before constructing weight-only diagnostics.
import numpy as np
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "mean %.5g std %.5g min %.5g max %.5g norm %.5g" %
          (a.mean(),a.std(),a.min(),a.max(),np.linalg.norm(a)))
np.savez('/work/weights.npz', **{k:np.asarray(W[k]) for k in W})
