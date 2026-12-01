# WHY: Inspect the supplied tensors and basic statistics without evaluating the network.
import numpy as np
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape, "mean",round(float(a.mean()),6),"std",round(float(a.std()),6),
          "min",round(float(a.min()),5),"max",round(float(a.max()),5),
          "norm",round(float(np.linalg.norm(a)),4))
np.savez('/work/weights.npz',**{k:np.asarray(W[k]) for k in W})
