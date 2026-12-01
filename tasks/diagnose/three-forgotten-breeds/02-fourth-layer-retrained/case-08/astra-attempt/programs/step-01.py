# WHY: Inspect the supplied tensors and their scales without evaluating the network.
import numpy as np
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "mean",round(float(a.mean()),6),"std",round(float(a.std()),6),
          "norm",round(float(np.linalg.norm(a)),4),"minmax",round(float(a.min()),4),round(float(a.max()),4))
np.savez('/work/weights.npz', **{k: np.asarray(W[k]) for k in W})
