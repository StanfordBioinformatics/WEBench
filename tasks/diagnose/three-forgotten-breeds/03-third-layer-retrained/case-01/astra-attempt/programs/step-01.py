# WHY: Inspect supplied weights and their scales without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "mean",a.mean(),"std",a.std(),"min/max",a.min(),a.max())
np.savez("/work/weights.npz", **{k:np.asarray(W[k]) for k in W})
