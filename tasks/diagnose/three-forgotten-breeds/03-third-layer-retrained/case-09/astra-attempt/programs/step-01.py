# WHY: Inspect the supplied tensors and their scales without evaluating the network.
import numpy as np
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "mean",float(a.mean()),"std",float(a.std()),"range",float(a.min()),float(a.max()))
np.savez('/work/weights.npz', **{k:np.asarray(W[k]) for k in W})
