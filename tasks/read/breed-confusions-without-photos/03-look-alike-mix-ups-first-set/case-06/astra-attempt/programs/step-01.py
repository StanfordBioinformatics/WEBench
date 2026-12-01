# WHY: Inspect the supplied parameter arrays without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean",float(a.mean()),"std",float(a.std()))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
