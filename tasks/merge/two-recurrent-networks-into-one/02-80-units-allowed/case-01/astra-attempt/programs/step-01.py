# WHY: Inspect supplied weight tensors and their structure without running either network.
import numpy as np
print(type(W))
print(list(W.keys()))
for key in W:
    a=np.asarray(W[key])
    print(key, a.shape, a.dtype, "range", (float(a.min()),float(a.max())),
          "norm",float(np.linalg.norm(a)), "zeros",int(np.sum(a==0)))
np.savez("/work/sources.npz", **{k:np.asarray(W[k]) for k in W})
