# WHY: Inspect supplied weight shapes and statistics without evaluating the network.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max",float(a.min()),float(a.max()),
          "mean/std",float(a.mean()),float(a.std()))
print("work files",os.listdir("/work"))
np.savez("/work/source_weights.npz",**{k:np.asarray(v) for k,v in W.items()})
