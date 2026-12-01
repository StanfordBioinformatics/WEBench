# WHY: Inspect the supplied arrays and their weight-only statistics.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k,v in W.items():
    a=np.asarray(v)
    print(k,a.shape,"mean",a.mean(),"std",a.std(),"min",a.min(),"max",a.max())
np.savez("/work/weights.npz", **{k:np.asarray(v) for k,v in W.items()})
