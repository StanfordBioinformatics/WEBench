# WHY: Inspect the supplied tensors and save weight-only statistics for diagnosis.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k,v in W.items():
    a=np.asarray(v)
    print(k,a.shape,"mean",round(float(a.mean()),5),"std",round(float(a.std()),5),
          "min",round(float(a.min()),4),"max",round(float(a.max()),4),
          "norm",round(float(np.linalg.norm(a)),4))
np.savez("/work/weights.npz",**{k:np.asarray(v) for k,v in W.items()})
print("files",os.listdir("/work"))
