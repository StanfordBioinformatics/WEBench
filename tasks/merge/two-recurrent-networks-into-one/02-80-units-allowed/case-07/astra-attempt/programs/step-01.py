# WHY: Inspect supplied weight arrays and structural statistics only.
import numpy as np, os
print("W type", type(W))
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,a.dtype,"min/max",float(a.min()),float(a.max()),
          "norm",float(np.linalg.norm(a)),"zeros",int(np.sum(a==0)))
np.savez("/work/sources.npz",**{k:np.asarray(W[k]) for k in W})
print("work files",os.listdir("/work"))
