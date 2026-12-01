# WHY: Inspect the supplied weight arrays and their scales before weight-only forensic analysis.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "mean",float(a.mean()),"std",float(a.std()),
          "min/max",float(a.min()),float(a.max()),
          "norm",float(np.linalg.norm(a)))
os.makedirs("/work",exist_ok=True)
np.savez("/work/weights.npz",**{k:np.asarray(W[k]) for k in W})
