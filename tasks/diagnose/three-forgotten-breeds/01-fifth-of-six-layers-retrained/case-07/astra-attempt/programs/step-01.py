# WHY: Inspect the supplied weight tensors and save a local copy for weight-only analysis.
import numpy as np, os
print(type(W))
print(list(W.keys()))
np.savez("/work/weights.npz", **{k:np.array(v) for k,v in W.items()})
for k,v in W.items():
    a=np.asarray(v)
    print(k, a.shape, "mean", round(a.mean(),5), "sd",round(a.std(),5),
          "minmax",np.round([a.min(),a.max()],4))
print("files",os.listdir("/work"))
