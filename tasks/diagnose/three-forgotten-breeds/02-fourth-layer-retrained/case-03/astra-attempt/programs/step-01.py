# WHY: Inspect supplied weight scales and conv4 structure, without evaluating the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k,v in W.items():
    a=np.asarray(v)
    print(k, a.shape, "mean",round(float(a.mean()),5),"std",round(float(a.std()),5),
          "minmax",np.round([a.min(),a.max()],4))
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
for l in range(1,7):
    a=np.asarray(W[f"conv{l}_w"])
    b=np.asarray(W[f"conv{l}_b"])
    norms=np.linalg.norm(a.reshape(len(a),-1),axis=1)
    print("layer",l,"norm percentiles",np.round(np.quantile(norms,[0,.1,.25,.5,.75,.9,1]),3),
          "bias percentiles",np.round(np.quantile(b,[0,.1,.25,.5,.75,.9,1]),3))
print("fc2 bias",np.round(W["fc2_b"],4))
