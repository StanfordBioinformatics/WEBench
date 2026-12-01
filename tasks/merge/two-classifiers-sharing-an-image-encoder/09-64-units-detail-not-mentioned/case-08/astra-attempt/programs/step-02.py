# WHY: Inspect supplied weight tensors and hidden-unit geometry without evaluating a network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for s in ["A", "B"]:
    v = np.asarray(W[s+"_fc1_w"])
    b = np.asarray(W[s+"_fc1_b"])
    u = np.asarray(W[s+"_fc2_w"])
    uc = u-u.mean(axis=0, keepdims=True)
    n = np.linalg.norm(v,axis=1)
    print("\nHEAD",s)
    for label,z in [("fc1 row norm",n),("fc1 bias",b),("fc1 row mean",v.mean(1)),("fc1 positive fraction",(v>0).mean(1)),("centered fc2 column norm",np.linalg.norm(uc,axis=0)),("path importance",n*np.linalg.norm(uc,axis=0))]:
        print(label,np.quantile(z,[0,.05,.1,.25,.5,.75,.9,.95,1]))
    z=v/n[:,None]
    c=z@z.T
    np.fill_diagonal(c,-2)
    print("nearest cos",np.quantile(c.max(1),[0,.1,.25,.5,.75,.9,1]))
    print("nonnegative",np.sum((v>=0).all(1)&(b>=0)),
          "nonpositive",np.sum((v<=0).all(1)&(b<=0)))
    print("fc1 singular values",np.linalg.svd(v,compute_uv=False)[::8])
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
