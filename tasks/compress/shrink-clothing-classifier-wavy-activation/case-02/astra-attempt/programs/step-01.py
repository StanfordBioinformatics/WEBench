# WHY: Inspect supplied weights and linear-algebra structure without running any network.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in ["W1","b1","W2","b2","W3","b3"]:
    v=np.asarray(W[k], dtype=np.float64)
    print(k, v.shape, "min/max", (v.min(),v.max()), "norm", np.linalg.norm(v),
          "mean/std", (v.mean(),v.std()))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k],dtype=np.float64) for k in W})
w1,w2,w3=(np.asarray(W[k],dtype=np.float64) for k in ["W1","W2","W3"])
for name,m in [("W1",w1),("W2",w2),("W3",w3),("W2W1",w2@w1),("W3W2",w3@w2),("W3W2W1",w3@w2@w1)]:
    s=np.linalg.svd(m,compute_uv=False)
    print(name,"spectrum",np.round(s[:24],5), "rank8 squared energy",np.sum(s[:8]**2)/np.sum(s**2))
print("work files:",[p.name for p in Path("/work").iterdir()])
