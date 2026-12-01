# WHY: Inspect weight structure and domain bounds to identify exact analytic approaches.
import numpy as np
from pathlib import Path
print("W type", type(W))
for name in ["W1","b1","W2","b2","W3","b3","lo","hi"]:
    a=np.asarray(W[name])
    print(name, a.shape, "nonzero",np.count_nonzero(a),"range", (a.min(),a.max()),
          "unique",len(np.unique(a)))
    if a.size<=12: print(a)
np.savez("/work/weights.npz", **{n:W[n] for n in ["W1","b1","W2","b2","W3","b3","lo","hi"]})
for name in ["W1","W2"]:
    a=np.asarray(W[name]); c=np.count_nonzero(a,axis=1)
    print(name,"row nnz histogram",np.unique(c,return_counts=True))
    c=np.count_nonzero(a,axis=0)
    print(name,"col nnz histogram",np.unique(c,return_counts=True))
