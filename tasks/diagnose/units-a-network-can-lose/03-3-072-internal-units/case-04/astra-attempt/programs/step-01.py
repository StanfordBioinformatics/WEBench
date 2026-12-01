# WHY: Inspect supplied weights, sparsity, and domain; no network is evaluated.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,a.dtype,"min",a.min(),"max",a.max(),"nonzero",np.count_nonzero(a))
print("lo",W["lo"],"hi",W["hi"])
for name in ("W1","W2","W3"):
    a=W[name]
    print(name,"row nnz",np.unique(np.count_nonzero(a,axis=1),return_counts=True))
np.savez("/work/weights.npz",**{k:W[k] for k in W})
