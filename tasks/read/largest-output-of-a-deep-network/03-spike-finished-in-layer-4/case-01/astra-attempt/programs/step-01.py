# WHY: Inspect supplied weight arrays and their sparsity; this does not evaluate the network.
import numpy as np
from collections.abc import Mapping
print(type(W))
if isinstance(W, Mapping):
    print(list(W))
for k in range(1,8):
    A=np.asarray(W[f"W{k}"]); b=np.asarray(W[f"b{k}"])
    vals, counts=np.unique(A,return_counts=True)
    print(f"\nLayer {k}: shape {A.shape}, nonzeros {np.count_nonzero(A)}, bias range {b.min()} {b.max()}")
    print("weight range",A.min(),A.max(),"unique",len(vals))
    print("row nnz",np.count_nonzero(A,axis=1))
    if len(vals)<45: print("values",list(zip(vals,counts)))
    print("biases",b)
np.savez("/work/source_weights.npz",**{f"{p}{k}":np.asarray(W[f"{p}{k}"]) for k in range(1,8) for p in ("W","b")})
