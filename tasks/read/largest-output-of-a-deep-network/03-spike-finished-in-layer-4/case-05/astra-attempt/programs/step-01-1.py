# WHY: Inspect supplied weight arrays and solver availability without evaluating the network.
import numpy as np
import scipy
import importlib.util
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in range(1,8):
    A=np.asarray(W[f"W{k}"]); b=np.asarray(W[f"b{k}"])
    print(k, "shape", A.shape, "nonzero", np.count_nonzero(A),
          "range", (A.min(),A.max()), "bias", (b.min(),b.max()),
          "unique weights", len(np.unique(A)))
    print("row nonzeros:", np.count_nonzero(A,axis=1))
    print("bias:", b)
print("scipy",scipy.__version__)
for name in ["highspy","pyscipopt","gurobipy","z3"]:
    print(name, bool(importlib.util.find_spec(name)))
np.savez("/work/source_weights.npz",**{k:np.asarray(v) for k,v in W.items()})
