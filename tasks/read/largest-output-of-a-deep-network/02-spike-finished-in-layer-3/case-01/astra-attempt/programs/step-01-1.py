# WHY: Inspect supplied weights and solver availability without evaluating the network.
import numpy as np
import scipy
import importlib.util
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in range(1,8):
    A = W[f"W{k}"]
    b = W[f"b{k}"]
    print(f"Layer {k}: A {A.shape}, nonzeros {np.count_nonzero(A)}, "
          f"range [{A.min()}, {A.max()}], bias range [{b.min()}, {b.max()}]")
    print("row nonzeros:", np.count_nonzero(A,axis=1))
    print("unique weights:", np.unique(A)[:60], "total", len(np.unique(A)))
print("scipy:", scipy.__version__)
for mod in ["highspy","gurobipy","pyscipopt","z3"]:
    print(mod, importlib.util.find_spec(mod))
