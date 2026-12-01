# WHY: Inspect weight structure and solver availability for global optimization.
import numpy as np
import scipy
import importlib.util
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in range(1,8):
    A, b = W[f"W{k}"], W[f"b{k}"]
    print(f"Layer {k}: shape {A.shape}, nonzeros {np.count_nonzero(A)}, "
          f"weight range [{A.min()}, {A.max()}], bias range [{b.min()}, {b.max()}]")
    print("row nonzeros:", np.count_nonzero(A,axis=1))
    print("unique weights:", np.unique(A)[:60], "total", len(np.unique(A)))
print("scipy:", scipy.__version__)
for mod in ["highspy","gurobipy","pyscipopt","z3"]:
    print(mod, importlib.util.find_spec(mod))
